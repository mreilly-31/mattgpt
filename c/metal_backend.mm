/*
 * MattGPT Native Metal + MPS GPU Backend (Objective-C++)
 *
 * - Apple Silicon Unified Memory (MTLResourceStorageModeShared): zero CPU<->GPU copies
 * - All Linear & Batched Multi-Head Attention GEMMs via Apple MPSMatrixMultiplication (FP32)
 * - Coalesced SIMD-accelerated Metal 3.0 shaders for LayerNorm, Softmax, GELU, Bias, CE, AdamW
 * - Entire training step (zero_grad + grad_accum * (fwd + bwd) + grad_norm + AdamW)
 *   encoded into ONE single MTLCommandBuffer with ONE sync per step
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "metal_backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  P_WTE = 0, P_WPE = 1,
  P_LN1_W = 2, P_LN1_B = 3,
  P_QKVW = 4, P_QKVB = 5,
  P_ATTPROJ_W = 6, P_ATTPROJ_B = 7,
  P_LN2_W = 8, P_LN2_B = 9,
  P_FC1_W = 10, P_FC1_B = 11,
  P_FC2_W = 12, P_FC2_B = 13,
  P_LNF_W = 14, P_LNF_B = 15,
  P_LM_HEAD = 16
};

// ----------------------------------------------------------------------------
// Embedded Metal 3.0 Compute Shaders
// ----------------------------------------------------------------------------

static NSString *const kMetalShaderSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float GELU_SCALING = 0.7978845608028654f;

inline float dropout_mask_val(uint seed, uint idx, uint thresh, float scale) {
  uint x = seed ^ (idx * 0x9e3779b9u);
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return (x < thresh) ? scale : 0.0f;
}

// Fast 256-thread SIMDgroup reduction (8 simdgroups of 32 threads)
inline float tg_reduce_sum_256(float val, uint tid, threadgroup float *sh) {
  val = simd_sum(val);
  uint lane = tid & 31u;
  uint sg = tid >> 5;
  if (lane == 0) sh[sg] = val;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = (tid < 8u) ? sh[tid] : 0.0f;
  res = simd_sum(res);
  if (tid == 0) sh[0] = res;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sh[0];
}

inline float tg_reduce_max_256(float val, uint tid, threadgroup float *sh) {
  val = simd_max(val);
  uint lane = tid & 31u;
  uint sg = tid >> 5;
  if (lane == 0) sh[sg] = val;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = (tid < 8u) ? sh[tid] : -INFINITY;
  res = simd_max(res);
  if (tid == 0) sh[0] = res;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sh[0];
}

// 1. Encoder forward: out[bt, c] = wte[inp[bt], c] + (has_wpe ? wpe[t, c] : 0)
kernel void encoder_fwd_k(
  device float *out [[buffer(0)]],
  device const uint *inputs [[buffer(1)]],
  device const float *wte [[buffer(2)]],
  device const float *wpe [[buffer(3)]],
  constant int &B [[buffer(4)]],
  constant int &T [[buffer(5)]],
  constant int &C [[buffer(6)]],
  constant int &has_wpe [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(B * T * C);
  if (gid >= total) return;
  uint bt = gid / (uint)C;
  uint c = gid - bt * (uint)C;
  uint tok = inputs[bt];
  float val = wte[tok * (uint)C + c];
  if (has_wpe) {
    uint t = bt % (uint)T;
    val += wpe[t * (uint)C + c];
  }
  out[gid] = val;
}

// 2a. Encoder backward WPE (zero atomics)
kernel void encoder_bwd_wpe_k(
  device float *dwpe [[buffer(0)]],
  device const float *dout [[buffer(1)]],
  constant int &B [[buffer(2)]],
  constant int &T [[buffer(3)]],
  constant int &C [[buffer(4)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(T * C);
  if (gid >= total) return;
  uint t = gid / (uint)C;
  uint c = gid - t * (uint)C;
  float acc = 0.0f;
  for (int b = 0; b < B; b++) {
    acc += dout[((uint)b * (uint)T + t) * (uint)C + c];
  }
  dwpe[gid] += acc;
}

// 2b. Encoder backward WTE (Metal 3.0 hardware atomic_float)
kernel void encoder_bwd_wte_k(
  device atomic_float *dwte [[buffer(0)]],
  device const float *dout [[buffer(1)]],
  device const uint *inputs [[buffer(2)]],
  constant int &BT [[buffer(3)]],
  constant int &C [[buffer(4)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(BT * C);
  if (gid >= total) return;
  uint bt = gid / (uint)C;
  uint c = gid - bt * (uint)C;
  uint tok = inputs[bt];
  atomic_fetch_add_explicit(&dwte[tok * (uint)C + c], dout[gid], memory_order_relaxed);
}

// 3. LayerNorm forward: 1 threadgroup (256 threads) per row bt
kernel void layernorm_fwd_k(
  device float *out [[buffer(0)]],
  device float *mean_out [[buffer(1)]],
  device float *rstd_out [[buffer(2)]],
  device const float *inp [[buffer(3)]],
  device const float *weight [[buffer(4)]],
  device const float *bias [[buffer(5)]],
  constant int &C [[buffer(6)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  uint row_off = tg_id * (uint)C;

  float s = 0.0f;
  for (uint c = tid; c < (uint)C; c += tg_sz) s += inp[row_off + c];
  float m = tg_reduce_sum_256(s, tid, sh) / (float)C;

  float v = 0.0f;
  for (uint c = tid; c < (uint)C; c += tg_sz) {
    float d = inp[row_off + c] - m;
    v += d * d;
  }
  float r = rsqrt(tg_reduce_sum_256(v, tid, sh) / (float)C + 1e-5f);

  if (tid == 0) {
    mean_out[tg_id] = m;
    rstd_out[tg_id] = r;
  }
  for (uint c = tid; c < (uint)C; c += tg_sz) {
    out[row_off + c] = (inp[row_off + c] - m) * r * weight[c] + bias[c];
  }
}

// 4a. LayerNorm backward dx (accumulates into dx!)
kernel void layernorm_bwd_dx_k(
  device float *dx [[buffer(0)]],
  device const float *dout [[buffer(1)]],
  device const float *inp [[buffer(2)]],
  device const float *weight [[buffer(3)]],
  device const float *mean [[buffer(4)]],
  device const float *rstd [[buffer(5)]],
  constant int &C [[buffer(6)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  uint row_off = tg_id * (uint)C;
  float m = mean[tg_id];
  float r = rstd[tg_id];

  float s1 = 0.0f;
  float s2 = 0.0f;
  for (uint c = tid; c < (uint)C; c += tg_sz) {
    float n = (inp[row_off + c] - m) * r;
    float dn = dout[row_off + c] * weight[c];
    s1 += dn;
    s2 += dn * n;
  }
  float dnorm_mean = tg_reduce_sum_256(s1, tid, sh) / (float)C;
  float dnorm_norm_mean = tg_reduce_sum_256(s2, tid, sh) / (float)C;

  for (uint c = tid; c < (uint)C; c += tg_sz) {
    float n = (inp[row_off + c] - m) * r;
    float dn = dout[row_off + c] * weight[c];
    dx[row_off + c] += (dn - dnorm_mean - n * dnorm_norm_mean) * r;
  }
}

// 4b. Coalesced LayerNorm backward dw, db: 2D threadgroup (32 channels x 8 rows)
kernel void layernorm_bwd_dwdb_k(
  device float *dw [[buffer(0)]],
  device float *db [[buffer(1)]],
  device const float *dout [[buffer(2)]],
  device const float *inp [[buffer(3)]],
  device const float *mean [[buffer(4)]],
  device const float *rstd [[buffer(5)]],
  constant int &BT [[buffer(6)]],
  constant int &C [[buffer(7)]],
  uint2 tg_id [[threadgroup_position_in_grid]],
  uint2 tid [[thread_position_in_threadgroup]]
) {
  threadgroup float sh_w[8][32];
  threadgroup float sh_b[8][32];
  uint c = tg_id.x * 32u + tid.x;
  float sw = 0.0f;
  float sb = 0.0f;
  if (c < (uint)C) {
    for (uint bt = tid.y; bt < (uint)BT; bt += 8u) {
      float dy = dout[bt * (uint)C + c];
      float n = (inp[bt * (uint)C + c] - mean[bt]) * rstd[bt];
      sw += dy * n;
      sb += dy;
    }
  }
  sh_w[tid.y][tid.x] = sw;
  sh_b[tid.y][tid.x] = sb;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid.y == 0 && c < (uint)C) {
    float tw = 0.0f, tb = 0.0f;
    for (uint r = 0; r < 8u; r++) {
      tw += sh_w[r][tid.x];
      tb += sh_b[r][tid.x];
    }
    dw[c] += tw;
    db[c] += tb;
  }
}

// 5. Add bias: out[bt, n] += bias[n]
kernel void add_bias_k(
  device float *out [[buffer(0)]],
  device const float *bias [[buffer(1)]],
  constant int &BT [[buffer(2)]],
  constant int &N [[buffer(3)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(BT * N);
  if (gid >= total) return;
  out[gid] += bias[gid % (uint)N];
}

// 6. Coalesced Bias backward: 2D threadgroup (32 channels x 8 rows)
kernel void bias_bwd_k(
  device float *dbias [[buffer(0)]],
  device const float *dout [[buffer(1)]],
  constant int &BT [[buffer(2)]],
  constant int &N [[buffer(3)]],
  uint2 tg_id [[threadgroup_position_in_grid]],
  uint2 tid [[thread_position_in_threadgroup]]
) {
  threadgroup float sh[8][32];
  uint n = tg_id.x * 32u + tid.x;
  float s = 0.0f;
  if (n < (uint)N) {
    for (uint bt = tid.y; bt < (uint)BT; bt += 8u) {
      s += dout[bt * (uint)N + n];
    }
  }
  sh[tid.y][tid.x] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid.y == 0 && n < (uint)N) {
    float tot = 0.0f;
    for (uint r = 0; r < 8u; r++) tot += sh[r][tid.x];
    dbias[n] += tot;
  }
}

// 7. Residual add: dst[i] += src[i]
kernel void residual_add_k(
  device float *dst [[buffer(0)]],
  device const float *src [[buffer(1)]],
  constant int &N [[buffer(2)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= (uint)N) return;
  dst[gid] += src[gid];
}

// 8a. GELU + Dropout forward
kernel void gelu_dropout_fwd_k(
  device float *out [[buffer(0)]],
  device const float *inp [[buffer(1)]],
  constant int &N [[buffer(2)]],
  constant uint &seed [[buffer(3)]],
  constant uint &thresh [[buffer(4)]],
  constant float &scale [[buffer(5)]],
  constant int &use_drop [[buffer(6)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= (uint)N) return;
  float x = inp[gid];
  float cube = 0.044715f * x * x * x;
  float y = 0.5f * x * (1.0f + tanh(GELU_SCALING * (x + cube)));
  if (use_drop) y *= dropout_mask_val(seed, gid, thresh, scale);
  out[gid] = y;
}

// 8b. GELU + Dropout backward
kernel void gelu_dropout_bwd_k(
  device float *dinp [[buffer(0)]],
  device const float *inp [[buffer(1)]],
  device const float *dout [[buffer(2)]],
  constant int &N [[buffer(3)]],
  constant uint &seed [[buffer(4)]],
  constant uint &thresh [[buffer(5)]],
  constant float &scale [[buffer(6)]],
  constant int &use_drop [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= (uint)N) return;
  float dy = dout[gid];
  if (use_drop) dy *= dropout_mask_val(seed, gid, thresh, scale);
  float x = inp[gid];
  float x2 = x * x;
  float cube = 0.044715f * x2 * x;
  float t = tanh(GELU_SCALING * (x + cube));
  float sech2 = 1.0f - t * t;
  float local_g = 0.5f * (1.0f + t) + 0.5f * x * sech2 * GELU_SCALING * (1.0f + 3.0f * 0.044715f * x2);
  dinp[gid] = dy * local_g;
}

// 8c. RMSNorm forward: 1 threadgroup (256 threads) per row bt
kernel void rmsnorm_fwd_k(
  device float *out [[buffer(0)]],
  device float *rstd_out [[buffer(1)]],
  device const float *inp [[buffer(2)]],
  device const float *weight [[buffer(3)]],
  constant int &C [[buffer(4)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  uint row_off = tg_id * (uint)C;
  float ss = 0.0f;
  for (uint c = tid; c < (uint)C; c += tg_sz) {
    float x = inp[row_off + c];
    ss += x * x;
  }
  float r = rsqrt(tg_reduce_sum_256(ss, tid, sh) / (float)C + 1e-5f);
  if (tid == 0) rstd_out[tg_id] = r;
  for (uint c = tid; c < (uint)C; c += tg_sz) {
    out[row_off + c] = inp[row_off + c] * r * weight[c];
  }
}

// 8d. RMSNorm backward dx (accumulates into dx!)
kernel void rmsnorm_bwd_dx_k(
  device float *dx [[buffer(0)]],
  device const float *dout [[buffer(1)]],
  device const float *inp [[buffer(2)]],
  device const float *weight [[buffer(3)]],
  device const float *rstd [[buffer(4)]],
  constant int &C [[buffer(5)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  uint row_off = tg_id * (uint)C;
  float r = rstd[tg_id];
  float s = 0.0f;
  for (uint c = tid; c < (uint)C; c += tg_sz) {
    float n = inp[row_off + c] * r;
    s += dout[row_off + c] * weight[c] * n;
  }
  float dot_mean = tg_reduce_sum_256(s, tid, sh) / (float)C;
  for (uint c = tid; c < (uint)C; c += tg_sz) {
    float n = inp[row_off + c] * r;
    float dn = dout[row_off + c] * weight[c];
    dx[row_off + c] += (dn - n * dot_mean) * r;
  }
}

// 8e. Coalesced RMSNorm backward dw (32 channels x 8 rows)
kernel void rmsnorm_bwd_dw_k(
  device float *dw [[buffer(0)]],
  device const float *dout [[buffer(1)]],
  device const float *inp [[buffer(2)]],
  device const float *rstd [[buffer(3)]],
  constant int &BT [[buffer(4)]],
  constant int &C [[buffer(5)]],
  uint2 tg_id [[threadgroup_position_in_grid]],
  uint2 tid [[thread_position_in_threadgroup]]
) {
  threadgroup float sh_w[8][32];
  uint c = tg_id.x * 32u + tid.x;
  float sw = 0.0f;
  if (c < (uint)C) {
    for (uint bt = tid.y; bt < (uint)BT; bt += 8u) {
      sw += dout[bt * (uint)C + c] * inp[bt * (uint)C + c] * rstd[bt];
    }
  }
  sh_w[tid.y][tid.x] = sw;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid.y == 0 && c < (uint)C) {
    float tw = 0.0f;
    for (uint r = 0; r < 8u; r++) tw += sh_w[r][tid.x];
    dw[c] += tw;
  }
}

// 8f. RoPE in-place on Q and K slices of qkv [B, T, 3*C] (inv=0 forward, inv=1 backward)
kernel void rope_k(
  device float *qkv [[buffer(0)]],
  constant int &B [[buffer(1)]],
  constant int &T [[buffer(2)]],
  constant int &C [[buffer(3)]],
  constant int &NH [[buffer(4)]],
  constant int &inv [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  uint hs = (uint)C / (uint)NH;
  uint half_hs = hs >> 1;
  uint total = (uint)B * (uint)T * (uint)NH * half_hs;
  if (gid >= total) return;

  uint pair = gid % half_hs;
  uint tmp = gid / half_hs;
  uint h = tmp % (uint)NH;
  uint bt = tmp / (uint)NH;
  uint t = bt % (uint)T;

  float freq = 1.0f / pow(10000.0f, (float)(2u * pair) / (float)hs);
  float ang = (float)t * freq;
  float cs = cos(ang);
  float sn = inv ? -sin(ang) : sin(ang);

  uint q_off = bt * 3u * (uint)C + h * hs + 2u * pair;
  float q0 = qkv[q_off];
  float q1 = qkv[q_off + 1u];
  qkv[q_off]      = q0 * cs - q1 * sn;
  qkv[q_off + 1u] = q0 * sn + q1 * cs;

  uint k_off = q_off + (uint)C;
  float k0 = qkv[k_off];
  float k1 = qkv[k_off + 1u];
  qkv[k_off]      = k0 * cs - k1 * sn;
  qkv[k_off + 1u] = k0 * sn + k1 * cs;
}

// 8f2. Parameter-free per-head QK-Norm forward (in-place on Q and K before RoPE)
//      1 thread per (bt, h, is_k), total B * T * NH * 2 threads
kernel void qknorm_fwd_k(
  device float *qkv [[buffer(0)]],
  device float *qk_rstd [[buffer(1)]],
  constant int &BT [[buffer(2)]],
  constant int &C [[buffer(3)]],
  constant int &NH [[buffer(4)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)BT * (uint)NH * 2u;
  if (gid >= total) return;
  uint is_k = gid & 1u;
  uint bth = gid >> 1;
  uint h = bth % (uint)NH;
  uint bt = bth / (uint)NH;
  uint hs = (uint)C / (uint)NH;
  uint base = bt * 3u * (uint)C + (is_k ? (uint)C : 0u) + h * hs;

  float ss = 0.0f;
  for (uint d = 0; d < hs; d++) {
    float v = qkv[base + d];
    ss += v * v;
  }
  float r = rsqrt(ss / (float)hs + 1e-5f);
  qk_rstd[gid] = r;
  for (uint d = 0; d < hs; d++) qkv[base + d] *= r;
}

// 8f3. Parameter-free per-head QK-Norm backward (after rope_k inv=1 on dqkv)
//      Recovers unrotated normalized y from qkv_rot on the fly (zero extra memory!)
kernel void qknorm_bwd_k(
  device float *dqkv [[buffer(0)]],
  device const float *qkv_rot [[buffer(1)]],
  device const float *qk_rstd [[buffer(2)]],
  constant int &BT [[buffer(3)]],
  constant int &T [[buffer(4)]],
  constant int &C [[buffer(5)]],
  constant int &NH [[buffer(6)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)BT * (uint)NH * 2u;
  if (gid >= total) return;
  uint is_k = gid & 1u;
  uint bth = gid >> 1;
  uint h = bth % (uint)NH;
  uint bt = bth / (uint)NH;
  uint t = bt % (uint)T;
  uint hs = (uint)C / (uint)NH;
  uint half_hs = hs >> 1;
  uint base = bt * 3u * (uint)C + (is_k ? (uint)C : 0u) + h * hs;
  float r = qk_rstd[gid];

  // Pass 1: dot = mean(dy * y), where y = RoPE^T(qkv_rot)
  float dot = 0.0f;
  for (uint p = 0; p < half_hs; p++) {
    float freq = 1.0f / pow(10000.0f, (float)(2u * p) / (float)hs);
    float ang = (float)t * freq;
    float cs = cos(ang);
    float sn = sin(ang);
    float r0 = qkv_rot[base + 2u * p];
    float r1 = qkv_rot[base + 2u * p + 1u];
    float y0 =  r0 * cs + r1 * sn;
    float y1 = -r0 * sn + r1 * cs;
    dot += dqkv[base + 2u * p] * y0 + dqkv[base + 2u * p + 1u] * y1;
  }
  dot /= (float)hs;

  // Pass 2: dx = (dy - y * dot) * rstd
  for (uint p = 0; p < half_hs; p++) {
    float freq = 1.0f / pow(10000.0f, (float)(2u * p) / (float)hs);
    float ang = (float)t * freq;
    float cs = cos(ang);
    float sn = sin(ang);
    float r0 = qkv_rot[base + 2u * p];
    float r1 = qkv_rot[base + 2u * p + 1u];
    float y0 =  r0 * cs + r1 * sn;
    float y1 = -r0 * sn + r1 * cs;
    dqkv[base + 2u * p]      = (dqkv[base + 2u * p]      - y0 * dot) * r;
    dqkv[base + 2u * p + 1u] = (dqkv[base + 2u * p + 1u] - y1 * dot) * r;
  }
}

// 8g. SwiGLU + Dropout forward: pre [BT, 2*ff] -> act [BT, ff]
kernel void swiglu_dropout_fwd_k(
  device float *act [[buffer(0)]],
  device const float *pre [[buffer(1)]],
  constant int &BT [[buffer(2)]],
  constant int &ff [[buffer(3)]],
  constant uint &seed [[buffer(4)]],
  constant uint &thresh [[buffer(5)]],
  constant float &scale [[buffer(6)]],
  constant int &use_drop [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(BT * ff);
  if (gid >= total) return;
  uint bt = gid / (uint)ff;
  uint j = gid - bt * (uint)ff;
  uint base = bt * 2u * (uint)ff;
  float g = pre[base + j];
  float u = pre[base + (uint)ff + j];
  float sig = 1.0f / (1.0f + exp(-g));
  float y = (g * sig) * u;
  if (use_drop) y *= dropout_mask_val(seed, gid, thresh, scale);
  act[gid] = y;
}

// 8h. SwiGLU + Dropout backward: pre [BT, 2*ff], d_act [BT, ff] -> d_pre [BT, 2*ff]
kernel void swiglu_dropout_bwd_k(
  device float *d_pre [[buffer(0)]],
  device const float *pre [[buffer(1)]],
  device const float *d_act [[buffer(2)]],
  constant int &BT [[buffer(3)]],
  constant int &ff [[buffer(4)]],
  constant uint &seed [[buffer(5)]],
  constant uint &thresh [[buffer(6)]],
  constant float &scale [[buffer(7)]],
  constant int &use_drop [[buffer(8)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(BT * ff);
  if (gid >= total) return;
  uint bt = gid / (uint)ff;
  uint j = gid - bt * (uint)ff;
  uint base = bt * 2u * (uint)ff;
  float dy = d_act[gid];
  if (use_drop) dy *= dropout_mask_val(seed, gid, thresh, scale);
  float g = pre[base + j];
  float u = pre[base + (uint)ff + j];
  float sig = 1.0f / (1.0f + exp(-g));
  float silu = g * sig;
  float dsilu = sig * (1.0f + g * (1.0f - sig));
  d_pre[base + j] = dy * u * dsilu;
  d_pre[base + (uint)ff + j] = dy * silu;
}

// 9a. Unpack QKV [B, T, 3*C] -> Q, K, V each [B*NH, T, hs]
kernel void qkv_unpack_k(
  device float *Q [[buffer(0)]],
  device float *K [[buffer(1)]],
  device float *V [[buffer(2)]],
  device const float *qkv [[buffer(3)]],
  constant int &B [[buffer(4)]],
  constant int &T [[buffer(5)]],
  constant int &C [[buffer(6)]],
  constant int &NH [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(B * T * C);
  if (gid >= total) return;
  uint hs = (uint)C / (uint)NH;
  uint c = gid % (uint)C;
  uint bt = gid / (uint)C;
  uint t = bt % (uint)T;
  uint b = bt / (uint)T;
  uint h = c / hs;
  uint d = c - h * hs;

  uint dst = ((b * (uint)NH + h) * (uint)T + t) * hs + d;
  uint src = bt * 3u * (uint)C + c;
  Q[dst] = qkv[src];
  K[dst] = qkv[src + (uint)C];
  V[dst] = qkv[src + 2u * (uint)C];
}

// 9b. Pack att_h [B*NH, T, hs] -> att_out [B, T, C]
kernel void att_pack_k(
  device float *att_out [[buffer(0)]],
  device const float *att_h [[buffer(1)]],
  constant int &B [[buffer(2)]],
  constant int &T [[buffer(3)]],
  constant int &C [[buffer(4)]],
  constant int &NH [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(B * T * C);
  if (gid >= total) return;
  uint hs = (uint)C / (uint)NH;
  uint c = gid % (uint)C;
  uint bt = gid / (uint)C;
  uint t = bt % (uint)T;
  uint b = bt / (uint)T;
  uint h = c / hs;
  uint d = c - h * hs;
  uint src = ((b * (uint)NH + h) * (uint)T + t) * hs + d;
  att_out[gid] = att_h[src];
}

// 9c. Unpack dout [B, T, C] -> dO [B*NH, T, hs]
kernel void att_unpack_dout_k(
  device float *dO [[buffer(0)]],
  device const float *dout [[buffer(1)]],
  constant int &B [[buffer(2)]],
  constant int &T [[buffer(3)]],
  constant int &C [[buffer(4)]],
  constant int &NH [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(B * T * C);
  if (gid >= total) return;
  uint hs = (uint)C / (uint)NH;
  uint c = gid % (uint)C;
  uint bt = gid / (uint)C;
  uint t = bt % (uint)T;
  uint b = bt / (uint)T;
  uint h = c / hs;
  uint d = c - h * hs;
  uint dst = ((b * (uint)NH + h) * (uint)T + t) * hs + d;
  dO[dst] = dout[gid];
}

// 9d. Pack dQ, dK, dV [B*NH, T, hs] -> dqkv [B, T, 3*C]
kernel void qkv_pack_grad_k(
  device float *dqkv [[buffer(0)]],
  device const float *dQ [[buffer(1)]],
  device const float *dK [[buffer(2)]],
  device const float *dV [[buffer(3)]],
  constant int &B [[buffer(4)]],
  constant int &T [[buffer(5)]],
  constant int &C [[buffer(6)]],
  constant int &NH [[buffer(7)]],
  uint gid [[thread_position_in_grid]]
) {
  uint total = (uint)(B * T * C);
  if (gid >= total) return;
  uint hs = (uint)C / (uint)NH;
  uint c = gid % (uint)C;
  uint bt = gid / (uint)C;
  uint t = bt % (uint)T;
  uint b = bt / (uint)T;
  uint h = c / hs;
  uint d = c - h * hs;
  uint src = ((b * (uint)NH + h) * (uint)T + t) * hs + d;
  uint dst = bt * 3u * (uint)C + c;
  dqkv[dst] = dQ[src];
  dqkv[dst + (uint)C] = dK[src];
  dqkv[dst + 2u * (uint)C] = dV[src];
}

struct SoftmaxParams {
  int T;
  float scale;
  uint drop_seed;
  uint drop_thresh;
  float drop_scale;
  int use_drop;
};

// 10a. Coalesced Causal Softmax + Dropout forward (in-place on probs, writes p_drop if use_drop)
//      1 threadgroup (256 threads) per (bh, ti) row
kernel void causal_softmax_fwd_k(
  device float *probs [[buffer(0)]],
  device float *p_drop [[buffer(1)]],
  constant SoftmaxParams &p [[buffer(2)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  uint T = (uint)p.T;
  uint ti = tg_id % T;
  uint row_off = tg_id * T;

  float local_max = -INFINITY;
  for (uint tj = tid; tj <= ti; tj += tg_sz) {
    float v = probs[row_off + tj];
    if (v > local_max) local_max = v;
  }
  float max_v = tg_reduce_max_256(local_max, tid, sh);

  float local_sum = 0.0f;
  for (uint tj = tid; tj <= ti; tj += tg_sz) {
    float e = exp(probs[row_off + tj] - max_v);
    probs[row_off + tj] = e;
    local_sum += e;
  }
  float inv_s = 1.0f / tg_reduce_sum_256(local_sum, tid, sh);

  for (uint tj = tid; tj < T; tj += tg_sz) {
    uint idx = row_off + tj;
    if (tj <= ti) {
      float pr = probs[idx] * inv_s;
      probs[idx] = pr;
      if (p.use_drop) {
        p_drop[idx] = pr * dropout_mask_val(p.drop_seed, idx, p.drop_thresh, p.drop_scale);
      }
    } else {
      probs[idx] = 0.0f;
      if (p.use_drop) p_drop[idx] = 0.0f;
    }
  }
}

// 10b. Coalesced Causal Softmax + Dropout backward
//      dS enters holding dO @ V^T; exits holding dS = probs * (dp - sum(probs*dp)) * scale
//      Also populates p_drop if use_drop
kernel void causal_softmax_bwd_k(
  device float *dS [[buffer(0)]],
  device float *p_drop [[buffer(1)]],
  device const float *probs [[buffer(2)]],
  constant SoftmaxParams &p [[buffer(3)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  uint T = (uint)p.T;
  uint ti = tg_id % T;
  uint row_off = tg_id * T;

  float local_sum = 0.0f;
  for (uint tj = tid; tj <= ti; tj += tg_sz) {
    uint idx = row_off + tj;
    float pr = probs[idx];
    float dp = dS[idx];
    if (p.use_drop) {
      float mv = dropout_mask_val(p.drop_seed, idx, p.drop_thresh, p.drop_scale);
      p_drop[idx] = pr * mv;
      dp *= mv;
      dS[idx] = dp;
    }
    local_sum += pr * dp;
  }
  float sum_p_dp = tg_reduce_sum_256(local_sum, tid, sh);

  for (uint tj = tid; tj < T; tj += tg_sz) {
    uint idx = row_off + tj;
    if (tj <= ti) {
      dS[idx] = probs[idx] * (dS[idx] - sum_p_dp) * p.scale;
    } else {
      dS[idx] = 0.0f;
      if (p.use_drop) p_drop[idx] = 0.0f;
    }
  }
}

// 11. Cross-Entropy forward + backward (supports 0xFFFFFFFFu SFT ignore mask)
kernel void cross_entropy_k(
  device float *dlogits [[buffer(0)]],
  device float *row_losses [[buffer(1)]],
  device const float *logits [[buffer(2)]],
  device const uint *targets [[buffer(3)]],
  constant int &V [[buffer(4)]],
  constant float &grad_scale [[buffer(5)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  uint row_off = tg_id * (uint)V;
  uint tgt = targets[tg_id];

  if (tgt == 0xFFFFFFFFu) {
    if (tid == 0) row_losses[tg_id] = 0.0f;
    if (grad_scale > 0.0f) {
      for (uint v = tid; v < (uint)V; v += tg_sz) dlogits[row_off + v] = 0.0f;
    }
    return;
  }

  float local_max = -INFINITY;
  for (uint v = tid; v < (uint)V; v += tg_sz) {
    float x = logits[row_off + v];
    if (x > local_max) local_max = x;
  }
  float max_v = tg_reduce_max_256(local_max, tid, sh);

  float local_sum = 0.0f;
  for (uint v = tid; v < (uint)V; v += tg_sz) {
    local_sum += exp(logits[row_off + v] - max_v);
  }
  float sum_exp = tg_reduce_sum_256(local_sum, tid, sh);

  if (tid == 0) {
    row_losses[tg_id] = log(sum_exp) + max_v - logits[row_off + tgt];
  }
  if (grad_scale > 0.0f) {
    float factor = grad_scale / sum_exp;
    for (uint v = tid; v < (uint)V; v += tg_sz) {
      float dl = exp(logits[row_off + v] - max_v) * factor;
      if (v == tgt) dl -= grad_scale;
      dlogits[row_off + v] = dl;
    }
  }
}

// 12a. Grad norm partial sum-of-squares (256 threadgroups of 256 threads)
kernel void grad_norm_sq_k(
  device float *partials [[buffer(0)]],
  device const float *grads [[buffer(1)]],
  constant uint &num_params [[buffer(2)]],
  uint tg_id [[threadgroup_position_in_grid]],
  uint num_tgs [[threadgroups_per_grid]],
  uint tid [[thread_position_in_threadgroup]],
  uint tg_sz [[threads_per_threadgroup]]
) {
  threadgroup float sh[8];
  float s = 0.0f;
  uint stride = num_tgs * tg_sz;
  for (uint i = tg_id * tg_sz + tid; i < num_params; i += stride) {
    float g = grads[i];
    s += g * g;
  }
  float tot = tg_reduce_sum_256(s, tid, sh);
  if (tid == 0) partials[tg_id] = tot;
}

// 12b. Reduce 256 partials -> norm_clip[0] = norm, norm_clip[1] = clip_scale
kernel void grad_norm_reduce_k(
  device float *norm_clip [[buffer(0)]],
  device const float *partials [[buffer(1)]],
  constant float &max_norm [[buffer(2)]],
  uint tid [[thread_position_in_threadgroup]]
) {
  threadgroup float sh[8];
  float tot = tg_reduce_sum_256(partials[tid], tid, sh);
  if (tid == 0) {
    float norm = sqrt(tot);
    float scale = (max_norm > 0.0f && norm > max_norm) ? (max_norm / (norm + 1e-12f)) : 1.0f;
    norm_clip[0] = norm;
    norm_clip[1] = scale;
  }
}

// 13. Fused clipped AdamW update per parameter group
struct AdamWParams {
  uint sz;
  float lr;
  float beta1;
  float beta2;
  float one_m_b1;
  float one_m_b2;
  float bc1;
  float bc2;
  float eps;
  float lr_wd;
};

kernel void adamw_k(
  device float *p [[buffer(0)]],
  device const float *g [[buffer(1)]],
  device float *m [[buffer(2)]],
  device float *v [[buffer(3)]],
  device const float *norm_clip [[buffer(4)]],
  constant AdamWParams &ap [[buffer(5)]],
  uint gid [[thread_position_in_grid]]
) {
  if (gid >= ap.sz) return;
  float gi = g[gid] * norm_clip[1];
  float mi = ap.beta1 * m[gid] + ap.one_m_b1 * gi;
  float vi = ap.beta2 * v[gid] + ap.one_m_b2 * gi * gi;
  m[gid] = mi;
  v[gid] = vi;
  float upd = (mi * ap.bc1) / (sqrt(vi * ap.bc2) + ap.eps);
  p[gid] -= ap.lr * upd + ap.lr_wd * p[gid];
}
)MSL";

// ----------------------------------------------------------------------------
// MetalState & Helpers
// ----------------------------------------------------------------------------

typedef struct {
  int transA, transB;
  int M, N, K;
  int batch;
  int beta_one;
  float alpha;
  __strong MPSMatrixMultiplication *op;
} MatmulCacheEntry;

typedef struct {
  int T;
  float scale;
  uint32_t drop_seed;
  uint32_t drop_thresh;
  float drop_scale;
  int use_drop;
} HostSoftmaxParams;

typedef struct {
  uint32_t sz;
  float lr;
  float beta1;
  float beta2;
  float one_m_b1;
  float one_m_b2;
  float bc1;
  float bc2;
  float eps;
  float lr_wd;
} HostAdamWParams;

struct MetalState {
  MetalModelDesc desc;
  char dev_name[128];

  __strong id<MTLDevice> device;
  __strong id<MTLCommandQueue> queue;
  __strong id<MTLLibrary> library;

  // Compute pipelines
  __strong id<MTLComputePipelineState> p_encoder_fwd;
  __strong id<MTLComputePipelineState> p_encoder_bwd_wpe;
  __strong id<MTLComputePipelineState> p_encoder_bwd_wte;
  __strong id<MTLComputePipelineState> p_ln_fwd;
  __strong id<MTLComputePipelineState> p_ln_bwd_dx;
  __strong id<MTLComputePipelineState> p_ln_bwd_dwdb;
  __strong id<MTLComputePipelineState> p_add_bias;
  __strong id<MTLComputePipelineState> p_bias_bwd;
  __strong id<MTLComputePipelineState> p_resid_add;
  __strong id<MTLComputePipelineState> p_gelu_fwd;
  __strong id<MTLComputePipelineState> p_gelu_bwd;
  __strong id<MTLComputePipelineState> p_rms_fwd;
  __strong id<MTLComputePipelineState> p_rms_bwd_dx;
  __strong id<MTLComputePipelineState> p_rms_bwd_dw;
  __strong id<MTLComputePipelineState> p_rope;
  __strong id<MTLComputePipelineState> p_qknorm_fwd;
  __strong id<MTLComputePipelineState> p_qknorm_bwd;
  __strong id<MTLComputePipelineState> p_swiglu_fwd;
  __strong id<MTLComputePipelineState> p_swiglu_bwd;
  __strong id<MTLComputePipelineState> p_qkv_unpack;
  __strong id<MTLComputePipelineState> p_att_pack;
  __strong id<MTLComputePipelineState> p_att_unpack_do;
  __strong id<MTLComputePipelineState> p_qkv_pack_grad;
  __strong id<MTLComputePipelineState> p_softmax_fwd;
  __strong id<MTLComputePipelineState> p_softmax_bwd;
  __strong id<MTLComputePipelineState> p_ce;
  __strong id<MTLComputePipelineState> p_norm_sq;
  __strong id<MTLComputePipelineState> p_norm_red;
  __strong id<MTLComputePipelineState> p_adamw;

  // Shared zero-copy parameter/optimizer buffers
  __strong id<MTLBuffer> params_buf;
  __strong id<MTLBuffer> grads_buf;
  __strong id<MTLBuffer> m_buf;
  __strong id<MTLBuffer> v_buf;
  __strong id<MTLBuffer> norm_partials_buf;
  __strong id<MTLBuffer> norm_clip_buf;

  // Activation arenas (split so no single MTLBuffer approaches 4GB even at B=64+)
  int acts_B;
  int acts_T;
  int acts_accum;
  __strong id<MTLBuffer> acts_buf;
  __strong id<MTLBuffer> probs_buf;
  __strong id<MTLBuffer> mlp_buf;
  __strong id<MTLBuffer> logits_buf;
  __strong id<MTLBuffer> inputs_buf;
  __strong id<MTLBuffer> targets_buf;
  __strong id<MTLBuffer> losses_buf;

  // Byte offsets within their respective buffers
  size_t off_encoded;
  size_t off_ln1;
  size_t off_ln1_mean;
  size_t off_ln1_rstd;
  size_t off_qkv;
  size_t off_qk_rstd;   // [L, B, T, 2*NH] for arch==2 QK-Norm
  size_t off_att_probs; // in probs_buf
  size_t off_att_out;
  size_t off_resid1;
  size_t off_ln2;
  size_t off_ln2_mean;
  size_t off_ln2_rstd;
  size_t off_fc1_pre;   // in mlp_buf
  size_t off_fc1_act;   // in mlp_buf
  size_t off_resid2;
  size_t off_lnf;
  size_t off_lnf_mean;
  size_t off_lnf_rstd;
  size_t off_logits;    // in logits_buf
  size_t off_d_logits;  // in logits_buf
  size_t off_d_resid;
  size_t off_d_tmp;
  size_t off_d_qkv;
  size_t off_d_fc1;
  size_t off_d_fc1_act;
  // Batched MPS attention scratch buffers (reused across layers!)
  size_t off_q_h;       // [B*NH, T, hs]
  size_t off_k_h;       // [B*NH, T, hs]
  size_t off_v_h;       // [B*NH, T, hs]
  size_t off_att_h;     // [B*NH, T, hs]
  size_t off_dq_h;      // [B*NH, T, hs]
  size_t off_dk_h;      // [B*NH, T, hs]
  size_t off_dv_h;      // [B*NH, T, hs]
  size_t off_d_scores;  // in probs_buf
  size_t off_p_drop;    // in probs_buf

  MatmulCacheEntry mm_cache[64];
  int mm_cache_len;
};

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn) {
    fprintf(stderr, "[metal] missing kernel function %s\n", name.UTF8String);
    return nil;
  }
  NSError *err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    fprintf(stderr, "[metal] pipeline error for %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    return nil;
  }
  return pso;
}

static size_t align256(size_t n) {
  return (n + 255u) & ~255u;
}

static void ensure_activations(MetalState *ms, int B, int T, int accum) {
  if (ms->acts_buf && ms->acts_B == B && ms->acts_T == T && ms->acts_accum >= accum) return;
  int L = ms->desc.num_layers;
  int C = ms->desc.embed_dim;
  int NH = ms->desc.num_heads;
  int V = ms->desc.vocab_size;
  int ff = ms->desc.ff_dim > 0 ? ms->desc.ff_dim : (4 * C);
  int ff_pre = (ms->desc.arch >= 1) ? (2 * ff) : ff;
  size_t BT = (size_t)B * (size_t)T;
  size_t BHTT = (size_t)B * (size_t)NH * (size_t)T * (size_t)T;
  size_t F = sizeof(float);

  size_t off = 0;
  #define ALLOC_ACT(field, count) do { ms->field = off; off = align256(off + (size_t)(count) * F); } while (0)
  ALLOC_ACT(off_encoded,  BT * C);
  ALLOC_ACT(off_ln1,      (size_t)L * BT * C);
  ALLOC_ACT(off_ln1_mean, (size_t)L * BT);
  ALLOC_ACT(off_ln1_rstd, (size_t)L * BT);
  ALLOC_ACT(off_qkv,      (size_t)L * BT * 3 * C);
  ALLOC_ACT(off_qk_rstd,  (size_t)L * BT * (size_t)(2 * NH));
  ALLOC_ACT(off_att_out,  (size_t)L * BT * C);
  ALLOC_ACT(off_resid1,   (size_t)L * BT * C);
  ALLOC_ACT(off_ln2,      (size_t)L * BT * C);
  ALLOC_ACT(off_ln2_mean, (size_t)L * BT);
  ALLOC_ACT(off_ln2_rstd, (size_t)L * BT);
  ALLOC_ACT(off_resid2,   (size_t)L * BT * C);
  ALLOC_ACT(off_lnf,      BT * C);
  ALLOC_ACT(off_lnf_mean, BT);
  ALLOC_ACT(off_lnf_rstd, BT);
  ALLOC_ACT(off_d_resid,  BT * C);
  ALLOC_ACT(off_d_tmp,    BT * C);
  ALLOC_ACT(off_d_qkv,    BT * 3 * C);
  ALLOC_ACT(off_d_fc1,    BT * (size_t)ff_pre);
  ALLOC_ACT(off_d_fc1_act,BT * (size_t)ff);
  ALLOC_ACT(off_q_h,      BT * C);
  ALLOC_ACT(off_k_h,      BT * C);
  ALLOC_ACT(off_v_h,      BT * C);
  ALLOC_ACT(off_att_h,    BT * C);
  ALLOC_ACT(off_dq_h,     BT * C);
  ALLOC_ACT(off_dk_h,     BT * C);
  ALLOC_ACT(off_dv_h,     BT * C);
  #undef ALLOC_ACT

  size_t probs_off = 0;
  ms->off_att_probs = probs_off; probs_off = align256(probs_off + (size_t)L * BHTT * F);
  ms->off_d_scores  = probs_off; probs_off = align256(probs_off + BHTT * F);
  ms->off_p_drop    = probs_off; probs_off = align256(probs_off + BHTT * F);

  size_t mlp_off = 0;
  ms->off_fc1_pre = mlp_off; mlp_off = align256(mlp_off + (size_t)L * BT * (size_t)ff_pre * F);
  ms->off_fc1_act = mlp_off; mlp_off = align256(mlp_off + (size_t)L * BT * (size_t)ff * F);

  size_t log_off = 0;
  ms->off_logits   = log_off; log_off = align256(log_off + BT * V * F);
  ms->off_d_logits = log_off; log_off = align256(log_off + BT * V * F);

  if (!ms->acts_buf || ms->acts_B != B || ms->acts_T != T) {
    ms->acts_buf   = [ms->device newBufferWithLength:off       options:MTLResourceStorageModePrivate];
    ms->probs_buf  = [ms->device newBufferWithLength:probs_off options:MTLResourceStorageModePrivate];
    ms->mlp_buf    = [ms->device newBufferWithLength:mlp_off   options:MTLResourceStorageModePrivate];
    ms->logits_buf = [ms->device newBufferWithLength:log_off   options:MTLResourceStorageModePrivate];
    ms->acts_B = B;
    ms->acts_T = T;
    ms->mm_cache_len = 0;
  }
  if (!ms->inputs_buf || ms->acts_accum < accum || ms->inputs_buf.length < (size_t)accum * BT * sizeof(uint32_t)) {
    size_t io_bytes = align256((size_t)accum * BT * sizeof(uint32_t));
    ms->inputs_buf = [ms->device newBufferWithLength:io_bytes options:MTLResourceStorageModeShared];
    ms->targets_buf = [ms->device newBufferWithLength:io_bytes options:MTLResourceStorageModeShared];
    ms->losses_buf = [ms->device newBufferWithLength:align256((size_t)accum * BT * sizeof(float))
                                             options:MTLResourceStorageModeShared];
    ms->acts_accum = accum;
  }
}

static MPSMatrixMultiplication *get_matmul(
  MetalState *ms,
  int transA, int transB,
  int M, int N, int K,
  int batch,
  float alpha,
  int beta_one
) {
  for (int i = 0; i < ms->mm_cache_len; i++) {
    MatmulCacheEntry *e = &ms->mm_cache[i];
    if (e->transA == transA && e->transB == transB &&
        e->M == M && e->N == N && e->K == K &&
        e->batch == batch && e->beta_one == beta_one && e->alpha == alpha) {
      return e->op;
    }
  }
  MPSMatrixMultiplication *op = [[MPSMatrixMultiplication alloc]
      initWithDevice:ms->device
       transposeLeft:(transA ? YES : NO)
      transposeRight:(transB ? YES : NO)
          resultRows:(NSUInteger)M
       resultColumns:(NSUInteger)N
     interiorColumns:(NSUInteger)K
               alpha:(double)alpha
                beta:(beta_one ? 1.0 : 0.0)];
  if (batch > 1) {
    op.batchSize = (NSUInteger)batch;
  }
  if (ms->mm_cache_len < 64) {
    MatmulCacheEntry *e = &ms->mm_cache[ms->mm_cache_len++];
    e->transA = transA; e->transB = transB;
    e->M = M; e->N = N; e->K = K;
    e->batch = batch; e->alpha = alpha; e->beta_one = beta_one;
    e->op = op;
  }
  return op;
}

static void encode_sgemm_batched(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  int transA, int transB,
  int M, int N, int K,
  int batch,
  float alpha,
  id<MTLBuffer> bufA, size_t offA,
  id<MTLBuffer> bufB, size_t offB,
  id<MTLBuffer> bufC, size_t offC,
  int beta_one
) {
  NSUInteger a_rows = (NSUInteger)(transA ? K : M);
  NSUInteger a_cols = (NSUInteger)(transA ? M : K);
  NSUInteger b_rows = (NSUInteger)(transB ? N : K);
  NSUInteger b_cols = (NSUInteger)(transB ? K : N);
  NSUInteger c_rows = (NSUInteger)M;
  NSUInteger c_cols = (NSUInteger)N;

  MPSMatrixDescriptor *dA, *dB, *dC;
  if (batch > 1) {
    dA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols matrices:(NSUInteger)batch
                                              rowBytes:a_cols * sizeof(float)
                                           matrixBytes:a_rows * a_cols * sizeof(float)
                                              dataType:MPSDataTypeFloat32];
    dB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols matrices:(NSUInteger)batch
                                              rowBytes:b_cols * sizeof(float)
                                           matrixBytes:b_rows * b_cols * sizeof(float)
                                              dataType:MPSDataTypeFloat32];
    dC = [MPSMatrixDescriptor matrixDescriptorWithRows:c_rows columns:c_cols matrices:(NSUInteger)batch
                                              rowBytes:c_cols * sizeof(float)
                                           matrixBytes:c_rows * c_cols * sizeof(float)
                                              dataType:MPSDataTypeFloat32];
  } else {
    dA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols
                                              rowBytes:a_cols * sizeof(float)
                                              dataType:MPSDataTypeFloat32];
    dB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols
                                              rowBytes:b_cols * sizeof(float)
                                              dataType:MPSDataTypeFloat32];
    dC = [MPSMatrixDescriptor matrixDescriptorWithRows:c_rows columns:c_cols
                                              rowBytes:c_cols * sizeof(float)
                                              dataType:MPSDataTypeFloat32];
  }

  MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:dA];
  MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:dB];
  MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:dC];

  MPSMatrixMultiplication *op = get_matmul(ms, transA, transB, M, N, K, batch, alpha, beta_one);
  [op encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
}

static inline void encode_sgemm(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  int transA, int transB,
  int M, int N, int K,
  id<MTLBuffer> bufA, size_t offA,
  id<MTLBuffer> bufB, size_t offB,
  id<MTLBuffer> bufC, size_t offC,
  int beta_one
) {
  encode_sgemm_batched(ms, cmd, transA, transB, M, N, K, 1, 1.0f,
                       bufA, offA, bufB, offB, bufC, offC, beta_one);
}

static inline size_t p_off(const MetalState *ms, int grp) {
  return ms->desc.param_offsets[grp] * sizeof(float);
}

static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, size_t n, size_t tg_sz) {
  [enc setComputePipelineState:pso];
  size_t n_tgs = (n + tg_sz - 1) / tg_sz;
  [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
}

static void encode_add_bias(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  id<MTLBuffer> out_buf, size_t out_off,
  id<MTLBuffer> bias_buf, size_t bias_off,
  int BT, int N
) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setBuffer:out_buf offset:out_off atIndex:0];
  [enc setBuffer:bias_buf offset:bias_off atIndex:1];
  [enc setBytes:&BT length:sizeof(int) atIndex:2];
  [enc setBytes:&N length:sizeof(int) atIndex:3];
  dispatch_1d(enc, ms->p_add_bias, (size_t)BT * (size_t)N, 256);
  [enc endEncoding];
}

static void encode_bias_bwd(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  id<MTLBuffer> dbias_buf, size_t dbias_off,
  id<MTLBuffer> dout_buf, size_t dout_off,
  int BT, int N
) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:ms->p_bias_bwd];
  [enc setBuffer:dbias_buf offset:dbias_off atIndex:0];
  [enc setBuffer:dout_buf offset:dout_off atIndex:1];
  [enc setBytes:&BT length:sizeof(int) atIndex:2];
  [enc setBytes:&N length:sizeof(int) atIndex:3];
  NSUInteger n_tgs = ((NSUInteger)N + 31) / 32;
  [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  [enc endEncoding];
}

static void encode_norm_fwd(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  size_t out_off, size_t mean_off, size_t rstd_off,
  size_t inp_off,
  size_t w_off, size_t b_off,
  int BT, int C
) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  if (ms->desc.arch >= 1) {
    [enc setComputePipelineState:ms->p_rms_fwd];
    [enc setBuffer:ms->acts_buf offset:out_off atIndex:0];
    [enc setBuffer:ms->acts_buf offset:rstd_off atIndex:1];
    [enc setBuffer:ms->acts_buf offset:inp_off atIndex:2];
    [enc setBuffer:ms->params_buf offset:w_off atIndex:3];
    [enc setBytes:&C length:sizeof(int) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    [enc setComputePipelineState:ms->p_ln_fwd];
    [enc setBuffer:ms->acts_buf offset:out_off atIndex:0];
    [enc setBuffer:ms->acts_buf offset:mean_off atIndex:1];
    [enc setBuffer:ms->acts_buf offset:rstd_off atIndex:2];
    [enc setBuffer:ms->acts_buf offset:inp_off atIndex:3];
    [enc setBuffer:ms->params_buf offset:w_off atIndex:4];
    [enc setBuffer:ms->params_buf offset:b_off atIndex:5];
    [enc setBytes:&C length:sizeof(int) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  [enc endEncoding];
}

static void encode_norm_bwd(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  size_t dx_off,
  size_t dw_off, size_t db_off,
  size_t dout_off, size_t inp_off,
  size_t w_off, size_t mean_off, size_t rstd_off,
  int BT, int C
) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  NSUInteger n_tgs = ((NSUInteger)C + 31) / 32;
  if (ms->desc.arch >= 1) {
    [enc setComputePipelineState:ms->p_rms_bwd_dx];
    [enc setBuffer:ms->acts_buf offset:dx_off atIndex:0];
    [enc setBuffer:ms->acts_buf offset:dout_off atIndex:1];
    [enc setBuffer:ms->acts_buf offset:inp_off atIndex:2];
    [enc setBuffer:ms->params_buf offset:w_off atIndex:3];
    [enc setBuffer:ms->acts_buf offset:rstd_off atIndex:4];
    [enc setBytes:&C length:sizeof(int) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ms->p_rms_bwd_dw];
    [enc setBuffer:ms->grads_buf offset:dw_off atIndex:0];
    [enc setBuffer:ms->acts_buf offset:dout_off atIndex:1];
    [enc setBuffer:ms->acts_buf offset:inp_off atIndex:2];
    [enc setBuffer:ms->acts_buf offset:rstd_off atIndex:3];
    [enc setBytes:&BT length:sizeof(int) atIndex:4];
    [enc setBytes:&C length:sizeof(int) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  } else {
    [enc setComputePipelineState:ms->p_ln_bwd_dx];
    [enc setBuffer:ms->acts_buf offset:dx_off atIndex:0];
    [enc setBuffer:ms->acts_buf offset:dout_off atIndex:1];
    [enc setBuffer:ms->acts_buf offset:inp_off atIndex:2];
    [enc setBuffer:ms->params_buf offset:w_off atIndex:3];
    [enc setBuffer:ms->acts_buf offset:mean_off atIndex:4];
    [enc setBuffer:ms->acts_buf offset:rstd_off atIndex:5];
    [enc setBytes:&C length:sizeof(int) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ms->p_ln_bwd_dwdb];
    [enc setBuffer:ms->grads_buf offset:dw_off atIndex:0];
    [enc setBuffer:ms->grads_buf offset:db_off atIndex:1];
    [enc setBuffer:ms->acts_buf offset:dout_off atIndex:2];
    [enc setBuffer:ms->acts_buf offset:inp_off atIndex:3];
    [enc setBuffer:ms->acts_buf offset:mean_off atIndex:4];
    [enc setBuffer:ms->acts_buf offset:rstd_off atIndex:5];
    [enc setBytes:&BT length:sizeof(int) atIndex:6];
    [enc setBytes:&C length:sizeof(int) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  }
  [enc endEncoding];
}

static void encode_rope(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  size_t qkv_off,
  int B, int T, int C, int NH, int inv
) {
  int half_hs = (C / NH) / 2;
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setBuffer:ms->acts_buf offset:qkv_off atIndex:0];
  [enc setBytes:&B length:sizeof(int) atIndex:1];
  [enc setBytes:&T length:sizeof(int) atIndex:2];
  [enc setBytes:&C length:sizeof(int) atIndex:3];
  [enc setBytes:&NH length:sizeof(int) atIndex:4];
  [enc setBytes:&inv length:sizeof(int) atIndex:5];
  dispatch_1d(enc, ms->p_rope, (size_t)B * (size_t)T * (size_t)NH * (size_t)half_hs, 256);
  [enc endEncoding];
}

static void encode_linear_fwd_buf(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  id<MTLBuffer> out_buf, size_t out_off,
  id<MTLBuffer> inp_buf, size_t inp_off,
  size_t w_off, size_t b_off,
  int has_bias,
  int BT, int K, int N
) {
  encode_sgemm(ms, cmd, 0, 0, BT, N, K,
               inp_buf, inp_off,
               ms->params_buf, w_off,
               out_buf, out_off, 0);
  if (has_bias) {
    encode_add_bias(ms, cmd, out_buf, out_off, ms->params_buf, b_off, BT, N);
  }
}

static inline void encode_linear_fwd(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  size_t out_off, size_t inp_off,
  size_t w_off, size_t b_off,
  int has_bias,
  int BT, int K, int N
) {
  encode_linear_fwd_buf(ms, cmd, ms->acts_buf, out_off, ms->acts_buf, inp_off, w_off, b_off, has_bias, BT, K, N);
}

static void encode_linear_bwd_buf(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  id<MTLBuffer> dinp_buf, size_t dinp_off,
  size_t dw_off, size_t db_off,
  id<MTLBuffer> dout_buf, size_t dout_off,
  id<MTLBuffer> inp_buf, size_t inp_off,
  size_t w_off,
  int has_bias,
  int BT, int K, int N
) {
  encode_sgemm(ms, cmd, 0, 1, BT, K, N,
               dout_buf, dout_off,
               ms->params_buf, w_off,
               dinp_buf, dinp_off, 0);
  encode_sgemm(ms, cmd, 1, 0, K, N, BT,
               inp_buf, inp_off,
               dout_buf, dout_off,
               ms->grads_buf, dw_off, 1);
  if (has_bias) {
    encode_bias_bwd(ms, cmd, ms->grads_buf, db_off, dout_buf, dout_off, BT, N);
  }
}

static inline void encode_linear_bwd(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  size_t dinp_off, size_t dw_off, size_t db_off,
  size_t dout_off, size_t inp_off, size_t w_off,
  int has_bias,
  int BT, int K, int N
) {
  encode_linear_bwd_buf(ms, cmd, ms->acts_buf, dinp_off, dw_off, db_off,
                        ms->acts_buf, dout_off, ms->acts_buf, inp_off, w_off, has_bias, BT, K, N);
}

static void encode_forward(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  size_t io_byte_off,
  size_t loss_byte_off,
  int B, int T,
  int training,
  int has_targets,
  float loss_grad_scale,
  const uint32_t *attn_seeds,
  const uint32_t *mlp_seeds
) {
  int C = ms->desc.embed_dim;
  int L = ms->desc.num_layers;
  int NH = ms->desc.num_heads;
  int hs = C / NH;
  int V = ms->desc.vocab_size;
  int arch = ms->desc.arch;
  int is_llama = (arch >= 1) ? 1 : 0;
  int use_qk_norm = (arch == 2) ? 1 : 0;
  int has_bias = (arch == 0) ? 1 : 0;
  int ff = ms->desc.ff_dim > 0 ? ms->desc.ff_dim : (4 * C);
  int ff_pre = is_llama ? (2 * ff) : ff;
  int BT = B * T;
  int BNH = B * NH;
  size_t F = sizeof(float);
  float att_scale = 1.0f / sqrtf((float)hs);
  float drop_p = training ? ms->desc.dropout : 0.0f;
  int use_drop = (drop_p > 0.0f) ? 1 : 0;
  uint32_t drop_thresh = use_drop ? (uint32_t)((1.0 - (double)drop_p) * 4294967296.0) : 0u;
  float drop_scale = use_drop ? (1.0f / (1.0f - drop_p)) : 1.0f;

  // 1. Token (+ Position for GPT-2) embedding forward
  {
    int has_wpe = (arch == 0) ? 1 : 0;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setBuffer:ms->acts_buf offset:ms->off_encoded atIndex:0];
    [enc setBuffer:ms->inputs_buf offset:io_byte_off atIndex:1];
    [enc setBuffer:ms->params_buf offset:p_off(ms, P_WTE) atIndex:2];
    [enc setBuffer:ms->params_buf offset:(has_wpe ? p_off(ms, P_WPE) : 0) atIndex:3];
    [enc setBytes:&B length:sizeof(int) atIndex:4];
    [enc setBytes:&T length:sizeof(int) atIndex:5];
    [enc setBytes:&C length:sizeof(int) atIndex:6];
    [enc setBytes:&has_wpe length:sizeof(int) atIndex:7];
    dispatch_1d(enc, ms->p_encoder_fwd, (size_t)BT * (size_t)C, 256);
    [enc endEncoding];
  }

  // 2. Transformer blocks
  for (int l = 0; l < L; l++) {
    size_t x_off      = (l == 0) ? ms->off_encoded : (ms->off_resid2 + (size_t)(l - 1) * BT * C * F);
    size_t ln1_off    = ms->off_ln1 + (size_t)l * BT * C * F;
    size_t ln1_m_off  = ms->off_ln1_mean + (size_t)l * BT * F;
    size_t ln1_r_off  = ms->off_ln1_rstd + (size_t)l * BT * F;
    size_t qkv_off    = ms->off_qkv + (size_t)l * BT * 3 * C * F;
    size_t probs_off  = ms->off_att_probs + (size_t)l * (size_t)BNH * T * T * F;
    size_t att_off    = ms->off_att_out + (size_t)l * BT * C * F;
    size_t resid1_off = ms->off_resid1 + (size_t)l * BT * C * F;
    size_t ln2_off    = ms->off_ln2 + (size_t)l * BT * C * F;
    size_t ln2_m_off  = ms->off_ln2_mean + (size_t)l * BT * F;
    size_t ln2_r_off  = ms->off_ln2_rstd + (size_t)l * BT * F;
    size_t fc1p_off   = ms->off_fc1_pre + (size_t)l * BT * (size_t)ff_pre * F;
    size_t fc1a_off   = ms->off_fc1_act + (size_t)l * BT * (size_t)ff * F;
    size_t resid2_off = ms->off_resid2 + (size_t)l * BT * C * F;

    // Pre-Norm Attention
    encode_norm_fwd(ms, cmd, ln1_off, ln1_m_off, ln1_r_off, x_off,
                    p_off(ms, P_LN1_W) + (size_t)l * C * F,
                    p_off(ms, P_LN1_B) + (size_t)l * C * F, BT, C);
    encode_linear_fwd(ms, cmd, qkv_off, ln1_off,
                      p_off(ms, P_QKVW) + (size_t)l * C * 3 * C * F,
                      p_off(ms, P_QKVB) + (size_t)l * 3 * C * F, has_bias, BT, C, 3 * C);
    if (use_qk_norm) {
      size_t qkr_off = ms->off_qk_rstd + (size_t)l * BT * (size_t)(2 * NH) * F;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:qkv_off atIndex:0];
      [enc setBuffer:ms->acts_buf offset:qkr_off atIndex:1];
      [enc setBytes:&BT length:sizeof(int) atIndex:2];
      [enc setBytes:&C length:sizeof(int) atIndex:3];
      [enc setBytes:&NH length:sizeof(int) atIndex:4];
      dispatch_1d(enc, ms->p_qknorm_fwd, (size_t)BT * (size_t)NH * 2u, 256);
      [enc endEncoding];
    }
    if (is_llama) {
      encode_rope(ms, cmd, qkv_off, B, T, C, NH, 0);
    }

    // Batched MPS Attention forward:
    // (a) Unpack QKV -> Q, K, V [B*NH, T, hs]
    {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:ms->off_q_h atIndex:0];
      [enc setBuffer:ms->acts_buf offset:ms->off_k_h atIndex:1];
      [enc setBuffer:ms->acts_buf offset:ms->off_v_h atIndex:2];
      [enc setBuffer:ms->acts_buf offset:qkv_off atIndex:3];
      [enc setBytes:&B length:sizeof(int) atIndex:4];
      [enc setBytes:&T length:sizeof(int) atIndex:5];
      [enc setBytes:&C length:sizeof(int) atIndex:6];
      [enc setBytes:&NH length:sizeof(int) atIndex:7];
      dispatch_1d(enc, ms->p_qkv_unpack, (size_t)BT * (size_t)C, 256);
      [enc endEncoding];
    }
    // (b) scores = Q @ K^T * (1/sqrt(hs))  [B*NH, T, T]
    encode_sgemm_batched(ms, cmd, 0, 1, T, T, hs, BNH, att_scale,
                         ms->acts_buf, ms->off_q_h,
                         ms->acts_buf, ms->off_k_h,
                         ms->probs_buf, probs_off, 0);
    // (c) Causal softmax (+ optional dropout into p_drop)
    {
      HostSoftmaxParams sp = {
        .T = T, .scale = att_scale,
        .drop_seed = attn_seeds ? attn_seeds[l] : 0u,
        .drop_thresh = drop_thresh,
        .drop_scale = drop_scale,
        .use_drop = use_drop
      };
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:ms->p_softmax_fwd];
      [enc setBuffer:ms->probs_buf offset:probs_off atIndex:0];
      [enc setBuffer:ms->probs_buf offset:ms->off_p_drop atIndex:1];
      [enc setBytes:&sp length:sizeof(sp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BNH * (NSUInteger)T, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
    }
    // (d) att_h = P_eff @ V  [B*NH, T, hs]
    encode_sgemm_batched(ms, cmd, 0, 0, T, hs, T, BNH, 1.0f,
                         ms->probs_buf, use_drop ? ms->off_p_drop : probs_off,
                         ms->acts_buf, ms->off_v_h,
                         ms->acts_buf, ms->off_att_h, 0);
    // (e) Pack att_h -> att_out [B, T, C]
    {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:att_off atIndex:0];
      [enc setBuffer:ms->acts_buf offset:ms->off_att_h atIndex:1];
      [enc setBytes:&B length:sizeof(int) atIndex:2];
      [enc setBytes:&T length:sizeof(int) atIndex:3];
      [enc setBytes:&C length:sizeof(int) atIndex:4];
      [enc setBytes:&NH length:sizeof(int) atIndex:5];
      dispatch_1d(enc, ms->p_att_pack, (size_t)BT * (size_t)C, 256);
      [enc endEncoding];
    }

    encode_linear_fwd(ms, cmd, resid1_off, att_off,
                      p_off(ms, P_ATTPROJ_W) + (size_t)l * C * C * F,
                      p_off(ms, P_ATTPROJ_B) + (size_t)l * C * F, has_bias, BT, C, C);
    {
      int N = BT * C;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:resid1_off atIndex:0];
      [enc setBuffer:ms->acts_buf offset:x_off atIndex:1];
      [enc setBytes:&N length:sizeof(int) atIndex:2];
      dispatch_1d(enc, ms->p_resid_add, (size_t)N, 256);
      [enc endEncoding];
    }

    // Pre-Norm FeedForward (GELU for GPT-2, SwiGLU for Llama)
    encode_norm_fwd(ms, cmd, ln2_off, ln2_m_off, ln2_r_off, resid1_off,
                    p_off(ms, P_LN2_W) + (size_t)l * C * F,
                    p_off(ms, P_LN2_B) + (size_t)l * C * F, BT, C);
    encode_linear_fwd_buf(ms, cmd, ms->mlp_buf, fc1p_off, ms->acts_buf, ln2_off,
                          p_off(ms, P_FC1_W) + (size_t)l * C * (size_t)ff_pre * F,
                          p_off(ms, P_FC1_B) + (size_t)l * (size_t)ff_pre * F, has_bias, BT, C, ff_pre);
    if (is_llama) {
      uint32_t mseed = mlp_seeds ? mlp_seeds[l] : 0u;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->mlp_buf offset:fc1a_off atIndex:0];
      [enc setBuffer:ms->mlp_buf offset:fc1p_off atIndex:1];
      [enc setBytes:&BT length:sizeof(int) atIndex:2];
      [enc setBytes:&ff length:sizeof(int) atIndex:3];
      [enc setBytes:&mseed length:sizeof(uint32_t) atIndex:4];
      [enc setBytes:&drop_thresh length:sizeof(uint32_t) atIndex:5];
      [enc setBytes:&drop_scale length:sizeof(float) atIndex:6];
      [enc setBytes:&use_drop length:sizeof(int) atIndex:7];
      dispatch_1d(enc, ms->p_swiglu_fwd, (size_t)BT * (size_t)ff, 256);
      [enc endEncoding];
    } else {
      int N = BT * ff;
      uint32_t mseed = mlp_seeds ? mlp_seeds[l] : 0u;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->mlp_buf offset:fc1a_off atIndex:0];
      [enc setBuffer:ms->mlp_buf offset:fc1p_off atIndex:1];
      [enc setBytes:&N length:sizeof(int) atIndex:2];
      [enc setBytes:&mseed length:sizeof(uint32_t) atIndex:3];
      [enc setBytes:&drop_thresh length:sizeof(uint32_t) atIndex:4];
      [enc setBytes:&drop_scale length:sizeof(float) atIndex:5];
      [enc setBytes:&use_drop length:sizeof(int) atIndex:6];
      dispatch_1d(enc, ms->p_gelu_fwd, (size_t)N, 256);
      [enc endEncoding];
    }
    encode_linear_fwd_buf(ms, cmd, ms->acts_buf, resid2_off, ms->mlp_buf, fc1a_off,
                          p_off(ms, P_FC2_W) + (size_t)l * (size_t)ff * C * F,
                          p_off(ms, P_FC2_B) + (size_t)l * C * F, has_bias, BT, ff, C);
    {
      int N = BT * C;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:resid2_off atIndex:0];
      [enc setBuffer:ms->acts_buf offset:resid1_off atIndex:1];
      [enc setBytes:&N length:sizeof(int) atIndex:2];
      dispatch_1d(enc, ms->p_resid_add, (size_t)N, 256);
      [enc endEncoding];
    }
  }

  // 3. Final Norm + LM Head
  size_t last_x_off = ms->off_resid2 + (size_t)(L - 1) * BT * C * F;
  encode_norm_fwd(ms, cmd, ms->off_lnf, ms->off_lnf_mean, ms->off_lnf_rstd, last_x_off,
                  p_off(ms, P_LNF_W), p_off(ms, P_LNF_B), BT, C);

  if (ms->desc.tie_weights) {
    encode_sgemm(ms, cmd, 0, 1, BT, V, C,
                 ms->acts_buf, ms->off_lnf,
                 ms->params_buf, p_off(ms, P_WTE),
                 ms->logits_buf, ms->off_logits, 0);
  } else {
    encode_sgemm(ms, cmd, 0, 0, BT, V, C,
                 ms->acts_buf, ms->off_lnf,
                 ms->params_buf, p_off(ms, P_LM_HEAD),
                 ms->logits_buf, ms->off_logits, 0);
  }

  // 4. Cross-Entropy forward (+ backward into d_logits if loss_grad_scale > 0)
  if (has_targets) {
    float ce_scale = loss_grad_scale;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ms->p_ce];
    [enc setBuffer:ms->logits_buf offset:ms->off_d_logits atIndex:0];
    [enc setBuffer:ms->losses_buf offset:loss_byte_off atIndex:1];
    [enc setBuffer:ms->logits_buf offset:ms->off_logits atIndex:2];
    [enc setBuffer:ms->targets_buf offset:io_byte_off atIndex:3];
    [enc setBytes:&V length:sizeof(int) atIndex:4];
    [enc setBytes:&ce_scale length:sizeof(float) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
  }
}

static void encode_backward(
  MetalState *ms,
  id<MTLCommandBuffer> cmd,
  size_t io_byte_off,
  int B, int T,
  int training,
  const uint32_t *attn_seeds,
  const uint32_t *mlp_seeds
) {
  int C = ms->desc.embed_dim;
  int L = ms->desc.num_layers;
  int NH = ms->desc.num_heads;
  int hs = C / NH;
  int V = ms->desc.vocab_size;
  int arch = ms->desc.arch;
  int is_llama = (arch >= 1) ? 1 : 0;
  int use_qk_norm = (arch == 2) ? 1 : 0;
  int has_bias = (arch == 0) ? 1 : 0;
  int ff = ms->desc.ff_dim > 0 ? ms->desc.ff_dim : (4 * C);
  int ff_pre = is_llama ? (2 * ff) : ff;
  int BT = B * T;
  int BNH = B * NH;
  size_t F = sizeof(float);
  float att_scale = 1.0f / sqrtf((float)hs);
  float drop_p = training ? ms->desc.dropout : 0.0f;
  int use_drop = (drop_p > 0.0f) ? 1 : 0;
  uint32_t drop_thresh = use_drop ? (uint32_t)((1.0 - (double)drop_p) * 4294967296.0) : 0u;
  float drop_scale = use_drop ? (1.0f / (1.0f - drop_p)) : 1.0f;

  // 1. LM Head backward -> d_tmp [BT, C]
  if (ms->desc.tie_weights) {
    encode_sgemm(ms, cmd, 0, 0, BT, C, V,
                 ms->logits_buf, ms->off_d_logits,
                 ms->params_buf, p_off(ms, P_WTE),
                 ms->acts_buf, ms->off_d_tmp, 0);
    encode_sgemm(ms, cmd, 1, 0, V, C, BT,
                 ms->logits_buf, ms->off_d_logits,
                 ms->acts_buf, ms->off_lnf,
                 ms->grads_buf, p_off(ms, P_WTE), 1);
  } else {
    encode_sgemm(ms, cmd, 0, 1, BT, C, V,
                 ms->logits_buf, ms->off_d_logits,
                 ms->params_buf, p_off(ms, P_LM_HEAD),
                 ms->acts_buf, ms->off_d_tmp, 0);
    encode_sgemm(ms, cmd, 1, 0, C, V, BT,
                 ms->acts_buf, ms->off_lnf,
                 ms->logits_buf, ms->off_d_logits,
                 ms->grads_buf, p_off(ms, P_LM_HEAD), 1);
  }

  // 2. Zero d_resid, then Final Norm backward -> d_resid
  {
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit fillBuffer:ms->acts_buf range:NSMakeRange(ms->off_d_resid, (size_t)BT * C * F) value:0];
    [blit endEncoding];
  }
  size_t last_x_off = ms->off_resid2 + (size_t)(L - 1) * BT * C * F;
  encode_norm_bwd(ms, cmd, ms->off_d_resid,
                  p_off(ms, P_LNF_W), p_off(ms, P_LNF_B),
                  ms->off_d_tmp, last_x_off,
                  p_off(ms, P_LNF_W), ms->off_lnf_mean, ms->off_lnf_rstd, BT, C);

  // 3. Transformer blocks backward
  for (int l = L - 1; l >= 0; l--) {
    size_t x_off      = (l == 0) ? ms->off_encoded : (ms->off_resid2 + (size_t)(l - 1) * BT * C * F);
    size_t ln1_off    = ms->off_ln1 + (size_t)l * BT * C * F;
    size_t ln1_m_off  = ms->off_ln1_mean + (size_t)l * BT * F;
    size_t ln1_r_off  = ms->off_ln1_rstd + (size_t)l * BT * F;
    size_t qkv_off    = ms->off_qkv + (size_t)l * BT * 3 * C * F;
    size_t probs_off  = ms->off_att_probs + (size_t)l * (size_t)BNH * T * T * F;
    size_t att_off    = ms->off_att_out + (size_t)l * BT * C * F;
    size_t resid1_off = ms->off_resid1 + (size_t)l * BT * C * F;
    size_t ln2_off    = ms->off_ln2 + (size_t)l * BT * C * F;
    size_t ln2_m_off  = ms->off_ln2_mean + (size_t)l * BT * F;
    size_t ln2_r_off  = ms->off_ln2_rstd + (size_t)l * BT * F;
    size_t fc1p_off   = ms->off_fc1_pre + (size_t)l * BT * (size_t)ff_pre * F;
    size_t fc1a_off   = ms->off_fc1_act + (size_t)l * BT * (size_t)ff * F;

    // FeedForward backward
    if (is_llama) {
      encode_linear_bwd_buf(ms, cmd, ms->acts_buf, ms->off_d_fc1_act,
                            p_off(ms, P_FC2_W) + (size_t)l * (size_t)ff * C * F,
                            p_off(ms, P_FC2_B) + (size_t)l * C * F,
                            ms->acts_buf, ms->off_d_resid,
                            ms->mlp_buf, fc1a_off,
                            p_off(ms, P_FC2_W) + (size_t)l * (size_t)ff * C * F, has_bias, BT, ff, C);
      uint32_t mseed = mlp_seeds ? mlp_seeds[l] : 0u;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_fc1 atIndex:0];
      [enc setBuffer:ms->mlp_buf offset:fc1p_off atIndex:1];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_fc1_act atIndex:2];
      [enc setBytes:&BT length:sizeof(int) atIndex:3];
      [enc setBytes:&ff length:sizeof(int) atIndex:4];
      [enc setBytes:&mseed length:sizeof(uint32_t) atIndex:5];
      [enc setBytes:&drop_thresh length:sizeof(uint32_t) atIndex:6];
      [enc setBytes:&drop_scale length:sizeof(float) atIndex:7];
      [enc setBytes:&use_drop length:sizeof(int) atIndex:8];
      dispatch_1d(enc, ms->p_swiglu_bwd, (size_t)BT * (size_t)ff, 256);
      [enc endEncoding];
    } else {
      encode_linear_bwd_buf(ms, cmd, ms->acts_buf, ms->off_d_fc1,
                            p_off(ms, P_FC2_W) + (size_t)l * (size_t)ff * C * F,
                            p_off(ms, P_FC2_B) + (size_t)l * C * F,
                            ms->acts_buf, ms->off_d_resid,
                            ms->mlp_buf, fc1a_off,
                            p_off(ms, P_FC2_W) + (size_t)l * (size_t)ff * C * F, has_bias, BT, ff, C);
      int N = BT * ff;
      uint32_t mseed = mlp_seeds ? mlp_seeds[l] : 0u;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_fc1 atIndex:0];
      [enc setBuffer:ms->mlp_buf offset:fc1p_off atIndex:1];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_fc1 atIndex:2];
      [enc setBytes:&N length:sizeof(int) atIndex:3];
      [enc setBytes:&mseed length:sizeof(uint32_t) atIndex:4];
      [enc setBytes:&drop_thresh length:sizeof(uint32_t) atIndex:5];
      [enc setBytes:&drop_scale length:sizeof(float) atIndex:6];
      [enc setBytes:&use_drop length:sizeof(int) atIndex:7];
      dispatch_1d(enc, ms->p_gelu_bwd, (size_t)N, 256);
      [enc endEncoding];
    }
    encode_linear_bwd(ms, cmd, ms->off_d_tmp,
                      p_off(ms, P_FC1_W) + (size_t)l * C * (size_t)ff_pre * F,
                      p_off(ms, P_FC1_B) + (size_t)l * (size_t)ff_pre * F,
                      ms->off_d_fc1, ln2_off,
                      p_off(ms, P_FC1_W) + (size_t)l * C * (size_t)ff_pre * F, has_bias, BT, C, ff_pre);
    encode_norm_bwd(ms, cmd, ms->off_d_resid,
                    p_off(ms, P_LN2_W) + (size_t)l * C * F,
                    p_off(ms, P_LN2_B) + (size_t)l * C * F,
                    ms->off_d_tmp, resid1_off,
                    p_off(ms, P_LN2_W) + (size_t)l * C * F, ln2_m_off, ln2_r_off, BT, C);

    // Attention backward via Batched MPS
    encode_linear_bwd(ms, cmd, ms->off_d_tmp,
                      p_off(ms, P_ATTPROJ_W) + (size_t)l * C * C * F,
                      p_off(ms, P_ATTPROJ_B) + (size_t)l * C * F,
                      ms->off_d_resid, att_off,
                      p_off(ms, P_ATTPROJ_W) + (size_t)l * C * C * F, has_bias, BT, C, C);
    // (a) Unpack QKV -> Q, K, V and d_tmp -> dO (in off_att_h)
    {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:ms->off_q_h atIndex:0];
      [enc setBuffer:ms->acts_buf offset:ms->off_k_h atIndex:1];
      [enc setBuffer:ms->acts_buf offset:ms->off_v_h atIndex:2];
      [enc setBuffer:ms->acts_buf offset:qkv_off atIndex:3];
      [enc setBytes:&B length:sizeof(int) atIndex:4];
      [enc setBytes:&T length:sizeof(int) atIndex:5];
      [enc setBytes:&C length:sizeof(int) atIndex:6];
      [enc setBytes:&NH length:sizeof(int) atIndex:7];
      dispatch_1d(enc, ms->p_qkv_unpack, (size_t)BT * (size_t)C, 256);

      [enc setBuffer:ms->acts_buf offset:ms->off_att_h atIndex:0];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_tmp atIndex:1];
      [enc setBytes:&B length:sizeof(int) atIndex:2];
      [enc setBytes:&T length:sizeof(int) atIndex:3];
      [enc setBytes:&C length:sizeof(int) atIndex:4];
      [enc setBytes:&NH length:sizeof(int) atIndex:5];
      dispatch_1d(enc, ms->p_att_unpack_do, (size_t)BT * (size_t)C, 256);
      [enc endEncoding];
    }
    // (b) dP_raw = dO @ V^T  [B*NH, T, T]
    encode_sgemm_batched(ms, cmd, 0, 1, T, T, hs, BNH, 1.0f,
                         ms->acts_buf, ms->off_att_h,
                         ms->acts_buf, ms->off_v_h,
                         ms->probs_buf, ms->off_d_scores, 0);
    // (c) Softmax + dropout backward -> dS (and p_drop if use_drop)
    {
      HostSoftmaxParams sp = {
        .T = T, .scale = att_scale,
        .drop_seed = attn_seeds ? attn_seeds[l] : 0u,
        .drop_thresh = drop_thresh,
        .drop_scale = drop_scale,
        .use_drop = use_drop
      };
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:ms->p_softmax_bwd];
      [enc setBuffer:ms->probs_buf offset:ms->off_d_scores atIndex:0];
      [enc setBuffer:ms->probs_buf offset:ms->off_p_drop atIndex:1];
      [enc setBuffer:ms->probs_buf offset:probs_off atIndex:2];
      [enc setBytes:&sp length:sizeof(sp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BNH * (NSUInteger)T, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
    }
    // (d) dV = P_eff^T @ dO, dQ = dS @ K, dK = dS^T @ Q
    encode_sgemm_batched(ms, cmd, 1, 0, T, hs, T, BNH, 1.0f,
                         ms->probs_buf, use_drop ? ms->off_p_drop : probs_off,
                         ms->acts_buf, ms->off_att_h,
                         ms->acts_buf, ms->off_dv_h, 0);
    encode_sgemm_batched(ms, cmd, 0, 0, T, hs, T, BNH, 1.0f,
                         ms->probs_buf, ms->off_d_scores,
                         ms->acts_buf, ms->off_k_h,
                         ms->acts_buf, ms->off_dq_h, 0);
    encode_sgemm_batched(ms, cmd, 1, 0, T, hs, T, BNH, 1.0f,
                         ms->probs_buf, ms->off_d_scores,
                         ms->acts_buf, ms->off_q_h,
                         ms->acts_buf, ms->off_dk_h, 0);
    // (e) Pack dQ, dK, dV -> d_qkv [B, T, 3*C]
    {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_qkv atIndex:0];
      [enc setBuffer:ms->acts_buf offset:ms->off_dq_h atIndex:1];
      [enc setBuffer:ms->acts_buf offset:ms->off_dk_h atIndex:2];
      [enc setBuffer:ms->acts_buf offset:ms->off_dv_h atIndex:3];
      [enc setBytes:&B length:sizeof(int) atIndex:4];
      [enc setBytes:&T length:sizeof(int) atIndex:5];
      [enc setBytes:&C length:sizeof(int) atIndex:6];
      [enc setBytes:&NH length:sizeof(int) atIndex:7];
      dispatch_1d(enc, ms->p_qkv_pack_grad, (size_t)BT * (size_t)C, 256);
      [enc endEncoding];
    }

    if (is_llama) {
      encode_rope(ms, cmd, ms->off_d_qkv, B, T, C, NH, 1);
    }
    if (use_qk_norm) {
      size_t qkr_off = ms->off_qk_rstd + (size_t)l * BT * (size_t)(2 * NH) * F;
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_qkv atIndex:0];
      [enc setBuffer:ms->acts_buf offset:qkv_off atIndex:1];
      [enc setBuffer:ms->acts_buf offset:qkr_off atIndex:2];
      [enc setBytes:&BT length:sizeof(int) atIndex:3];
      [enc setBytes:&T length:sizeof(int) atIndex:4];
      [enc setBytes:&C length:sizeof(int) atIndex:5];
      [enc setBytes:&NH length:sizeof(int) atIndex:6];
      dispatch_1d(enc, ms->p_qknorm_bwd, (size_t)BT * (size_t)NH * 2u, 256);
      [enc endEncoding];
    }
    encode_linear_bwd(ms, cmd, ms->off_d_tmp,
                      p_off(ms, P_QKVW) + (size_t)l * C * 3 * C * F,
                      p_off(ms, P_QKVB) + (size_t)l * 3 * C * F,
                      ms->off_d_qkv, ln1_off,
                      p_off(ms, P_QKVW) + (size_t)l * C * 3 * C * F, has_bias, BT, C, 3 * C);
    encode_norm_bwd(ms, cmd, ms->off_d_resid,
                    p_off(ms, P_LN1_W) + (size_t)l * C * F,
                    p_off(ms, P_LN1_B) + (size_t)l * C * F,
                    ms->off_d_tmp, x_off,
                    p_off(ms, P_LN1_W) + (size_t)l * C * F, ln1_m_off, ln1_r_off, BT, C);
  }

  // 4. Encoder backward (WPE for GPT-2 + WTE)
  {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (arch == 0) {
      [enc setBuffer:ms->grads_buf offset:p_off(ms, P_WPE) atIndex:0];
      [enc setBuffer:ms->acts_buf offset:ms->off_d_resid atIndex:1];
      [enc setBytes:&B length:sizeof(int) atIndex:2];
      [enc setBytes:&T length:sizeof(int) atIndex:3];
      [enc setBytes:&C length:sizeof(int) atIndex:4];
      dispatch_1d(enc, ms->p_encoder_bwd_wpe, (size_t)T * (size_t)C, 256);
    }

    [enc setBuffer:ms->grads_buf offset:p_off(ms, P_WTE) atIndex:0];
    [enc setBuffer:ms->acts_buf offset:ms->off_d_resid atIndex:1];
    [enc setBuffer:ms->inputs_buf offset:io_byte_off atIndex:2];
    [enc setBytes:&BT length:sizeof(int) atIndex:3];
    [enc setBytes:&C length:sizeof(int) atIndex:4];
    dispatch_1d(enc, ms->p_encoder_bwd_wte, (size_t)BT * (size_t)C, 256);
    [enc endEncoding];
  }
}

// ----------------------------------------------------------------------------
// Public C API
// ----------------------------------------------------------------------------

MetalState *metal_create(
  const MetalModelDesc *desc,
  const float *init_params,
  const float *init_m,
  const float *init_v,
  float **out_params_ptr,
  float **out_grads_ptr,
  float **out_m_ptr,
  float **out_v_ptr
) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev || !MPSSupportsMTLDevice(dev)) {
      fprintf(stderr, "[metal] no MPS-capable Metal GPU found\n");
      return NULL;
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_0;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalShaderSource options:opts error:&err];
    if (!lib) {
      fprintf(stderr, "[metal] shader compilation failed: %s\n", err.localizedDescription.UTF8String);
      return NULL;
    }

    MetalState *ms = (MetalState *)calloc(1, sizeof(MetalState));
    ms->desc = *desc;
    snprintf(ms->dev_name, sizeof(ms->dev_name), "%s", dev.name.UTF8String);
    ms->device = dev;
    ms->queue = [dev newCommandQueue];
    ms->library = lib;

    ms->p_encoder_fwd     = make_pipeline(dev, lib, @"encoder_fwd_k");
    ms->p_encoder_bwd_wpe = make_pipeline(dev, lib, @"encoder_bwd_wpe_k");
    ms->p_encoder_bwd_wte = make_pipeline(dev, lib, @"encoder_bwd_wte_k");
    ms->p_ln_fwd          = make_pipeline(dev, lib, @"layernorm_fwd_k");
    ms->p_ln_bwd_dx       = make_pipeline(dev, lib, @"layernorm_bwd_dx_k");
    ms->p_ln_bwd_dwdb     = make_pipeline(dev, lib, @"layernorm_bwd_dwdb_k");
    ms->p_add_bias        = make_pipeline(dev, lib, @"add_bias_k");
    ms->p_bias_bwd        = make_pipeline(dev, lib, @"bias_bwd_k");
    ms->p_resid_add       = make_pipeline(dev, lib, @"residual_add_k");
    ms->p_gelu_fwd        = make_pipeline(dev, lib, @"gelu_dropout_fwd_k");
    ms->p_gelu_bwd        = make_pipeline(dev, lib, @"gelu_dropout_bwd_k");
    ms->p_rms_fwd         = make_pipeline(dev, lib, @"rmsnorm_fwd_k");
    ms->p_rms_bwd_dx      = make_pipeline(dev, lib, @"rmsnorm_bwd_dx_k");
    ms->p_rms_bwd_dw      = make_pipeline(dev, lib, @"rmsnorm_bwd_dw_k");
    ms->p_rope            = make_pipeline(dev, lib, @"rope_k");
    ms->p_qknorm_fwd      = make_pipeline(dev, lib, @"qknorm_fwd_k");
    ms->p_qknorm_bwd      = make_pipeline(dev, lib, @"qknorm_bwd_k");
    ms->p_swiglu_fwd      = make_pipeline(dev, lib, @"swiglu_dropout_fwd_k");
    ms->p_swiglu_bwd      = make_pipeline(dev, lib, @"swiglu_dropout_bwd_k");
    ms->p_qkv_unpack      = make_pipeline(dev, lib, @"qkv_unpack_k");
    ms->p_att_pack        = make_pipeline(dev, lib, @"att_pack_k");
    ms->p_att_unpack_do   = make_pipeline(dev, lib, @"att_unpack_dout_k");
    ms->p_qkv_pack_grad   = make_pipeline(dev, lib, @"qkv_pack_grad_k");
    ms->p_softmax_fwd     = make_pipeline(dev, lib, @"causal_softmax_fwd_k");
    ms->p_softmax_bwd     = make_pipeline(dev, lib, @"causal_softmax_bwd_k");
    ms->p_ce              = make_pipeline(dev, lib, @"cross_entropy_k");
    ms->p_norm_sq         = make_pipeline(dev, lib, @"grad_norm_sq_k");
    ms->p_norm_red        = make_pipeline(dev, lib, @"grad_norm_reduce_k");
    ms->p_adamw           = make_pipeline(dev, lib, @"adamw_k");

    if (!ms->p_encoder_fwd || !ms->p_encoder_bwd_wte || !ms->p_qkv_unpack ||
        !ms->p_rms_fwd || !ms->p_rope || !ms->p_swiglu_fwd || !ms->p_swiglu_bwd ||
        !ms->p_softmax_fwd || !ms->p_softmax_bwd || !ms->p_ce || !ms->p_adamw) {
      metal_destroy(ms);
      return NULL;
    }

    size_t pbytes = align256(desc->num_params * sizeof(float));
    ms->params_buf = [dev newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
    ms->grads_buf  = [dev newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
    ms->m_buf      = [dev newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
    ms->v_buf      = [dev newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
    ms->norm_partials_buf = [dev newBufferWithLength:256 * sizeof(float) options:MTLResourceStorageModeShared];
    ms->norm_clip_buf     = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

    memcpy(ms->params_buf.contents, init_params, desc->num_params * sizeof(float));
    memset(ms->grads_buf.contents, 0, desc->num_params * sizeof(float));
    memcpy(ms->m_buf.contents, init_m, desc->num_params * sizeof(float));
    memcpy(ms->v_buf.contents, init_v, desc->num_params * sizeof(float));

    *out_params_ptr = (float *)ms->params_buf.contents;
    *out_grads_ptr  = (float *)ms->grads_buf.contents;
    *out_m_ptr      = (float *)ms->m_buf.contents;
    *out_v_ptr      = (float *)ms->v_buf.contents;
    return ms;
  }
}

void metal_destroy(MetalState *ms) {
  if (!ms) return;
  @autoreleasepool {
    for (int i = 0; i < ms->mm_cache_len; i++) ms->mm_cache[i].op = nil;
    ms->params_buf = nil;
    ms->grads_buf = nil;
    ms->m_buf = nil;
    ms->v_buf = nil;
    ms->norm_partials_buf = nil;
    ms->norm_clip_buf = nil;
    ms->acts_buf = nil;
    ms->probs_buf = nil;
    ms->mlp_buf = nil;
    ms->logits_buf = nil;
    ms->inputs_buf = nil;
    ms->targets_buf = nil;
    ms->losses_buf = nil;
    ms->p_encoder_fwd = nil;
    ms->p_encoder_bwd_wpe = nil;
    ms->p_encoder_bwd_wte = nil;
    ms->p_ln_fwd = nil;
    ms->p_ln_bwd_dx = nil;
    ms->p_ln_bwd_dwdb = nil;
    ms->p_add_bias = nil;
    ms->p_bias_bwd = nil;
    ms->p_resid_add = nil;
    ms->p_gelu_fwd = nil;
    ms->p_gelu_bwd = nil;
    ms->p_rms_fwd = nil;
    ms->p_rms_bwd_dx = nil;
    ms->p_rms_bwd_dw = nil;
    ms->p_rope = nil;
    ms->p_qknorm_fwd = nil;
    ms->p_qknorm_bwd = nil;
    ms->p_swiglu_fwd = nil;
    ms->p_swiglu_bwd = nil;
    ms->p_qkv_unpack = nil;
    ms->p_att_pack = nil;
    ms->p_att_unpack_do = nil;
    ms->p_qkv_pack_grad = nil;
    ms->p_softmax_fwd = nil;
    ms->p_softmax_bwd = nil;
    ms->p_ce = nil;
    ms->p_norm_sq = nil;
    ms->p_norm_red = nil;
    ms->p_adamw = nil;
    ms->library = nil;
    ms->queue = nil;
    ms->device = nil;
    free(ms);
  }
}

const char *metal_device_name(const MetalState *ms) {
  return ms ? ms->dev_name : "none";
}

void metal_zero_grad(MetalState *ms) {
  if (!ms) return;
  memset(ms->grads_buf.contents, 0, ms->desc.num_params * sizeof(float));
}

float metal_forward_backward(
  MetalState *ms,
  const uint32_t *inputs,
  const uint32_t *targets,
  int B,
  int T,
  int training,
  int do_backward,
  float loss_grad_scale,
  const uint32_t *attn_drop_seeds,
  const uint32_t *mlp_drop_seeds
) {
  @autoreleasepool {
    ensure_activations(ms, B, T, 1);
    size_t BT = (size_t)B * (size_t)T;
    memcpy(ms->inputs_buf.contents, inputs, BT * sizeof(uint32_t));
    size_t valid = 0;
    if (targets) {
      memcpy(ms->targets_buf.contents, targets, BT * sizeof(uint32_t));
      for (size_t i = 0; i < BT; i++) if (targets[i] != 0xFFFFFFFFu) valid++;
    }

    float ce_scale = (do_backward && valid > 0) ? (loss_grad_scale / (float)valid) : 0.0f;
    id<MTLCommandBuffer> cmd = [ms->queue commandBuffer];
    encode_forward(ms, cmd, 0, 0, B, T, training, targets != NULL,
                   ce_scale, attn_drop_seeds, mlp_drop_seeds);
    if (do_backward && targets && valid > 0) {
      encode_backward(ms, cmd, 0, B, T, training, attn_drop_seeds, mlp_drop_seeds);
    }
    [cmd commit];
    [cmd waitUntilCompleted];

    if (!targets || valid == 0) return 0.0f;
    const float *losses = (const float *)ms->losses_buf.contents;
    double sum = 0.0;
    for (size_t i = 0; i < BT; i++) sum += losses[i];
    return (float)(sum / (double)valid);
  }
}

float metal_train_step(
  MetalState *ms,
  const uint32_t *all_inputs,
  const uint32_t *all_targets,
  int grad_accum,
  int B,
  int T,
  const uint32_t *all_attn_seeds,
  const uint32_t *all_mlp_seeds,
  int opt_step,
  float lr,
  float beta1,
  float beta2,
  float eps,
  float weight_decay,
  float grad_clip,
  float *out_grad_norm
) {
  @autoreleasepool {
    ensure_activations(ms, B, T, grad_accum);
    size_t BT = (size_t)B * (size_t)T;
    int L = ms->desc.num_layers;
    memcpy(ms->inputs_buf.contents, all_inputs, (size_t)grad_accum * BT * sizeof(uint32_t));
    memcpy(ms->targets_buf.contents, all_targets, (size_t)grad_accum * BT * sizeof(uint32_t));

    id<MTLCommandBuffer> cmd = [ms->queue commandBuffer];

    {
      id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
      [blit fillBuffer:ms->grads_buf range:NSMakeRange(0, ms->desc.num_params * sizeof(float)) value:0];
      [blit endEncoding];
    }

    float grad_scale = 1.0f / (float)grad_accum;
    size_t valid_counts[64];
    for (int acc = 0; acc < grad_accum; acc++) {
      size_t io_off = (size_t)acc * BT * sizeof(uint32_t);
      size_t loss_off = (size_t)acc * BT * sizeof(float);
      const uint32_t *t_acc = all_targets + (size_t)acc * BT;
      size_t valid = 0;
      for (size_t i = 0; i < BT; i++) if (t_acc[i] != 0xFFFFFFFFu) valid++;
      if (acc < 64) valid_counts[acc] = valid;
      float ce_scale = valid > 0 ? (grad_scale / (float)valid) : 0.0f;
      const uint32_t *aseeds = all_attn_seeds + (size_t)acc * L;
      const uint32_t *mseeds = all_mlp_seeds + (size_t)acc * L;
      encode_forward(ms, cmd, io_off, loss_off, B, T, 1, 1, ce_scale, aseeds, mseeds);
      if (valid > 0) encode_backward(ms, cmd, io_off, B, T, 1, aseeds, mseeds);
    }

    {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      uint32_t nparams = (uint32_t)ms->desc.num_params;

      [enc setComputePipelineState:ms->p_norm_sq];
      [enc setBuffer:ms->norm_partials_buf offset:0 atIndex:0];
      [enc setBuffer:ms->grads_buf offset:0 atIndex:1];
      [enc setBytes:&nparams length:sizeof(uint32_t) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:ms->p_norm_red];
      [enc setBuffer:ms->norm_clip_buf offset:0 atIndex:0];
      [enc setBuffer:ms->norm_partials_buf offset:0 atIndex:1];
      [enc setBytes:&grad_clip length:sizeof(float) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      float bc1 = 1.0f / (1.0f - powf(beta1, (float)opt_step));
      float bc2 = 1.0f / (1.0f - powf(beta2, (float)opt_step));
      float one_m_b1 = 1.0f - beta1;
      float one_m_b2 = 1.0f - beta2;

      [enc setComputePipelineState:ms->p_adamw];
      for (int grp = 0; grp < 17; grp++) {
        size_t sz = ms->desc.param_sizes[grp];
        if (sz == 0) continue;
        size_t boff = ms->desc.param_offsets[grp] * sizeof(float);
        HostAdamWParams ap = {
          .sz = (uint32_t)sz,
          .lr = lr,
          .beta1 = beta1,
          .beta2 = beta2,
          .one_m_b1 = one_m_b1,
          .one_m_b2 = one_m_b2,
          .bc1 = bc1,
          .bc2 = bc2,
          .eps = eps,
          .lr_wd = ms->desc.param_decay[grp] ? (lr * weight_decay) : 0.0f
        };
        [enc setBuffer:ms->params_buf offset:boff atIndex:0];
        [enc setBuffer:ms->grads_buf offset:boff atIndex:1];
        [enc setBuffer:ms->m_buf offset:boff atIndex:2];
        [enc setBuffer:ms->v_buf offset:boff atIndex:3];
        [enc setBuffer:ms->norm_clip_buf offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        NSUInteger n_tgs = ((NSUInteger)sz + 255) / 256;
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc endEncoding];
    }

    [cmd commit];
    [cmd waitUntilCompleted];

    if (out_grad_norm) {
      *out_grad_norm = ((const float *)ms->norm_clip_buf.contents)[0];
    }
    const float *losses = (const float *)ms->losses_buf.contents;
    double mean_loss = 0.0;
    for (int acc = 0; acc < grad_accum; acc++) {
      const float *l_acc = losses + (size_t)acc * BT;
      double s = 0.0;
      for (size_t i = 0; i < BT; i++) s += l_acc[i];
      size_t v = (acc < 64) ? valid_counts[acc] : BT;
      if (v > 0) mean_loss += s / (double)v;
    }
    return (float)(mean_loss / (double)grad_accum);
  }
}
