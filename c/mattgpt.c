/*
 * MattGPT in C — Native GPT-2 training & inference engine
 *
 * Features:
 *   - Single contiguous memory arenas for params, grads, activations, AdamW moments
 *   - Apple Accelerate (cblas_sgemm on AMX) + Grand Central Dispatch parallelism on macOS
 *   - Portable pure-C fallback on Linux/other platforms
 *   - GPT-2 initialization (N(0, 0.02), zero biases, 1/sqrt(2*L) residual scaling)
 *   - Optional weight tying (--tie-weights)
 *   - Reads raw text bytes (.txt) directly or uint32 token files (.tokens.bin) via mmap
 *   - Fast binary checkpoints with full AdamW state & cosine LR resume
 *   - KV-cached sampling inference (temperature, top-k, top-p, repetition penalty)
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "bpe.h"

#ifdef USE_METAL
#include "metal_backend.h"
#endif

#ifdef USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#elif defined(USE_OPENBLAS)
#include <cblas.h>
#endif

#ifdef USE_GCD
#include <dispatch/dispatch.h>
#define PARALLEL_FOR(n, idx, body) \
  dispatch_apply((size_t)(n), DISPATCH_APPLY_AUTO, ^(size_t idx) { body; })
#else
#define PARALLEL_FOR(n, idx, body) \
  for (size_t idx = 0; idx < (size_t)(n); idx++) { body; }
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const float GELU_SCALING = 0.7978845608028654f; // sqrt(2 / pi)

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

// ----------------------------------------------------------------------------
// Deterministic PRNG (xorshift64* + Box-Muller + stateless dropout hash)
// ----------------------------------------------------------------------------

typedef struct {
  uint64_t state;
} Rng;

static inline uint64_t rng_u64(Rng *rng) {
  uint64_t x = rng->state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  rng->state = x;
  return x * 0x2545F4914F6CDD1DULL;
}

static inline float rng_f32(Rng *rng) {
  return (float)(rng_u64(rng) >> 40) / 16777216.0f;
}

static inline float rng_normal(Rng *rng) {
  float u1 = rng_f32(rng);
  if (u1 < 1e-7f) u1 = 1e-7f;
  float u2 = rng_f32(rng);
  return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

static inline float dropout_mask_val(
  uint32_t seed,
  uint32_t idx,
  uint32_t threshold,
  float scale
) {
  uint32_t x = seed ^ (idx * 0x9e3779b9u);
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x < threshold ? scale : 0.0f;
}

// ----------------------------------------------------------------------------
// BLAS / GEMM Abstraction
// ----------------------------------------------------------------------------

// C[M, N] = beta * C[M, N] + A_op[M, K] @ B_op[K, N]
static void sgemm_rm(
  int transA,
  int transB,
  int M,
  int N,
  int K,
  float alpha,
  const float *A,
  int lda,
  const float *B,
  int ldb,
  float beta,
  float *C,
  int ldc
) {
#if defined(USE_ACCELERATE) || defined(USE_OPENBLAS)
  cblas_sgemm(
    CblasRowMajor,
    transA ? CblasTrans : CblasNoTrans,
    transB ? CblasTrans : CblasNoTrans,
    M, N, K,
    alpha, A, lda, B, ldb, beta, C, ldc
  );
#else
  if (beta == 0.0f) {
    for (int i = 0; i < M; i++) memset(C + (size_t)i * ldc, 0, (size_t)N * sizeof(float));
  } else if (beta != 1.0f) {
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) C[(size_t)i * ldc + j] *= beta;
  }
  if (!transA && !transB) {
    for (int i = 0; i < M; i++) {
      float *ci = C + (size_t)i * ldc;
      const float *ai = A + (size_t)i * lda;
      for (int p = 0; p < K; p++) {
        float av = alpha * ai[p];
        const float *bp = B + (size_t)p * ldb;
        for (int j = 0; j < N; j++) ci[j] += av * bp[j];
      }
    }
  } else if (!transA && transB) {
    for (int i = 0; i < M; i++) {
      float *ci = C + (size_t)i * ldc;
      const float *ai = A + (size_t)i * lda;
      for (int j = 0; j < N; j++) {
        const float *bj = B + (size_t)j * ldb;
        float acc = 0.0f;
        for (int p = 0; p < K; p++) acc += ai[p] * bj[p];
        ci[j] += alpha * acc;
      }
    }
  } else if (transA && !transB) {
    for (int p = 0; p < K; p++) {
      const float *ap = A + (size_t)p * lda;
      const float *bp = B + (size_t)p * ldb;
      for (int i = 0; i < M; i++) {
        float av = alpha * ap[i];
        float *ci = C + (size_t)i * ldc;
        for (int j = 0; j < N; j++) ci[j] += av * bp[j];
      }
    }
  } else {
    for (int i = 0; i < M; i++) {
      for (int j = 0; j < N; j++) {
        float acc = 0.0f;
        for (int p = 0; p < K; p++) acc += A[(size_t)p * lda + i] * B[(size_t)j * ldb + p];
        C[(size_t)i * ldc + j] += alpha * acc;
      }
    }
  }
#endif
}

// ----------------------------------------------------------------------------
// Core Layer Kernels (Forward & Backward)
// ----------------------------------------------------------------------------

static void encoder_forward(
  float *out,
  const uint32_t *inp,
  const float *wte,
  const float *wpe,
  int B,
  int T,
  int C,
  int pos_offset
) {
  PARALLEL_FOR(B * T, idx, {
    int b = (int)(idx / (size_t)T);
    int t = (int)(idx % (size_t)T);
    uint32_t tok = inp[b * T + t];
    const float *te = wte + (size_t)tok * C;
    float *o = out + (size_t)(b * T + t) * C;
    if (wpe) {
      const float *pe = wpe + (size_t)(pos_offset + t) * C;
      for (int c = 0; c < C; c++) o[c] = te[c] + pe[c];
    } else {
      memcpy(o, te, (size_t)C * sizeof(float));
    }
  });
}

static void encoder_backward(
  float *dwte,
  float *dwpe,
  const float *dout,
  const uint32_t *inp,
  int B,
  int T,
  int C
) {
  for (int b = 0; b < B; b++) {
    for (int t = 0; t < T; t++) {
      const float *d = dout + (size_t)(b * T + t) * C;
      uint32_t tok = inp[b * T + t];
      float *gte = dwte + (size_t)tok * C;
      if (dwpe) {
        float *gpe = dwpe + (size_t)t * C;
        for (int c = 0; c < C; c++) {
          float v = d[c];
          gte[c] += v;
          gpe[c] += v;
        }
      } else {
        for (int c = 0; c < C; c++) gte[c] += d[c];
      }
    }
  }
}

static void rmsnorm_forward(
  float *out,
  float *rstd_out,
  const float *inp,
  const float *weight,
  int rows,
  int C
) {
  const float eps = 1e-5f;
  const float inv_c = 1.0f / (float)C;
  PARALLEL_FOR(rows, r, {
    const float *x = inp + r * (size_t)C;
    float *o = out + r * (size_t)C;
    float ss = 0.0f;
    for (int c = 0; c < C; c++) ss += x[c] * x[c];
    float s = 1.0f / sqrtf(ss * inv_c + eps);
    if (rstd_out) rstd_out[r] = s;
    for (int c = 0; c < C; c++) o[c] = x[c] * s * weight[c];
  });
}

static void rmsnorm_backward(
  float *dinp,
  float *dweight,
  const float *dout,
  const float *inp,
  const float *weight,
  const float *rstd,
  int rows,
  int C
) {
  const float inv_c = 1.0f / (float)C;
  PARALLEL_FOR(rows, r, {
    const float *x = inp + r * (size_t)C;
    const float *dy = dout + r * (size_t)C;
    float *dx = dinp + r * (size_t)C;
    float s = rstd[r];
    float dot = 0.0f;
    for (int c = 0; c < C; c++) dot += dy[c] * weight[c] * (x[c] * s);
    dot *= inv_c;
    for (int c = 0; c < C; c++) {
      float n = x[c] * s;
      dx[c] += (dy[c] * weight[c] - n * dot) * s;
    }
  });
  for (int r = 0; r < rows; r++) {
    const float *x = inp + (size_t)r * C;
    const float *dy = dout + (size_t)r * C;
    float s = rstd[r];
    for (int c = 0; c < C; c++) dweight[c] += dy[c] * (x[c] * s);
  }
}

// In-place Rotary Position Embeddings on Q & K slices of qkv [B, T, 3*C]
static void rope_apply(float *qkv, int B, int T, int C, int NH, int pos_offset, int inv) {
  int hs = C / NH;
  int half = hs / 2;
  PARALLEL_FOR(B * T, bt, {
    int t = (int)(bt % (size_t)T) + pos_offset;
    float *row = qkv + bt * (size_t)(3 * C);
    for (int h = 0; h < NH; h++) {
      float *q = row + h * hs;
      float *k = row + C + h * hs;
      for (int p = 0; p < half; p++) {
        float freq = 1.0f / powf(10000.0f, (float)(2 * p) / (float)hs);
        float ang = (float)t * freq;
        float cs = cosf(ang);
        float sn = inv ? -sinf(ang) : sinf(ang);
        float q0 = q[2 * p];
        float q1 = q[2 * p + 1];
        q[2 * p]     = q0 * cs - q1 * sn;
        q[2 * p + 1] = q0 * sn + q1 * cs;
        float k0 = k[2 * p];
        float k1 = k[2 * p + 1];
        k[2 * p]     = k0 * cs - k1 * sn;
        k[2 * p + 1] = k0 * sn + k1 * cs;
      }
    }
  });
}

// Parameter-free per-head QK-Norm (RMSNorm on Q & K right before RoPE, arch == 2)
static void qknorm_forward(float *qkv, float *qk_rstd, int B, int T, int C, int NH) {
  int hs = C / NH;
  float inv_hs = 1.0f / (float)hs;
  PARALLEL_FOR(B * T, bt, {
    float *row = qkv + bt * (size_t)(3 * C);
    for (int h = 0; h < NH; h++) {
      for (int is_k = 0; is_k < 2; is_k++) {
        float *v = row + (size_t)(is_k * C + h * hs);
        float ss = 0.0f;
        for (int d = 0; d < hs; d++) ss += v[d] * v[d];
        float r = 1.0f / sqrtf(ss * inv_hs + 1e-5f);
        if (qk_rstd) qk_rstd[(bt * (size_t)NH + (size_t)h) * 2 + (size_t)is_k] = r;
        for (int d = 0; d < hs; d++) v[d] *= r;
      }
    }
  });
}

static void qknorm_backward(
  float *dqkv,
  const float *qkv_rot,
  const float *qk_rstd,
  int B,
  int T,
  int C,
  int NH
) {
  int hs = C / NH;
  int half = hs / 2;
  float inv_hs = 1.0f / (float)hs;
  PARALLEL_FOR(B * T, bt, {
    int t = (int)(bt % (size_t)T);
    float *drow = dqkv + bt * (size_t)(3 * C);
    const float *rrow = qkv_rot + bt * (size_t)(3 * C);
    for (int h = 0; h < NH; h++) {
      for (int is_k = 0; is_k < 2; is_k++) {
        float *dy = drow + (size_t)(is_k * C + h * hs);
        const float *rot = rrow + (size_t)(is_k * C + h * hs);
        float r = qk_rstd[(bt * (size_t)NH + (size_t)h) * 2 + (size_t)is_k];
        float dot = 0.0f;
        for (int p = 0; p < half; p++) {
          float freq = 1.0f / powf(10000.0f, (float)(2 * p) / (float)hs);
          float ang = (float)t * freq;
          float cs = cosf(ang);
          float sn = sinf(ang);
          float r0 = rot[2 * p];
          float r1 = rot[2 * p + 1];
          float y0 =  r0 * cs + r1 * sn;
          float y1 = -r0 * sn + r1 * cs;
          dot += dy[2 * p] * y0 + dy[2 * p + 1] * y1;
        }
        dot *= inv_hs;
        for (int p = 0; p < half; p++) {
          float freq = 1.0f / powf(10000.0f, (float)(2 * p) / (float)hs);
          float ang = (float)t * freq;
          float cs = cosf(ang);
          float sn = sinf(ang);
          float r0 = rot[2 * p];
          float r1 = rot[2 * p + 1];
          float y0 =  r0 * cs + r1 * sn;
          float y1 = -r0 * sn + r1 * cs;
          dy[2 * p]     = (dy[2 * p]     - y0 * dot) * r;
          dy[2 * p + 1] = (dy[2 * p + 1] - y1 * dot) * r;
        }
      }
    }
  });
}

static void swiglu_dropout_forward(
  float *act,
  const float *pre,
  int BT,
  int ff,
  uint32_t drop_seed,
  float drop_p
) {
  int use_drop = drop_p > 0.0f;
  float keep = 1.0f - drop_p;
  float scale = use_drop ? (1.0f / keep) : 1.0f;
  uint32_t thresh = use_drop ? (uint32_t)((double)keep * 4294967296.0) : 0u;
  PARALLEL_FOR(BT, bt, {
    const float *g = pre + bt * (size_t)(2 * ff);
    const float *u = g + ff;
    float *y = act + bt * (size_t)ff;
    uint32_t base = (uint32_t)(bt * (size_t)ff);
    for (int j = 0; j < ff; j++) {
      float gv = g[j];
      float sig = 1.0f / (1.0f + expf(-gv));
      float val = (gv * sig) * u[j];
      if (use_drop) val *= dropout_mask_val(drop_seed, base + (uint32_t)j, thresh, scale);
      y[j] = val;
    }
  });
}

static void swiglu_dropout_backward(
  float *d_pre,
  const float *pre,
  const float *d_act,
  int BT,
  int ff,
  uint32_t drop_seed,
  float drop_p
) {
  int use_drop = drop_p > 0.0f;
  float keep = 1.0f - drop_p;
  float scale = use_drop ? (1.0f / keep) : 1.0f;
  uint32_t thresh = use_drop ? (uint32_t)((double)keep * 4294967296.0) : 0u;
  PARALLEL_FOR(BT, bt, {
    const float *g = pre + bt * (size_t)(2 * ff);
    const float *u = g + ff;
    const float *da = d_act + bt * (size_t)ff;
    float *dg = d_pre + bt * (size_t)(2 * ff);
    float *du = dg + ff;
    uint32_t base = (uint32_t)(bt * (size_t)ff);
    for (int j = 0; j < ff; j++) {
      float dy = da[j];
      if (use_drop) dy *= dropout_mask_val(drop_seed, base + (uint32_t)j, thresh, scale);
      float gv = g[j];
      float sig = 1.0f / (1.0f + expf(-gv));
      float silu = gv * sig;
      float dsilu = sig * (1.0f + gv * (1.0f - sig));
      dg[j] = dy * u[j] * dsilu;
      du[j] = dy * silu;
    }
  });
}

static void layernorm_forward(
  float *out,
  float *mean_out,
  float *rstd_out,
  const float *inp,
  const float *weight,
  const float *bias,
  int rows,
  int C
) {
  const float eps = 1e-5f;
  const float inv_c = 1.0f / (float)C;
  PARALLEL_FOR(rows, r, {
    const float *x = inp + r * (size_t)C;
    float *o = out + r * (size_t)C;
    float m = 0.0f;
    for (int c = 0; c < C; c++) m += x[c];
    m *= inv_c;
    float v = 0.0f;
    for (int c = 0; c < C; c++) {
      float diff = x[c] - m;
      v += diff * diff;
    }
    float s = 1.0f / sqrtf(v * inv_c + eps);
    if (mean_out) mean_out[r] = m;
    if (rstd_out) rstd_out[r] = s;
    for (int c = 0; c < C; c++) {
      o[c] = (x[c] - m) * s * weight[c] + bias[c];
    }
  });
}

static void layernorm_backward(
  float *dinp,
  float *dweight,
  float *dbias,
  const float *dout,
  const float *inp,
  const float *weight,
  const float *mean,
  const float *rstd,
  int rows,
  int C
) {
  const float inv_c = 1.0f / (float)C;
  // Parallel input gradients (completely independent across rows)
  PARALLEL_FOR(rows, r, {
    const float *x = inp + r * (size_t)C;
    const float *dy = dout + r * (size_t)C;
    float *dx = dinp + r * (size_t)C;
    float m = mean[r];
    float s = rstd[r];

    float sum_dy = 0.0f;
    float sum_dy_y = 0.0f;
    for (int c = 0; c < C; c++) {
      float y = (x[c] - m) * s;
      float dyg = dy[c] * weight[c];
      sum_dy += dyg;
      sum_dy_y += dyg * y;
    }
    sum_dy *= inv_c;
    sum_dy_y *= inv_c;

    for (int c = 0; c < C; c++) {
      float y = (x[c] - m) * s;
      float dyg = dy[c] * weight[c];
      dx[c] += (dyg - sum_dy - y * sum_dy_y) * s;
    }
  });

  // Weight & bias gradients (reduction over rows)
  for (int r = 0; r < rows; r++) {
    const float *x = inp + (size_t)r * C;
    const float *dy = dout + (size_t)r * C;
    float m = mean[r];
    float s = rstd[r];
    for (int c = 0; c < C; c++) {
      float y = (x[c] - m) * s;
      dweight[c] += dy[c] * y;
      dbias[c] += dy[c];
    }
  }
}

// Y[M, N] = X[M, K] @ W[K, N] + b[N] (b optional)
static void linear_forward(
  float *out,
  const float *inp,
  const float *weight,
  const float *bias,
  int M,
  int K,
  int N
) {
  sgemm_rm(0, 0, M, N, K, 1.0f, inp, K, weight, N, 0.0f, out, N);
  if (bias) {
    PARALLEL_FOR(M, i, {
      float *o = out + i * (size_t)N;
      for (int j = 0; j < N; j++) o[j] += bias[j];
    });
  }
}

// Accumulates into dinp (if beta_x=1, else overwrites), dweight (+=), dbias (+=)
static void linear_backward(
  float *dinp,
  float *dweight,
  float *dbias,
  const float *dout,
  const float *inp,
  const float *weight,
  int M,
  int K,
  int N,
  float beta_x
) {
  if (dinp) {
    // dinp[M, K] = beta_x * dinp + dout[M, N] @ weight[K, N]^T
    sgemm_rm(0, 1, M, K, N, 1.0f, dout, N, weight, N, beta_x, dinp, K);
  }
  if (dweight) {
    // dweight[K, N] += inp[M, K]^T @ dout[M, N]
    sgemm_rm(1, 0, K, N, M, 1.0f, inp, K, dout, N, 1.0f, dweight, N);
  }
  if (dbias) {
    for (int i = 0; i < M; i++) {
      const float *d = dout + (size_t)i * N;
      for (int j = 0; j < N; j++) dbias[j] += d[j];
    }
  }
}

static void gelu_dropout_forward(
  float *out,
  const float *inp,
  int N,
  uint32_t drop_seed,
  float drop_p
) {
  int use_drop = drop_p > 0.0f;
  float keep = 1.0f - drop_p;
  float scale = use_drop ? (1.0f / keep) : 1.0f;
  uint32_t thresh = use_drop ? (uint32_t)((double)keep * 4294967296.0) : 0u;

  int chunks = 8;
  int chunk_sz = (N + chunks - 1) / chunks;
  PARALLEL_FOR(chunks, ch, {
    int start = (int)ch * chunk_sz;
    int end = start + chunk_sz;
    if (end > N) end = N;
    for (int i = start; i < end; i++) {
      float x = inp[i];
      float cube = 0.044715f * x * x * x;
      float val = 0.5f * x * (1.0f + tanhf(GELU_SCALING * (x + cube)));
      if (use_drop) {
        val *= dropout_mask_val(drop_seed, (uint32_t)i, thresh, scale);
      }
      out[i] = val;
    }
  });
}

static void gelu_dropout_backward(
  float *dinp,
  const float *inp,
  const float *dout,
  int N,
  uint32_t drop_seed,
  float drop_p
) {
  int use_drop = drop_p > 0.0f;
  float keep = 1.0f - drop_p;
  float scale = use_drop ? (1.0f / keep) : 1.0f;
  uint32_t thresh = use_drop ? (uint32_t)((double)keep * 4294967296.0) : 0u;

  int chunks = 8;
  int chunk_sz = (N + chunks - 1) / chunks;
  PARALLEL_FOR(chunks, ch, {
    int start = (int)ch * chunk_sz;
    int end = start + chunk_sz;
    if (end > N) end = N;
    for (int i = start; i < end; i++) {
      float g = dout[i];
      if (use_drop) {
        g *= dropout_mask_val(drop_seed, (uint32_t)i, thresh, scale);
        if (g == 0.0f) {
          dinp[i] = 0.0f;
          continue;
        }
      }
      float x = inp[i];
      float x2 = x * x;
      float inner = GELU_SCALING * (x + 0.044715f * x2 * x);
      float t = tanhf(inner);
      float sech2 = 1.0f - t * t;
      float d_inner = GELU_SCALING * (1.0f + 3.0f * 0.044715f * x2);
      dinp[i] = g * (0.5f * (1.0f + t) + 0.5f * x * sech2 * d_inner);
    }
  });
}

// Causal Multi-Head Attention Forward
// qkv: [B, T, 3*C] where Q=[0..C), K=[C..2C), V=[2C..3C)
// probs: [B, NH, T, T] (stores unmasked softmax probs for backward)
// out: [B, T, C]
static void attention_forward(
  float *out,
  float *probs,
  const float *qkv,
  int B,
  int T,
  int C,
  int NH,
  uint32_t drop_seed,
  float drop_p
) {
  int hs = C / NH;
  float scale = 1.0f / sqrtf((float)hs);
  int use_drop = drop_p > 0.0f;
  float keep = 1.0f - drop_p;
  float drop_scale = use_drop ? (1.0f / keep) : 1.0f;
  uint32_t drop_thresh = use_drop ? (uint32_t)((double)keep * 4294967296.0) : 0u;
  int C3 = 3 * C;

  PARALLEL_FOR(B * NH, bh, {
    int b = (int)(bh / (size_t)NH);
    int h = (int)(bh % (size_t)NH);
    const float *qkv_b = qkv + (size_t)b * T * C3;
    float *out_b = out + (size_t)b * T * C;
    float *p_bh = probs + bh * (size_t)T * T;

    // Pack Q, K, V for this head into contiguous L1-resident arrays
    float *qh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *kh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *vh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *oh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *p_drop = use_drop ? (float *)malloc((size_t)T * T * sizeof(float)) : NULL;

    for (int t = 0; t < T; t++) {
      const float *row = qkv_b + (size_t)t * C3;
      memcpy(qh + (size_t)t * hs, row + h * hs, (size_t)hs * sizeof(float));
      memcpy(kh + (size_t)t * hs, row + C + h * hs, (size_t)hs * sizeof(float));
      memcpy(vh + (size_t)t * hs, row + 2 * C + h * hs, (size_t)hs * sizeof(float));
    }

    // S = Q @ K^T * scale
    sgemm_rm(0, 1, T, T, hs, scale, qh, hs, kh, hs, 0.0f, p_bh, T);

    // Causal masked softmax
    for (int i = 0; i < T; i++) {
      float *prow = p_bh + (size_t)i * T;
      float max_v = -INFINITY;
      for (int j = 0; j <= i; j++) {
        if (prow[j] > max_v) max_v = prow[j];
      }
      float sum = 0.0f;
      for (int j = 0; j <= i; j++) {
        float e = expf(prow[j] - max_v);
        prow[j] = e;
        sum += e;
      }
      float inv_s = 1.0f / sum;
      for (int j = 0; j <= i; j++) prow[j] *= inv_s;
      if (i + 1 < T) memset(prow + i + 1, 0, (size_t)(T - i - 1) * sizeof(float));

      if (use_drop) {
        float *pdrow = p_drop + (size_t)i * T;
        uint32_t mask_base = (uint32_t)(bh * (size_t)T * T + (size_t)i * T);
        for (int j = 0; j <= i; j++) {
          pdrow[j] = prow[j] * dropout_mask_val(drop_seed, mask_base + (uint32_t)j, drop_thresh, drop_scale);
        }
        if (i + 1 < T) memset(pdrow + i + 1, 0, (size_t)(T - i - 1) * sizeof(float));
      }
    }

    // O = P_drop @ V
    const float *P_eff = use_drop ? p_drop : p_bh;
    sgemm_rm(0, 0, T, hs, T, 1.0f, P_eff, T, vh, hs, 0.0f, oh, hs);

    // Unpack O back to [B, T, C]
    for (int t = 0; t < T; t++) {
      memcpy(out_b + (size_t)t * C + h * hs, oh + (size_t)t * hs, (size_t)hs * sizeof(float));
    }

    free(qh);
    free(kh);
    free(vh);
    free(oh);
    if (p_drop) free(p_drop);
  });
}

// Causal Multi-Head Attention Backward (reuses saved softmax probs -> no QK^T recompute!)
static void attention_backward(
  float *dqkv,
  const float *dout,
  const float *qkv,
  const float *probs,
  int B,
  int T,
  int C,
  int NH,
  uint32_t drop_seed,
  float drop_p
) {
  int hs = C / NH;
  float scale = 1.0f / sqrtf((float)hs);
  int use_drop = drop_p > 0.0f;
  float keep = 1.0f - drop_p;
  float drop_scale = use_drop ? (1.0f / keep) : 1.0f;
  uint32_t drop_thresh = use_drop ? (uint32_t)((double)keep * 4294967296.0) : 0u;
  int C3 = 3 * C;

  PARALLEL_FOR(B * NH, bh, {
    int b = (int)(bh / (size_t)NH);
    int h = (int)(bh % (size_t)NH);
    const float *qkv_b = qkv + (size_t)b * T * C3;
    float *dqkv_b = dqkv + (size_t)b * T * C3;
    const float *dout_b = dout + (size_t)b * T * C;
    const float *p_bh = probs + bh * (size_t)T * T;

    float *qh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *kh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *vh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *dog = (float *)malloc((size_t)T * hs * sizeof(float));
    float *dqh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *dkh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *dvh = (float *)malloc((size_t)T * hs * sizeof(float));
    float *dS = (float *)malloc((size_t)T * T * sizeof(float));
    float *p_drop = use_drop ? (float *)malloc((size_t)T * T * sizeof(float)) : NULL;

    for (int t = 0; t < T; t++) {
      const float *row = qkv_b + (size_t)t * C3;
      memcpy(qh + (size_t)t * hs, row + h * hs, (size_t)hs * sizeof(float));
      memcpy(kh + (size_t)t * hs, row + C + h * hs, (size_t)hs * sizeof(float));
      memcpy(vh + (size_t)t * hs, row + 2 * C + h * hs, (size_t)hs * sizeof(float));
      memcpy(dog + (size_t)t * hs, dout_b + (size_t)t * C + h * hs, (size_t)hs * sizeof(float));
    }

    // 1. dP_raw = dO @ V^T
    sgemm_rm(0, 1, T, T, hs, 1.0f, dog, hs, vh, hs, 0.0f, dS, T);

    // 2. Softmax backward + dropout mask
    for (int i = 0; i < T; i++) {
      const float *prow = p_bh + (size_t)i * T;
      float *dsrow = dS + (size_t)i * T;
      float sum_p_dp = 0.0f;
      if (use_drop) {
        float *pdrow = p_drop + (size_t)i * T;
        uint32_t mask_base = (uint32_t)(bh * (size_t)T * T + (size_t)i * T);
        for (int j = 0; j <= i; j++) {
          float mv = dropout_mask_val(drop_seed, mask_base + (uint32_t)j, drop_thresh, drop_scale);
          pdrow[j] = prow[j] * mv;
          float dp = dsrow[j] * mv;
          dsrow[j] = dp;
          sum_p_dp += prow[j] * dp;
        }
        if (i + 1 < T) memset(pdrow + i + 1, 0, (size_t)(T - i - 1) * sizeof(float));
      } else {
        for (int j = 0; j <= i; j++) {
          sum_p_dp += prow[j] * dsrow[j];
        }
      }
      for (int j = 0; j <= i; j++) {
        dsrow[j] = prow[j] * (dsrow[j] - sum_p_dp) * scale;
      }
      if (i + 1 < T) memset(dsrow + i + 1, 0, (size_t)(T - i - 1) * sizeof(float));
    }

    // 3. dV = P_drop^T @ dO, dQ = dS @ K, dK = dS^T @ Q
    const float *P_eff = use_drop ? p_drop : p_bh;
    sgemm_rm(1, 0, T, hs, T, 1.0f, P_eff, T, dog, hs, 0.0f, dvh, hs);
    sgemm_rm(0, 0, T, hs, T, 1.0f, dS, T, kh, hs, 0.0f, dqh, hs);
    sgemm_rm(1, 0, T, hs, T, 1.0f, dS, T, qh, hs, 0.0f, dkh, hs);

    // Unpack gradients into dqkv [B, T, 3*C]
    for (int t = 0; t < T; t++) {
      float *drow = dqkv_b + (size_t)t * C3;
      memcpy(drow + h * hs, dqh + (size_t)t * hs, (size_t)hs * sizeof(float));
      memcpy(drow + C + h * hs, dkh + (size_t)t * hs, (size_t)hs * sizeof(float));
      memcpy(drow + 2 * C + h * hs, dvh + (size_t)t * hs, (size_t)hs * sizeof(float));
    }

    free(qh); free(kh); free(vh); free(dog);
    free(dqh); free(dkh); free(dvh); free(dS);
    if (p_drop) free(p_drop);
  });
}

#define SFT_IGNORE_INDEX 0xFFFFFFFFu

static float cross_entropy_forward_backward(
  float *dlogits, // NULL if eval only
  const float *logits,
  const uint32_t *targets,
  int N,
  int V,
  float loss_grad_scale // total scale before dividing by valid target count
) {
  int valid = 0;
  for (int i = 0; i < N; i++) {
    if (targets[i] != SFT_IGNORE_INDEX) valid++;
  }
  if (valid == 0) {
    if (dlogits) memset(dlogits, 0, (size_t)N * (size_t)V * sizeof(float));
    return 0.0f;
  }
  float grad_scale = loss_grad_scale / (float)valid;
  float *row_losses = (float *)malloc((size_t)N * sizeof(float));
  PARALLEL_FOR(N, i, {
    uint32_t tgt = targets[i];
    if (tgt == SFT_IGNORE_INDEX) {
      row_losses[i] = 0.0f;
      if (dlogits) memset(dlogits + i * (size_t)V, 0, (size_t)V * sizeof(float));
    } else {
      const float *l = logits + i * (size_t)V;
      float max_v = -INFINITY;
      for (int v = 0; v < V; v++) {
        if (l[v] > max_v) max_v = l[v];
      }
      float sum = 0.0f;
      if (dlogits) {
        float *dl = dlogits + i * (size_t)V;
        for (int v = 0; v < V; v++) {
          float e = expf(l[v] - max_v);
          dl[v] = e;
          sum += e;
        }
        float factor = grad_scale / sum;
        for (int v = 0; v < V; v++) dl[v] *= factor;
        dl[tgt] -= grad_scale;
        row_losses[i] = logf(sum) + max_v - l[tgt];
      } else {
        for (int v = 0; v < V; v++) sum += expf(l[v] - max_v);
        row_losses[i] = logf(sum) + max_v - l[tgt];
      }
    }
  });

  double total = 0.0;
  for (int i = 0; i < N; i++) total += row_losses[i];
  free(row_losses);
  return (float)(total / (double)valid);
}

// ----------------------------------------------------------------------------
// Model Struct & Flat Memory Arenas
// ----------------------------------------------------------------------------

typedef struct {
  int vocab_size;
  int context_length;
  int embed_dim;
  int num_heads;
  int num_layers;
  float dropout;
  int tie_weights;
  int arch; // 0 = GPT-2 (LN + WPE + GELU + biases), 1 = Llama (RMSNorm + RoPE + SwiGLU, bias-free)
} GPTConfig;

static inline int gpt_ff_dim(const GPTConfig *cfg) {
  if (cfg->arch == 0) return 4 * cfg->embed_dim;
  int raw = (8 * cfg->embed_dim) / 3;
  if (cfg->embed_dim >= 64) {
    int mult = 64;
    return ((raw + mult / 2) / mult) * mult;
  }
  return raw > 0 ? raw : 4;
}

typedef struct {
  float *wte;       // [V, C]
  float *wpe;       // [T, C]
  float *ln1_w;     // [L, C]
  float *ln1_b;     // [L, C]
  float *qkvw;      // [L, C, 3*C]
  float *qkvb;      // [L, 3*C]
  float *attproj_w; // [L, C, C]
  float *attproj_b; // [L, C]
  float *ln2_w;     // [L, C]
  float *ln2_b;     // [L, C]
  float *fc1_w;     // [L, C, 4*C]
  float *fc1_b;     // [L, 4*C]
  float *fc2_w;     // [L, 4*C, C]
  float *fc2_b;     // [L, C]
  float *lnf_w;     // [C]
  float *lnf_b;     // [C]
  float *lm_head;   // [C, V] (NULL if tie_weights == 1)
} ParameterTensors;

typedef struct {
  float *encoded;   // [B, T, C]
  float *ln1;       // [L, B, T, C]
  float *ln1_mean;  // [L, B, T]
  float *ln1_rstd;  // [L, B, T]
  float *qkv;       // [L, B, T, 3*C]
  float *qk_rstd;   // [L, B, T, 2*NH] (for arch==2 QK-Norm)
  float *att_probs; // [L, B, NH, T, T]
  float *att_out;   // [L, B, T, C]
  float *resid1;    // [L, B, T, C]
  float *ln2;       // [L, B, T, C]
  float *ln2_mean;  // [L, B, T]
  float *ln2_rstd;  // [L, B, T]
  float *fc1_pre;   // [L, B, T, 4*C]
  float *fc1_act;   // [L, B, T, 4*C]
  float *resid2;    // [L, B, T, C]
  float *lnf;       // [B, T, C]
  float *lnf_mean;  // [B, T]
  float *lnf_rstd;  // [B, T]
  float *logits;    // [B, T, V]
  // Backward scratch buffers (reused across layers)
  float *d_logits;  // [B, T, V]
  float *d_resid;   // [B, T, C]
  float *d_tmp;     // [B, T, C]
  float *d_qkv;     // [B, T, 3*C]
  float *d_fc1;     // [B, T, ff_pre]
  float *d_fc1_act; // [B, T, ff]
} ActivationTensors;

#define NUM_PARAM_GROUPS 17

typedef struct {
  GPTConfig config;
  size_t param_sizes[NUM_PARAM_GROUPS];
  int param_decay[NUM_PARAM_GROUPS]; // 1 for 2D+ matrices, 0 for 1D biases/LN
  size_t num_params;

  float *params_memory;
  ParameterTensors params;

  float *grads_memory;
  ParameterTensors grads;

  float *m_memory;
  float *v_memory;
  int opt_step;

  int acts_B;
  int acts_T;
  float *acts_memory;
  ActivationTensors acts;

  // Per-layer dropout seeds saved during forward for exact backward replay
  uint32_t *attn_drop_seeds;
  uint32_t *mlp_drop_seeds;
  Rng rng;

#ifdef USE_METAL
  MetalState *metal;
#endif
} MattGPT;

static void bind_param_tensors(
  ParameterTensors *pt,
  float *mem,
  const size_t sizes[NUM_PARAM_GROUPS],
  int tie_weights
) {
  (void)tie_weights;
  float **ptrs[NUM_PARAM_GROUPS] = {
    &pt->wte, &pt->wpe,
    &pt->ln1_w, &pt->ln1_b,
    &pt->qkvw, &pt->qkvb,
    &pt->attproj_w, &pt->attproj_b,
    &pt->ln2_w, &pt->ln2_b,
    &pt->fc1_w, &pt->fc1_b,
    &pt->fc2_w, &pt->fc2_b,
    &pt->lnf_w, &pt->lnf_b,
    &pt->lm_head
  };
  size_t off = 0;
  for (int i = 0; i < NUM_PARAM_GROUPS; i++) {
    if (sizes[i] == 0) {
      *ptrs[i] = NULL;
    } else {
      *ptrs[i] = mem + off;
      off += sizes[i];
    }
  }
}

static void gpt_init(MattGPT *m, GPTConfig cfg, uint64_t seed) {
  memset(m, 0, sizeof(*m));
  m->config = cfg;
  m->rng.state = seed ? seed : 42ULL;

  size_t V = (size_t)cfg.vocab_size;
  size_t T = (size_t)cfg.context_length;
  size_t C = (size_t)cfg.embed_dim;
  size_t L = (size_t)cfg.num_layers;
  int is_llama = (cfg.arch >= 1);
  size_t ff = (size_t)gpt_ff_dim(&cfg);
  size_t ff_pre = is_llama ? (2 * ff) : ff;

  size_t sizes[NUM_PARAM_GROUPS] = {
    V * C,                          // wte
    is_llama ? 0 : (T * C),         // wpe (RoPE replaces wpe in Llama)
    L * C,                          // ln1_w
    is_llama ? 0 : (L * C),         // ln1_b
    L * C * (3 * C),                // qkvw
    is_llama ? 0 : (L * (3 * C)),   // qkvb
    L * C * C,                      // attproj_w
    is_llama ? 0 : (L * C),         // attproj_b
    L * C,                          // ln2_w
    is_llama ? 0 : (L * C),         // ln2_b
    L * C * ff_pre,                 // fc1_w (fused gate+up for SwiGLU in Llama)
    is_llama ? 0 : (L * ff_pre),    // fc1_b
    L * ff * C,                     // fc2_w
    is_llama ? 0 : (L * C),         // fc2_b
    C,                              // lnf_w
    is_llama ? 0 : C,               // lnf_b
    cfg.tie_weights ? 0 : (C * V)   // lm_head
  };
  int decay[NUM_PARAM_GROUPS] = {
    1, 1, // wte, wpe
    0, 0, // ln1
    1, 0, // qkv
    1, 0, // attproj
    0, 0, // ln2
    1, 0, // fc1
    1, 0, // fc2
    0, 0, // lnf
    1     // lm_head
  };

  size_t total = 0;
  for (int i = 0; i < NUM_PARAM_GROUPS; i++) {
    m->param_sizes[i] = sizes[i];
    m->param_decay[i] = decay[i];
    total += sizes[i];
  }
  m->num_params = total;

  m->params_memory = (float *)calloc(total, sizeof(float));
  m->grads_memory = (float *)calloc(total, sizeof(float));
  m->m_memory = (float *)calloc(total, sizeof(float));
  m->v_memory = (float *)calloc(total, sizeof(float));
  bind_param_tensors(&m->params, m->params_memory, m->param_sizes, cfg.tie_weights);
  bind_param_tensors(&m->grads, m->grads_memory, m->param_sizes, cfg.tie_weights);

  m->attn_drop_seeds = (uint32_t *)calloc(L, sizeof(uint32_t));
  m->mlp_drop_seeds = (uint32_t *)calloc(L, sizeof(uint32_t));

  // GPT-2 / Llama Initialization: N(0, 0.02), zero biases, 0.02/sqrt(2*L) residual scaling
  float base_std = 0.02f;
  float resid_std = 0.02f / sqrtf(2.0f * (float)L);

  for (size_t i = 0; i < V * C; i++) m->params.wte[i] = rng_normal(&m->rng) * base_std;
  if (m->params.wpe) {
    for (size_t i = 0; i < T * C; i++) m->params.wpe[i] = rng_normal(&m->rng) * base_std;
  }
  for (size_t i = 0; i < L * C; i++) m->params.ln1_w[i] = 1.0f;
  for (size_t i = 0; i < L * C; i++) m->params.ln2_w[i] = 1.0f;
  for (size_t i = 0; i < C; i++) m->params.lnf_w[i] = 1.0f;
  for (size_t i = 0; i < L * C * 3 * C; i++) m->params.qkvw[i] = rng_normal(&m->rng) * base_std;
  for (size_t i = 0; i < L * C * C; i++) m->params.attproj_w[i] = rng_normal(&m->rng) * resid_std;
  for (size_t i = 0; i < L * C * ff_pre; i++) m->params.fc1_w[i] = rng_normal(&m->rng) * base_std;
  for (size_t i = 0; i < L * ff * C; i++) m->params.fc2_w[i] = rng_normal(&m->rng) * resid_std;
  if (!cfg.tie_weights) {
    for (size_t i = 0; i < C * V; i++) m->params.lm_head[i] = rng_normal(&m->rng) * base_std;
  }
}

static void gpt_ensure_activations(MattGPT *m, int B, int T) {
  if (m->acts_memory && m->acts_B == B && m->acts_T == T) return;
  free(m->acts_memory);

  size_t b = (size_t)B;
  size_t t = (size_t)T;
  size_t C = (size_t)m->config.embed_dim;
  size_t L = (size_t)m->config.num_layers;
  size_t NH = (size_t)m->config.num_heads;
  size_t V = (size_t)m->config.vocab_size;
  size_t ff = (size_t)gpt_ff_dim(&m->config);
  size_t ff_pre = (m->config.arch >= 1) ? (2 * ff) : ff;

  size_t sizes[25] = {
    b * t * C,             // encoded
    L * b * t * C,         // ln1
    L * b * t,             // ln1_mean
    L * b * t,             // ln1_rstd
    L * b * t * 3 * C,     // qkv
    L * b * t * 2 * NH,    // qk_rstd
    L * b * NH * t * t,    // att_probs
    L * b * t * C,         // att_out
    L * b * t * C,         // resid1
    L * b * t * C,         // ln2
    L * b * t,             // ln2_mean
    L * b * t,             // ln2_rstd
    L * b * t * ff_pre,    // fc1_pre
    L * b * t * ff,        // fc1_act
    L * b * t * C,         // resid2
    b * t * C,             // lnf
    b * t,                 // lnf_mean
    b * t,                 // lnf_rstd
    b * t * V,             // logits
    b * t * V,             // d_logits
    b * t * C,             // d_resid
    b * t * C,             // d_tmp
    b * t * 3 * C,         // d_qkv
    b * t * ff_pre,        // d_fc1
    b * t * ff             // d_fc1_act
  };
  size_t total = 0;
  for (int i = 0; i < 25; i++) total += sizes[i];
  m->acts_memory = (float *)calloc(total, sizeof(float));
  m->acts_B = B;
  m->acts_T = T;

  float **ptrs[25] = {
    &m->acts.encoded,
    &m->acts.ln1, &m->acts.ln1_mean, &m->acts.ln1_rstd,
    &m->acts.qkv, &m->acts.qk_rstd, &m->acts.att_probs, &m->acts.att_out, &m->acts.resid1,
    &m->acts.ln2, &m->acts.ln2_mean, &m->acts.ln2_rstd,
    &m->acts.fc1_pre, &m->acts.fc1_act, &m->acts.resid2,
    &m->acts.lnf, &m->acts.lnf_mean, &m->acts.lnf_rstd,
    &m->acts.logits,
    &m->acts.d_logits, &m->acts.d_resid, &m->acts.d_tmp,
    &m->acts.d_qkv, &m->acts.d_fc1, &m->acts.d_fc1_act
  };
  size_t off = 0;
  for (int i = 0; i < 25; i++) {
    *ptrs[i] = m->acts_memory + off;
    off += sizes[i];
  }
}

static void gpt_free(MattGPT *m) {
#ifdef USE_METAL
  if (m->metal) {
    metal_destroy(m->metal);
    m->metal = NULL;
    m->params_memory = NULL;
    m->grads_memory = NULL;
    m->m_memory = NULL;
    m->v_memory = NULL;
  }
#endif
  free(m->params_memory);
  free(m->grads_memory);
  free(m->m_memory);
  free(m->v_memory);
  free(m->acts_memory);
  free(m->attn_drop_seeds);
  free(m->mlp_drop_seeds);
}

#ifdef USE_METAL
static int gpt_attach_metal(MattGPT *m) {
  if (m->metal) return 0;
  MetalModelDesc desc;
  memset(&desc, 0, sizeof(desc));
  desc.vocab_size = m->config.vocab_size;
  desc.context_length = m->config.context_length;
  desc.embed_dim = m->config.embed_dim;
  desc.num_heads = m->config.num_heads;
  desc.num_layers = m->config.num_layers;
  desc.dropout = m->config.dropout;
  desc.tie_weights = m->config.tie_weights;
  desc.arch = m->config.arch;
  desc.ff_dim = gpt_ff_dim(&m->config);
  desc.num_params = m->num_params;

  size_t off = 0;
  for (int i = 0; i < NUM_PARAM_GROUPS; i++) {
    desc.param_offsets[i] = off;
    desc.param_sizes[i] = m->param_sizes[i];
    desc.param_decay[i] = m->param_decay[i];
    off += m->param_sizes[i];
  }

  float *mp = NULL, *mg = NULL, *mm = NULL, *mv = NULL;
  MetalState *ms = metal_create(&desc, m->params_memory, m->m_memory, m->v_memory, &mp, &mg, &mm, &mv);
  if (!ms) return -1;

  free(m->params_memory);
  free(m->grads_memory);
  free(m->m_memory);
  free(m->v_memory);
  m->params_memory = mp;
  m->grads_memory = mg;
  m->m_memory = mm;
  m->v_memory = mv;
  bind_param_tensors(&m->params, m->params_memory, m->param_sizes, m->config.tie_weights);
  bind_param_tensors(&m->grads, m->grads_memory, m->param_sizes, m->config.tie_weights);
  m->metal = ms;
  return 0;
}
#endif

static void gpt_zero_grad(MattGPT *m) {
  memset(m->grads_memory, 0, m->num_params * sizeof(float));
}

// Forward pass; if targets != NULL, returns mean cross-entropy loss
static float gpt_forward(
  MattGPT *m,
  const uint32_t *inputs,
  const uint32_t *targets,
  int B,
  int T,
  int training,
  float loss_grad_scale // if > 0 and targets != NULL, also populates acts.d_logits
) {
  gpt_ensure_activations(m, B, T);

  int C = m->config.embed_dim;
  int L = m->config.num_layers;
  int NH = m->config.num_heads;
  int V = m->config.vocab_size;
  int is_llama = (m->config.arch >= 1);
  int use_qk_norm = (m->config.arch == 2);
  int ff = gpt_ff_dim(&m->config);
  int ff_pre = is_llama ? (2 * ff) : ff;
  int BT = B * T;
  float drop_p = training ? m->config.dropout : 0.0f;

  ParameterTensors *p = &m->params;
  ActivationTensors *a = &m->acts;

  encoder_forward(a->encoded, inputs, p->wte, p->wpe, B, T, C, 0);

  for (int l = 0; l < L; l++) {
    const float *x = (l == 0) ? a->encoded : (a->resid2 + (size_t)(l - 1) * BT * C);
    float *ln1 = a->ln1 + (size_t)l * BT * C;
    float *ln1_m = a->ln1_mean + (size_t)l * BT;
    float *ln1_r = a->ln1_rstd + (size_t)l * BT;
    float *qkv = a->qkv + (size_t)l * BT * 3 * C;
    float *probs = a->att_probs + (size_t)l * B * NH * T * T;
    float *att_out = a->att_out + (size_t)l * BT * C;
    float *resid1 = a->resid1 + (size_t)l * BT * C;
    float *ln2 = a->ln2 + (size_t)l * BT * C;
    float *ln2_m = a->ln2_mean + (size_t)l * BT;
    float *ln2_r = a->ln2_rstd + (size_t)l * BT;
    float *fc1_pre = a->fc1_pre + (size_t)l * BT * (size_t)ff_pre;
    float *fc1_act = a->fc1_act + (size_t)l * BT * (size_t)ff;
    float *resid2 = a->resid2 + (size_t)l * BT * C;

    uint32_t attn_seed = drop_p > 0.0f ? ((uint32_t)rng_u64(&m->rng) | 1u) : 0u;
    uint32_t mlp_seed = drop_p > 0.0f ? ((uint32_t)rng_u64(&m->rng) | 1u) : 0u;
    m->attn_drop_seeds[l] = attn_seed;
    m->mlp_drop_seeds[l] = mlp_seed;

    // Pre-Norm Attention
    if (is_llama) {
      rmsnorm_forward(ln1, ln1_r, x, p->ln1_w + (size_t)l * C, BT, C);
      linear_forward(qkv, ln1, p->qkvw + (size_t)l * C * 3 * C, NULL, BT, C, 3 * C);
      if (use_qk_norm) {
        qknorm_forward(qkv, a->qk_rstd + (size_t)l * BT * 2 * NH, B, T, C, NH);
      }
      rope_apply(qkv, B, T, C, NH, 0, 0);
    } else {
      layernorm_forward(ln1, ln1_m, ln1_r, x, p->ln1_w + (size_t)l * C, p->ln1_b + (size_t)l * C, BT, C);
      linear_forward(qkv, ln1, p->qkvw + (size_t)l * C * 3 * C, p->qkvb + (size_t)l * 3 * C, BT, C, 3 * C);
    }
    attention_forward(att_out, probs, qkv, B, T, C, NH, attn_seed, drop_p);
    linear_forward(resid1, att_out, p->attproj_w + (size_t)l * C * C,
                   p->attproj_b ? (p->attproj_b + (size_t)l * C) : NULL, BT, C, C);
    for (int i = 0; i < BT * C; i++) resid1[i] += x[i];

    // Pre-Norm FeedForward
    if (is_llama) {
      rmsnorm_forward(ln2, ln2_r, resid1, p->ln2_w + (size_t)l * C, BT, C);
      linear_forward(fc1_pre, ln2, p->fc1_w + (size_t)l * C * (size_t)ff_pre, NULL, BT, C, ff_pre);
      swiglu_dropout_forward(fc1_act, fc1_pre, BT, ff, mlp_seed, drop_p);
      linear_forward(resid2, fc1_act, p->fc2_w + (size_t)l * (size_t)ff * C, NULL, BT, ff, C);
    } else {
      layernorm_forward(ln2, ln2_m, ln2_r, resid1, p->ln2_w + (size_t)l * C, p->ln2_b + (size_t)l * C, BT, C);
      linear_forward(fc1_pre, ln2, p->fc1_w + (size_t)l * C * (size_t)ff_pre, p->fc1_b + (size_t)l * (size_t)ff_pre, BT, C, ff_pre);
      gelu_dropout_forward(fc1_act, fc1_pre, BT * ff, mlp_seed, drop_p);
      linear_forward(resid2, fc1_act, p->fc2_w + (size_t)l * (size_t)ff * C, p->fc2_b + (size_t)l * C, BT, ff, C);
    }
    for (int i = 0; i < BT * C; i++) resid2[i] += resid1[i];
  }

  const float *last_x = a->resid2 + (size_t)(L - 1) * BT * C;
  if (is_llama) {
    rmsnorm_forward(a->lnf, a->lnf_rstd, last_x, p->lnf_w, BT, C);
  } else {
    layernorm_forward(a->lnf, a->lnf_mean, a->lnf_rstd, last_x, p->lnf_w, p->lnf_b, BT, C);
  }

  if (m->config.tie_weights) {
    sgemm_rm(0, 1, BT, V, C, 1.0f, a->lnf, C, p->wte, C, 0.0f, a->logits, V);
  } else {
    sgemm_rm(0, 0, BT, V, C, 1.0f, a->lnf, C, p->lm_head, V, 0.0f, a->logits, V);
  }

  if (targets) {
    float *dl = (loss_grad_scale > 0.0f) ? a->d_logits : NULL;
    return cross_entropy_forward_backward(dl, a->logits, targets, BT, V, loss_grad_scale);
  }
  return 0.0f;
}

static void gpt_backward(MattGPT *m, const uint32_t *inputs, int B, int T, int training) {
  int C = m->config.embed_dim;
  int L = m->config.num_layers;
  int NH = m->config.num_heads;
  int V = m->config.vocab_size;
  int is_llama = (m->config.arch >= 1);
  int use_qk_norm = (m->config.arch == 2);
  int ff = gpt_ff_dim(&m->config);
  int ff_pre = is_llama ? (2 * ff) : ff;
  int BT = B * T;
  float drop_p = training ? m->config.dropout : 0.0f;

  ParameterTensors *p = &m->params;
  ParameterTensors *g = &m->grads;
  ActivationTensors *a = &m->acts;

  // LM head backward -> d_tmp [BT, C]
  if (m->config.tie_weights) {
    sgemm_rm(0, 0, BT, C, V, 1.0f, a->d_logits, V, p->wte, C, 0.0f, a->d_tmp, C);
    sgemm_rm(1, 0, V, C, BT, 1.0f, a->d_logits, V, a->lnf, C, 1.0f, g->wte, C);
  } else {
    linear_backward(a->d_tmp, g->lm_head, NULL, a->d_logits, a->lnf, p->lm_head, BT, C, V, 0.0f);
  }

  // Final Norm backward -> d_resid [BT, C]
  memset(a->d_resid, 0, (size_t)BT * C * sizeof(float));
  const float *last_x = a->resid2 + (size_t)(L - 1) * BT * C;
  if (is_llama) {
    rmsnorm_backward(a->d_resid, g->lnf_w, a->d_tmp, last_x, p->lnf_w, a->lnf_rstd, BT, C);
  } else {
    layernorm_backward(a->d_resid, g->lnf_w, g->lnf_b, a->d_tmp, last_x, p->lnf_w, a->lnf_mean, a->lnf_rstd, BT, C);
  }

  for (int l = L - 1; l >= 0; l--) {
    const float *x = (l == 0) ? a->encoded : (a->resid2 + (size_t)(l - 1) * BT * C);
    const float *ln1 = a->ln1 + (size_t)l * BT * C;
    const float *ln1_m = a->ln1_mean + (size_t)l * BT;
    const float *ln1_r = a->ln1_rstd + (size_t)l * BT;
    const float *qkv = a->qkv + (size_t)l * BT * 3 * C;
    const float *probs = a->att_probs + (size_t)l * B * NH * T * T;
    const float *att_out = a->att_out + (size_t)l * BT * C;
    const float *resid1 = a->resid1 + (size_t)l * BT * C;
    const float *ln2 = a->ln2 + (size_t)l * BT * C;
    const float *ln2_m = a->ln2_mean + (size_t)l * BT;
    const float *ln2_r = a->ln2_rstd + (size_t)l * BT;
    const float *fc1_pre = a->fc1_pre + (size_t)l * BT * (size_t)ff_pre;
    const float *fc1_act = a->fc1_act + (size_t)l * BT * (size_t)ff;

    // 1. FeedForward backward
    if (is_llama) {
      linear_backward(
        a->d_fc1_act, g->fc2_w + (size_t)l * (size_t)ff * C, NULL,
        a->d_resid, fc1_act, p->fc2_w + (size_t)l * (size_t)ff * C, BT, ff, C, 0.0f
      );
      swiglu_dropout_backward(a->d_fc1, fc1_pre, a->d_fc1_act, BT, ff, m->mlp_drop_seeds[l], drop_p);
      linear_backward(
        a->d_tmp, g->fc1_w + (size_t)l * C * (size_t)ff_pre, NULL,
        a->d_fc1, ln2, p->fc1_w + (size_t)l * C * (size_t)ff_pre, BT, C, ff_pre, 0.0f
      );
      rmsnorm_backward(a->d_resid, g->ln2_w + (size_t)l * C, a->d_tmp, resid1, p->ln2_w + (size_t)l * C, ln2_r, BT, C);
    } else {
      linear_backward(
        a->d_fc1, g->fc2_w + (size_t)l * (size_t)ff * C, g->fc2_b + (size_t)l * C,
        a->d_resid, fc1_act, p->fc2_w + (size_t)l * (size_t)ff * C, BT, ff, C, 0.0f
      );
      gelu_dropout_backward(a->d_fc1, fc1_pre, a->d_fc1, BT * ff, m->mlp_drop_seeds[l], drop_p);
      linear_backward(
        a->d_tmp, g->fc1_w + (size_t)l * C * (size_t)ff_pre, g->fc1_b + (size_t)l * (size_t)ff_pre,
        a->d_fc1, ln2, p->fc1_w + (size_t)l * C * (size_t)ff_pre, BT, C, ff_pre, 0.0f
      );
      layernorm_backward(
        a->d_resid, g->ln2_w + (size_t)l * C, g->ln2_b + (size_t)l * C,
        a->d_tmp, resid1, p->ln2_w + (size_t)l * C, ln2_m, ln2_r, BT, C
      );
    }

    // 2. Attention backward
    linear_backward(
      a->d_tmp, g->attproj_w + (size_t)l * C * C, g->attproj_b ? (g->attproj_b + (size_t)l * C) : NULL,
      a->d_resid, att_out, p->attproj_w + (size_t)l * C * C, BT, C, C, 0.0f
    );
    attention_backward(a->d_qkv, a->d_tmp, qkv, probs, B, T, C, NH, m->attn_drop_seeds[l], drop_p);
    if (is_llama) {
      rope_apply(a->d_qkv, B, T, C, NH, 0, 1);
      if (use_qk_norm) {
        qknorm_backward(a->d_qkv, qkv, a->qk_rstd + (size_t)l * BT * 2 * NH, B, T, C, NH);
      }
      linear_backward(
        a->d_tmp, g->qkvw + (size_t)l * C * 3 * C, NULL,
        a->d_qkv, ln1, p->qkvw + (size_t)l * C * 3 * C, BT, C, 3 * C, 0.0f
      );
      rmsnorm_backward(a->d_resid, g->ln1_w + (size_t)l * C, a->d_tmp, x, p->ln1_w + (size_t)l * C, ln1_r, BT, C);
    } else {
      linear_backward(
        a->d_tmp, g->qkvw + (size_t)l * C * 3 * C, g->qkvb + (size_t)l * 3 * C,
        a->d_qkv, ln1, p->qkvw + (size_t)l * C * 3 * C, BT, C, 3 * C, 0.0f
      );
      layernorm_backward(
        a->d_resid, g->ln1_w + (size_t)l * C, g->ln1_b + (size_t)l * C,
        a->d_tmp, x, p->ln1_w + (size_t)l * C, ln1_m, ln1_r, BT, C
      );
    }
  }

  encoder_backward(g->wte, g->wpe, a->d_resid, inputs, B, T, C);
}

// ----------------------------------------------------------------------------
// AdamW Optimizer & Gradient Clipping
// ----------------------------------------------------------------------------

static float gpt_clip_grad_norm(MattGPT *m, float max_norm) {
  double sum_sq = 0.0;
  for (size_t i = 0; i < m->num_params; i++) {
    double g = m->grads_memory[i];
    sum_sq += g * g;
  }
  float norm = (float)sqrt(sum_sq);
  if (max_norm > 0.0f && norm > max_norm) {
    float scale = max_norm / (norm + 1e-12f);
    for (size_t i = 0; i < m->num_params; i++) {
      m->grads_memory[i] *= scale;
    }
  }
  return norm;
}

static void gpt_adamw_step(
  MattGPT *m,
  float lr,
  float beta1,
  float beta2,
  float eps,
  float weight_decay
) {
  m->opt_step += 1;
  float bc1 = 1.0f / (1.0f - powf(beta1, (float)m->opt_step));
  float bc2 = 1.0f / (1.0f - powf(beta2, (float)m->opt_step));
  float one_m_b1 = 1.0f - beta1;
  float one_m_b2 = 1.0f - beta2;

  size_t off = 0;
  for (int grp = 0; grp < NUM_PARAM_GROUPS; grp++) {
    size_t sz = m->param_sizes[grp];
    if (sz == 0) continue;
    float lr_wd = m->param_decay[grp] ? (lr * weight_decay) : 0.0f;
    float *p = m->params_memory + off;
    const float *g = m->grads_memory + off;
    float *mm = m->m_memory + off;
    float *vv = m->v_memory + off;

    size_t chunks = sz >= 16384 ? 8 : 1;
    size_t chunk_sz = (sz + chunks - 1) / chunks;
    PARALLEL_FOR(chunks, ch, {
      size_t start = ch * chunk_sz;
      size_t end = start + chunk_sz;
      if (end > sz) end = sz;
      for (size_t i = start; i < end; i++) {
        float gi = g[i];
        float mi = mm[i] = beta1 * mm[i] + one_m_b1 * gi;
        float vi = vv[i] = beta2 * vv[i] + one_m_b2 * gi * gi;
        float update = (mi * bc1) / (sqrtf(vi * bc2) + eps);
        p[i] -= lr * update + lr_wd * p[i];
      }
    });
    off += sz;
  }
}

// ----------------------------------------------------------------------------
// Binary Checkpoints (MGPT v1 = GPT-2 legacy, v2 = GPT-2 & Llama)
// ----------------------------------------------------------------------------

typedef struct {
  int vocab_size;
  int context_length;
  int embed_dim;
  int num_heads;
  int num_layers;
  float dropout;
  int tie_weights;
} GPTConfigV1;

typedef struct {
  uint32_t magic;
  uint32_t version;
  GPTConfigV1 config;
  int32_t global_step;
  int32_t opt_step;
  uint64_t tokens_seen;
  float best_val_loss;
  int32_t has_optimizer;
} CheckpointHeaderV1;

typedef struct {
  uint32_t magic;
  uint32_t version;
  GPTConfig config;
  int32_t global_step;
  int32_t opt_step;
  uint64_t tokens_seen;
  float best_val_loss;
  int32_t has_optimizer;
} CheckpointHeader;

#define CKPT_MAGIC 0x5450474Du // "MGPT"

static int gpt_save_checkpoint(
  const char *path,
  const MattGPT *m,
  int global_step,
  uint64_t tokens_seen,
  float best_val_loss,
  int save_opt
) {
  FILE *f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "[ckpt] failed to open %s for writing\n", path);
    return -1;
  }
  CheckpointHeader hdr;
  memset(&hdr, 0, sizeof(hdr));
  hdr.magic = CKPT_MAGIC;
  hdr.version = 2;
  hdr.config = m->config;
  hdr.global_step = global_step;
  hdr.opt_step = m->opt_step;
  hdr.tokens_seen = tokens_seen;
  hdr.best_val_loss = best_val_loss;
  hdr.has_optimizer = save_opt ? 1 : 0;

  fwrite(&hdr, sizeof(hdr), 1, f);
  fwrite(m->params_memory, sizeof(float), m->num_params, f);
  if (save_opt) {
    fwrite(m->m_memory, sizeof(float), m->num_params, f);
    fwrite(m->v_memory, sizeof(float), m->num_params, f);
  }
  fclose(f);
  return 0;
}

static int gpt_load_checkpoint(
  const char *path,
  MattGPT *m,
  int *global_step,
  uint64_t *tokens_seen,
  float *best_val_loss
) {
  FILE *f = fopen(path, "rb");
  if (!f) return -1;
  uint32_t magic_ver[2];
  if (fread(magic_ver, sizeof(uint32_t), 2, f) != 2 || magic_ver[0] != CKPT_MAGIC ||
      (magic_ver[1] != 1 && magic_ver[1] != 2)) {
    fclose(f);
    fprintf(stderr, "[ckpt] invalid checkpoint header in %s\n", path);
    return -1;
  }
  rewind(f);

  CheckpointHeader hdr;
  memset(&hdr, 0, sizeof(hdr));
  if (magic_ver[1] == 1) {
    CheckpointHeaderV1 h1;
    if (fread(&h1, sizeof(h1), 1, f) != 1) { fclose(f); return -1; }
    hdr.magic = h1.magic;
    hdr.version = h1.version;
    hdr.config.vocab_size = h1.config.vocab_size;
    hdr.config.context_length = h1.config.context_length;
    hdr.config.embed_dim = h1.config.embed_dim;
    hdr.config.num_heads = h1.config.num_heads;
    hdr.config.num_layers = h1.config.num_layers;
    hdr.config.dropout = h1.config.dropout;
    hdr.config.tie_weights = h1.config.tie_weights;
    hdr.config.arch = 0;
    hdr.global_step = h1.global_step;
    hdr.opt_step = h1.opt_step;
    hdr.tokens_seen = h1.tokens_seen;
    hdr.best_val_loss = h1.best_val_loss;
    hdr.has_optimizer = h1.has_optimizer;
  } else {
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) { fclose(f); return -1; }
  }

  gpt_init(m, hdr.config, 42ULL);
  if (fread(m->params_memory, sizeof(float), m->num_params, f) != m->num_params) {
    fclose(f);
    fprintf(stderr, "[ckpt] truncated weights in %s\n", path);
    return -1;
  }
  if (hdr.has_optimizer) {
    if (fread(m->m_memory, sizeof(float), m->num_params, f) == m->num_params &&
        fread(m->v_memory, sizeof(float), m->num_params, f) == m->num_params) {
      m->opt_step = hdr.opt_step;
    }
  }
  fclose(f);
  if (global_step) *global_step = hdr.global_step;
  if (tokens_seen) *tokens_seen = hdr.tokens_seen;
  if (best_val_loss) *best_val_loss = hdr.best_val_loss;
  return 0;
}

// ----------------------------------------------------------------------------
// Fast KV-Cached Inference & Sampling
// ----------------------------------------------------------------------------

typedef struct {
  int max_T;
  int len;
  float *k_cache; // [L, max_T, C]
  float *v_cache; // [L, max_T, C]
  float *tmp_x;   // [C]
  float *tmp_ln;  // [C]
  float *tmp_qkv; // [3*C]
  float *tmp_att; // [C]
  float *tmp_ff;  // [ff_pre]
  float *tmp_ff2; // [ff]
  float *tmp_out; // [C]
  float *scores;  // [max_T]
  float *logits;  // [V]
} KVCache;

static void kv_init(KVCache *kv, const GPTConfig *cfg) {
  int T = cfg->context_length, C = cfg->embed_dim, L = cfg->num_layers, V = cfg->vocab_size;
  int ff = gpt_ff_dim(cfg);
  int ff_pre = (cfg->arch >= 1) ? (2 * ff) : ff;
  kv->max_T = T;
  kv->len = 0;
  kv->k_cache = (float *)calloc((size_t)L * T * C, sizeof(float));
  kv->v_cache = (float *)calloc((size_t)L * T * C, sizeof(float));
  kv->tmp_x = (float *)calloc((size_t)C, sizeof(float));
  kv->tmp_ln = (float *)calloc((size_t)C, sizeof(float));
  kv->tmp_qkv = (float *)calloc((size_t)3 * C, sizeof(float));
  kv->tmp_att = (float *)calloc((size_t)C, sizeof(float));
  kv->tmp_ff = (float *)calloc((size_t)ff_pre, sizeof(float));
  kv->tmp_ff2 = (float *)calloc((size_t)ff, sizeof(float));
  kv->tmp_out = (float *)calloc((size_t)C, sizeof(float));
  kv->scores = (float *)calloc((size_t)T, sizeof(float));
  kv->logits = (float *)calloc((size_t)V, sizeof(float));
}

static void kv_free(KVCache *kv) {
  free(kv->k_cache); free(kv->v_cache);
  free(kv->tmp_x); free(kv->tmp_ln); free(kv->tmp_qkv);
  free(kv->tmp_att); free(kv->tmp_ff); free(kv->tmp_ff2); free(kv->tmp_out);
  free(kv->scores); free(kv->logits);
}

// Single-token incremental forward pass using KV cache
static float *gpt_forward_token(MattGPT *m, KVCache *kv, uint32_t token) {
  int C = m->config.embed_dim;
  int L = m->config.num_layers;
  int NH = m->config.num_heads;
  int hs = C / NH;
  int V = m->config.vocab_size;
  int is_llama = (m->config.arch >= 1);
  int use_qk_norm = (m->config.arch == 2);
  int ff = gpt_ff_dim(&m->config);
  int ff_pre = is_llama ? (2 * ff) : ff;
  int pos = kv->len;
  float scale = 1.0f / sqrtf((float)hs);
  ParameterTensors *p = &m->params;

  const float *te = p->wte + (size_t)token * C;
  if (p->wpe) {
    const float *pe = p->wpe + (size_t)pos * C;
    for (int c = 0; c < C; c++) kv->tmp_x[c] = te[c] + pe[c];
  } else {
    memcpy(kv->tmp_x, te, (size_t)C * sizeof(float));
  }

  for (int l = 0; l < L; l++) {
    if (is_llama) {
      rmsnorm_forward(kv->tmp_ln, NULL, kv->tmp_x, p->ln1_w + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_qkv, kv->tmp_ln, p->qkvw + (size_t)l * C * 3 * C, NULL, 1, C, 3 * C);
      if (use_qk_norm) {
        qknorm_forward(kv->tmp_qkv, NULL, 1, 1, C, NH);
      }
      rope_apply(kv->tmp_qkv, 1, 1, C, NH, pos, 0);
    } else {
      layernorm_forward(kv->tmp_ln, NULL, NULL, kv->tmp_x, p->ln1_w + (size_t)l * C, p->ln1_b + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_qkv, kv->tmp_ln, p->qkvw + (size_t)l * C * 3 * C, p->qkvb + (size_t)l * 3 * C, 1, C, 3 * C);
    }

    float *kc = kv->k_cache + (size_t)l * kv->max_T * C;
    float *vc = kv->v_cache + (size_t)l * kv->max_T * C;
    memcpy(kc + (size_t)pos * C, kv->tmp_qkv + C, (size_t)C * sizeof(float));
    memcpy(vc + (size_t)pos * C, kv->tmp_qkv + 2 * C, (size_t)C * sizeof(float));

    for (int h = 0; h < NH; h++) {
      const float *q = kv->tmp_qkv + h * hs;
      float max_v = -INFINITY;
      for (int t = 0; t <= pos; t++) {
        const float *kt = kc + (size_t)t * C + h * hs;
        float dot = 0.0f;
        for (int d = 0; d < hs; d++) dot += q[d] * kt[d];
        dot *= scale;
        kv->scores[t] = dot;
        if (dot > max_v) max_v = dot;
      }
      float sum = 0.0f;
      for (int t = 0; t <= pos; t++) {
        kv->scores[t] = expf(kv->scores[t] - max_v);
        sum += kv->scores[t];
      }
      float inv_s = 1.0f / sum;
      float *oh = kv->tmp_att + h * hs;
      memset(oh, 0, (size_t)hs * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        float w = kv->scores[t] * inv_s;
        const float *vt = vc + (size_t)t * C + h * hs;
        for (int d = 0; d < hs; d++) oh[d] += w * vt[d];
      }
    }

    linear_forward(kv->tmp_out, kv->tmp_att, p->attproj_w + (size_t)l * C * C,
                   p->attproj_b ? (p->attproj_b + (size_t)l * C) : NULL, 1, C, C);
    for (int c = 0; c < C; c++) kv->tmp_x[c] += kv->tmp_out[c];

    if (is_llama) {
      rmsnorm_forward(kv->tmp_ln, NULL, kv->tmp_x, p->ln2_w + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_ff, kv->tmp_ln, p->fc1_w + (size_t)l * C * (size_t)ff_pre, NULL, 1, C, ff_pre);
      for (int j = 0; j < ff; j++) {
        float g = kv->tmp_ff[j];
        float u = kv->tmp_ff[ff + j];
        kv->tmp_ff2[j] = (g / (1.0f + expf(-g))) * u;
      }
      linear_forward(kv->tmp_out, kv->tmp_ff2, p->fc2_w + (size_t)l * (size_t)ff * C, NULL, 1, ff, C);
    } else {
      layernorm_forward(kv->tmp_ln, NULL, NULL, kv->tmp_x, p->ln2_w + (size_t)l * C, p->ln2_b + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_ff, kv->tmp_ln, p->fc1_w + (size_t)l * C * (size_t)ff_pre, p->fc1_b + (size_t)l * (size_t)ff_pre, 1, C, ff_pre);
      for (int j = 0; j < ff; j++) {
        float x = kv->tmp_ff[j];
        kv->tmp_ff[j] = 0.5f * x * (1.0f + tanhf(GELU_SCALING * (x + 0.044715f * x * x * x)));
      }
      linear_forward(kv->tmp_out, kv->tmp_ff, p->fc2_w + (size_t)l * (size_t)ff * C, p->fc2_b + (size_t)l * C, 1, ff, C);
    }
    for (int c = 0; c < C; c++) kv->tmp_x[c] += kv->tmp_out[c];
  }

  if (is_llama) {
    rmsnorm_forward(kv->tmp_ln, NULL, kv->tmp_x, p->lnf_w, 1, C);
  } else {
    layernorm_forward(kv->tmp_ln, NULL, NULL, kv->tmp_x, p->lnf_w, p->lnf_b, 1, C);
  }
  if (m->config.tie_weights) {
    sgemm_rm(0, 1, 1, V, C, 1.0f, kv->tmp_ln, C, p->wte, C, 0.0f, kv->logits, V);
  } else {
    sgemm_rm(0, 0, 1, V, C, 1.0f, kv->tmp_ln, C, p->lm_head, V, 0.0f, kv->logits, V);
  }
  kv->len += 1;
  return kv->logits;
}

typedef struct { int id; float val; } IdVal;
static int cmp_idval_desc(const void *a, const void *b) {
  float va = ((const IdVal *)a)->val;
  float vb = ((const IdVal *)b)->val;
  return (vb > va) - (vb < va);
}

static uint32_t sample_logits(
  const float *raw_logits,
  int V,
  float temperature,
  int top_k,
  float top_p,
  float rep_penalty,
  const uint32_t *history,
  int hist_len,
  Rng *rng
) {
  IdVal *items = (IdVal *)malloc((size_t)V * sizeof(IdVal));
  for (int i = 0; i < V; i++) {
    items[i].id = i;
    items[i].val = raw_logits[i];
  }
  if (rep_penalty > 1.0f && hist_len > 0) {
    uint8_t *seen = (uint8_t *)calloc((size_t)V, 1);
    int start = hist_len > 256 ? hist_len - 256 : 0;
    for (int i = start; i < hist_len; i++) {
      uint32_t tid = history[i];
      if ((int)tid < V && !seen[tid]) {
        seen[tid] = 1;
        float v = items[tid].val;
        items[tid].val = v >= 0.0f ? (v / rep_penalty) : (v * rep_penalty);
      }
    }
    free(seen);
  }
  if (temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < V; i++) if (items[i].val > items[best].val) best = i;
    uint32_t out = (uint32_t)items[best].id;
    free(items);
    return out;
  }

  qsort(items, (size_t)V, sizeof(IdVal), cmp_idval_desc);
  int count = (top_k > 0 && top_k < V) ? top_k : V;

  float max_v = items[0].val / temperature;
  float sum = 0.0f;
  for (int i = 0; i < count; i++) {
    float p = expf(items[i].val / temperature - max_v);
    items[i].val = p;
    sum += p;
  }

  int keep = count;
  if (top_p > 0.0f && top_p < 1.0f) {
    float cum = 0.0f;
    for (int i = 0; i < count; i++) {
      cum += items[i].val / sum;
      if (cum >= top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  float kept_sum = 0.0f;
  for (int i = 0; i < keep; i++) kept_sum += items[i].val;

  float r = rng_f32(rng) * kept_sum;
  float cur = 0.0f;
  uint32_t picked = (uint32_t)items[keep - 1].id;
  for (int i = 0; i < keep; i++) {
    cur += items[i].val;
    if (r <= cur) {
      picked = (uint32_t)items[i].id;
      break;
    }
  }
  free(items);
  return picked;
}

static void generate_text_ex(
  MattGPT *m,
  const BPETokenizer *tok,
  const char *prompt,
  int max_new,
  float temperature,
  int top_k,
  float top_p,
  float rep_penalty,
  int stop_eot,
  int echo_prompt,
  Rng *rng
) {
  KVCache kv;
  kv_init(&kv, &m->config);
  size_t plen_bytes = strlen(prompt);
  uint32_t *prompt_ids = NULL;
  size_t plen = 0;
  if (tok) {
    prompt_ids = bpe_encode(tok, (const uint8_t *)prompt, plen_bytes, NULL, &plen);
  } else {
    plen = plen_bytes;
    prompt_ids = (uint32_t *)malloc((plen + 1) * sizeof(uint32_t));
    for (size_t i = 0; i < plen; i++) prompt_ids[i] = (uint8_t)prompt[i];
  }
  if (plen == 0) {
    prompt_ids = (uint32_t *)realloc(prompt_ids, sizeof(uint32_t));
    prompt_ids[0] = (tok && tok->eot_id >= 0) ? (uint32_t)tok->eot_id : (uint32_t)'\n';
    plen = 1;
  }

  int cap = (int)plen + max_new + 16;
  uint32_t *ids = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
  int len = (int)plen;
  memcpy(ids, prompt_ids, plen * sizeof(uint32_t));
  free(prompt_ids);

  int start = len > m->config.context_length ? (len - m->config.context_length) : 0;
  float *logits = NULL;
  for (int i = start; i < len; i++) {
    logits = gpt_forward_token(m, &kv, ids[i]);
  }
  if (echo_prompt) {
    printf("%s", prompt);
    fflush(stdout);
  }

  for (int step = 0; step < max_new; step++) {
    uint32_t next_id = sample_logits(logits, m->config.vocab_size, temperature, top_k, top_p, rep_penalty, ids, len, rng);
    ids[len++] = next_id;
    if (tok) {
      if (tok->eot_id >= 0 && next_id == (uint32_t)tok->eot_id) {
        if (stop_eot) break;
        printf("\n\n---\n\n");
      } else {
        size_t blen = 0;
        const uint8_t *bytes = bpe_token_bytes(tok, next_id, &blen);
        if (bytes && blen > 0) fwrite(bytes, 1, blen, stdout);
      }
    } else {
      putchar((int)(next_id & 0xFF));
    }
    fflush(stdout);
    if (step == max_new - 1) break;

    if (kv.len >= m->config.context_length) {
      int keep = m->config.context_length - (m->config.context_length / 4);
      if (keep < 1) keep = 1;
      if (keep > len) keep = len;
      kv.len = 0;
      int wstart = len - keep;
      for (int i = wstart; i < len; i++) {
        logits = gpt_forward_token(m, &kv, ids[i]);
      }
    } else {
      logits = gpt_forward_token(m, &kv, next_id);
    }
  }
  putchar('\n');
  free(ids);
  kv_free(&kv);
}

static void generate_text(
  MattGPT *m,
  const BPETokenizer *tok,
  const char *prompt,
  int max_new,
  float temperature,
  int top_k,
  float top_p,
  float rep_penalty,
  int stop_eot,
  Rng *rng
) {
  generate_text_ex(m, tok, prompt, max_new, temperature, top_k, top_p, rep_penalty, stop_eot, 1, rng);
}

// ----------------------------------------------------------------------------
// Memory-Mapped Dataset (supports .txt bytes, .tokens.bin u32, AND .sft.bin!)
// ----------------------------------------------------------------------------

#define SFT_MAGIC 0x31544653u // "SFT1"

typedef struct {
  int fd;
  void *map;
  size_t byte_size;
  int is_u32;
  int is_sft;
  int sft_seq_len;
  size_t num_tokens;   // for raw/u32: tokens; for SFT: number of examples
} Dataset;

static int dataset_open(Dataset *ds, const char *path) {
  memset(ds, 0, sizeof(*ds));
  ds->fd = open(path, O_RDONLY);
  if (ds->fd < 0) {
    fprintf(stderr, "[data] failed to open %s\n", path);
    return -1;
  }
  struct stat st;
  if (fstat(ds->fd, &st) != 0 || st.st_size <= 0) {
    close(ds->fd);
    return -1;
  }
  ds->byte_size = (size_t)st.st_size;
  ds->map = mmap(NULL, ds->byte_size, PROT_READ, MAP_PRIVATE, ds->fd, 0);
  if (ds->map == MAP_FAILED) {
    close(ds->fd);
    return -1;
  }
  if (ds->byte_size >= 16) {
    const uint32_t *hdr = (const uint32_t *)ds->map;
    if (hdr[0] == SFT_MAGIC && hdr[1] == 1u) {
      ds->is_sft = 1;
      ds->is_u32 = 1;
      ds->sft_seq_len = (int)hdr[2];
      ds->num_tokens = (size_t)hdr[3]; // example count
      return 0;
    }
  }
  size_t plen = strlen(path);
  ds->is_u32 = (plen >= 4 && strcmp(path + plen - 4, ".bin") == 0);
  ds->num_tokens = ds->is_u32 ? (ds->byte_size / 4) : ds->byte_size;
  return 0;
}

static void dataset_close(Dataset *ds) {
  if (ds->map && ds->map != MAP_FAILED) munmap(ds->map, ds->byte_size);
  if (ds->fd >= 0) close(ds->fd);
}

static void dataset_sample_batch(
  const Dataset *ds,
  uint32_t *inputs,
  uint32_t *targets,
  int B,
  int T,
  size_t start_idx,
  size_t end_idx,
  int overfit,
  Rng *rng
) {
  if (ds->is_sft) {
    size_t range = end_idx - start_idx;
    const uint32_t *base = ((const uint32_t *)ds->map) + 4; // skip 16-byte SFT1 header
    size_t stride = (size_t)ds->sft_seq_len * 2;
    int copy_t = T < ds->sft_seq_len ? T : ds->sft_seq_len;
    for (int b = 0; b < B; b++) {
      size_t ex = start_idx + (overfit ? 0 : (size_t)(rng_u64(rng) % range));
      const uint32_t *rec = base + ex * stride;
      memcpy(inputs + (size_t)b * T, rec, (size_t)copy_t * sizeof(uint32_t));
      memcpy(targets + (size_t)b * T, rec + ds->sft_seq_len, (size_t)copy_t * sizeof(uint32_t));
      for (int t = copy_t; t < T; t++) {
        inputs[(size_t)b * T + t] = 0u;
        targets[(size_t)b * T + t] = SFT_IGNORE_INDEX;
      }
    }
    return;
  }

  size_t range = end_idx - start_idx;
  size_t max_start = range - (size_t)T - 1;
  const uint32_t *u32 = (const uint32_t *)ds->map;
  const uint8_t *u8 = (const uint8_t *)ds->map;
  for (int b = 0; b < B; b++) {
    size_t off = start_idx + (overfit ? 0 : (size_t)(rng_u64(rng) % (max_start + 1)));
    for (int t = 0; t < T; t++) {
      inputs[(size_t)b * T + t] = ds->is_u32 ? u32[off + t] : (uint32_t)u8[off + t];
      targets[(size_t)b * T + t] = ds->is_u32 ? u32[off + t + 1] : (uint32_t)u8[off + t + 1];
    }
  }
}

static float lr_schedule(int step, float base_lr, int warmup, int max_steps) {
  if (max_steps <= 0) return base_lr;
  if (step < warmup) return base_lr * (float)(step + 1) / (float)(warmup > 0 ? warmup : 1);
  float denom = (float)(max_steps > warmup ? (max_steps - warmup) : 1);
  float prog = (float)(step - warmup) / denom;
  if (prog > 1.0f) prog = 1.0f;
  if (prog < 0.0f) prog = 0.0f;
  float cosine = 0.5f * (1.0f + cosf((float)M_PI * prog));
  float min_lr = base_lr * 0.1f;
  return min_lr + (base_lr - min_lr) * cosine;
}

// ----------------------------------------------------------------------------
// CLI Entrypoint
// ----------------------------------------------------------------------------

static uint32_t *build_chat_turn_ids(
  const BPETokenizer *tok,
  const char *sys_prompt,
  const char *user_msg,
  int is_first_turn,
  size_t *out_len
) {
  if (tok && tok->user_id >= 0 && tok->asst_id >= 0 && tok->eot_id >= 0) {
    size_t slen = 0, ulen = 0;
    uint32_t *sids = (is_first_turn && sys_prompt && sys_prompt[0] && tok->sys_id >= 0)
      ? bpe_encode(tok, (const uint8_t *)sys_prompt, strlen(sys_prompt), NULL, &slen) : NULL;
    uint32_t *uids = bpe_encode(tok, (const uint8_t *)user_msg, strlen(user_msg), NULL, &ulen);
    size_t total = (sids ? (slen + 2) : 0) + ulen + 3;
    uint32_t *out = (uint32_t *)malloc(total * sizeof(uint32_t));
    size_t pos = 0;
    if (sids) {
      out[pos++] = (uint32_t)tok->sys_id;
      memcpy(out + pos, sids, slen * sizeof(uint32_t));
      pos += slen;
      out[pos++] = (uint32_t)tok->eot_id;
      free(sids);
    }
    out[pos++] = (uint32_t)tok->user_id;
    memcpy(out + pos, uids, ulen * sizeof(uint32_t));
    pos += ulen;
    out[pos++] = (uint32_t)tok->eot_id;
    out[pos++] = (uint32_t)tok->asst_id;
    free(uids);
    *out_len = pos;
    return out;
  }

  size_t cap = strlen(user_msg) + 64;
  char *formatted = (char *)malloc(cap);
  snprintf(formatted, cap, "%sUser: %s\nAssistant:\n", is_first_turn ? "" : "\n", user_msg);
  uint32_t *out = NULL;
  if (tok) {
    out = bpe_encode(tok, (const uint8_t *)formatted, strlen(formatted), NULL, out_len);
  } else {
    size_t n = strlen(formatted);
    out = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)formatted[i];
    *out_len = n;
  }
  free(formatted);
  return out;
}

#ifndef MATTGPT_NO_MAIN
int main(int argc, char **argv) {
  const char *data_path = "../shakespeare.txt";
  const char *ckpt_path = "../checkpoints/shakespeare.c.ckpt";
  const char *init_from = NULL;
  const char *tok_path = NULL;
  const char *prompt = "ROMEO:\n";
  const char *chat_prompt = NULL;
  const char *sys_prompt = "You are MattGPT, a helpful, clear, and concise AI assistant.";
  GPTConfig cfg = {
    .vocab_size = 256,
    .context_length = 256,
    .embed_dim = 128,
    .num_heads = 4,
    .num_layers = 4,
    .dropout = 0.05f,
    .tie_weights = 0,
    .arch = 0
  };
  int dropout_set = 0;
  int batch_size = 8;
  int grad_accum = 2;
  int max_steps = 1000;
  int warmup_steps = 50;
  int log_every = 50;
  int val_every = 100;
  int val_batches = 10;
  int sample_every = 200;
  int save_every = 500;
  int max_new_tokens = 200;
  float base_lr = 3e-3f;
  float weight_decay = 0.05f;
  float grad_clip = 1.0f;
  float val_split = 0.1f;
  float temperature = 0.8f;
  int top_k = 40;
  float top_p = 0.95f;
  float rep_penalty = 1.1f;
  int stop_eot = 1;
  int overfit = 0;
  int infer_mode = 0;
  int chat_mode = 0;
  int resume = 0;
  int save_opt = 1;
  int use_metal = 1; // auto-use Metal GPU when built with USE_METAL; pass --cpu to force CPU
  int seed_set = 0;
  uint64_t seed = 42ULL;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_path = argv[++i];
    else if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_path = argv[++i];
    else if (strcmp(argv[i], "--init-from") == 0 && i + 1 < argc) init_from = argv[++i];
    else if (strcmp(argv[i], "--tok") == 0 && i + 1 < argc) tok_path = argv[++i];
    else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
    else if (strcmp(argv[i], "--chat-prompt") == 0 && i + 1 < argc) { chat_prompt = argv[++i]; infer_mode = 1; }
    else if (strcmp(argv[i], "--sys") == 0 && i + 1 < argc) sys_prompt = argv[++i];
    else if (strcmp(argv[i], "--chat") == 0) { chat_mode = 1; infer_mode = 1; }
    else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) cfg.vocab_size = atoi(argv[++i]);
    else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) cfg.context_length = atoi(argv[++i]);
    else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.embed_dim = atoi(argv[++i]);
    else if (strcmp(argv[i], "--heads") == 0 && i + 1 < argc) cfg.num_heads = atoi(argv[++i]);
    else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) cfg.num_layers = atoi(argv[++i]);
    else if (strcmp(argv[i], "--dropout") == 0 && i + 1 < argc) { cfg.dropout = (float)atof(argv[++i]); dropout_set = 1; }
    else if (strcmp(argv[i], "--tie-weights") == 0) cfg.tie_weights = 1;
    else if (strcmp(argv[i], "--llama") == 0) cfg.arch = (cfg.arch == 2 ? 2 : 1);
    else if (strcmp(argv[i], "--qk-norm") == 0) cfg.arch = 2;
    else if (strcmp(argv[i], "--gpt2") == 0) cfg.arch = 0;
    else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
    else if (strcmp(argv[i], "--accum") == 0 && i + 1 < argc) grad_accum = atoi(argv[++i]);
    else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) max_steps = atoi(argv[++i]);
    else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup_steps = atoi(argv[++i]);
    else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) base_lr = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) weight_decay = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--clip") == 0 && i + 1 < argc) grad_clip = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--log-every") == 0 && i + 1 < argc) log_every = atoi(argv[++i]);
    else if (strcmp(argv[i], "--val-every") == 0 && i + 1 < argc) val_every = atoi(argv[++i]);
    else if (strcmp(argv[i], "--sample-every") == 0 && i + 1 < argc) sample_every = atoi(argv[++i]);
    else if (strcmp(argv[i], "--save-every") == 0 && i + 1 < argc) save_every = atoi(argv[++i]);
    else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_new_tokens = atoi(argv[++i]);
    else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temperature = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
    else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--rep-penalty") == 0 && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
    else if (strcmp(argv[i], "--no-stop-eot") == 0) stop_eot = 0;
    else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) { seed = (uint64_t)strtoull(argv[++i], NULL, 10); seed_set = 1; }
    else if (strcmp(argv[i], "--overfit") == 0) overfit = 1;
    else if (strcmp(argv[i], "--infer") == 0) infer_mode = 1;
    else if (strcmp(argv[i], "--resume") == 0) resume = 1;
    else if (strcmp(argv[i], "--no-save-opt") == 0) save_opt = 0;
    else if (strcmp(argv[i], "--metal") == 0) use_metal = 1;
    else if (strcmp(argv[i], "--cpu") == 0) use_metal = 0;
  }

  BPETokenizer tok_storage;
  BPETokenizer *tok = NULL;
  if (tok_path) {
    if (bpe_load(&tok_storage, tok_path) != 0) return 1;
    tok = &tok_storage;
    cfg.vocab_size = (int)tok->vocab_size;
  }

  float cli_dropout = cfg.dropout;
  if (overfit) cfg.dropout = 0.0f;

  MattGPT model;
  int start_step = 0;
  uint64_t tokens_seen = 0;
  float best_val_loss = INFINITY;

  if (init_from && !infer_mode && !resume) {
    int dummy_step = 0;
    uint64_t dummy_toks = 0;
    float dummy_val = INFINITY;
    if (gpt_load_checkpoint(init_from, &model, &dummy_step, &dummy_toks, &dummy_val) != 0) {
      fprintf(stderr, "[setup] --init-from checkpoint not found: %s\n", init_from);
      if (tok) bpe_free(tok);
      return 1;
    }
    /* Fresh optimizer state for SFT fine-tuning */
    memset(model.m_memory, 0, model.num_params * sizeof(float));
    memset(model.v_memory, 0, model.num_params * sizeof(float));
    model.opt_step = 0;
    if (dropout_set) model.config.dropout = cli_dropout;
    if (overfit) model.config.dropout = 0.0f;
    cfg = model.config;
    printf("[setup] initialized weights from %s (fresh optimizer, dropout=%.2f)\n", init_from, cfg.dropout);
    if (tok && (int)tok->vocab_size != cfg.vocab_size) {
      fprintf(stderr, "[setup] tokenizer vocab (%u) does not match checkpoint vocab (%d)\n",
              tok->vocab_size, cfg.vocab_size);
      bpe_free(tok);
      gpt_free(&model);
      return 1;
    }
  } else if (infer_mode || resume) {
    if (gpt_load_checkpoint(ckpt_path, &model, &start_step, &tokens_seen, &best_val_loss) != 0) {
      if (infer_mode) {
        fprintf(stderr, "[infer] checkpoint not found: %s\n", ckpt_path);
        if (tok) bpe_free(tok);
        return 1;
      }
      gpt_init(&model, cfg, seed);
    } else {
      printf("[setup] loaded checkpoint %s (step=%d, tokens_seen=%llu, best_val=%.4f)\n",
             ckpt_path, start_step, (unsigned long long)tokens_seen, best_val_loss);
      if (dropout_set && !infer_mode) model.config.dropout = cli_dropout;
      cfg = model.config;
      if (tok && (int)tok->vocab_size != cfg.vocab_size) {
        fprintf(stderr, "[setup] tokenizer vocab (%u) does not match checkpoint vocab (%d)\n",
                tok->vocab_size, cfg.vocab_size);
        bpe_free(tok);
        gpt_free(&model);
        return 1;
      }
    }
  } else {
    gpt_init(&model, cfg, seed);
  }

  if (infer_mode) {
    if (!tok && cfg.vocab_size != 256) {
      fprintf(stderr, "[infer] model has vocab_size=%d (>256); please pass --tok <path.bpe>\n", cfg.vocab_size);
      gpt_free(&model);
      return 1;
    }
    Rng sample_rng = {
      .state = seed_set ? (seed ^ 0x9e3779b97f4a7c15ULL) : ((uint64_t)time(NULL) ^ 0x9e3779b97f4a7c15ULL)
    };
    if (sample_rng.state == 0) sample_rng.state = 1ULL;

    if (chat_mode) {
      const char *arch_name = cfg.arch == 2 ? "llama+qknorm" : (cfg.arch == 1 ? "llama" : "gpt2");
      printf("MattGPT Chat (%s, %zu params, ctx=%d, temp=%.2f). Commands: /reset, /quit\n\n",
             arch_name, model.num_params, cfg.context_length, temperature);
      KVCache kv;
      kv_init(&kv, &model.config);
      int hist_cap = cfg.context_length * 8 + 1024;
      uint32_t *hist = (uint32_t *)malloc((size_t)hist_cap * sizeof(uint32_t));
      int hist_len = 0;
      char line[2048];

      for (;;) {
        printf("You> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "quit") == 0 || strcmp(line, "exit") == 0) break;
        if (strcmp(line, "/reset") == 0) {
          kv.len = 0;
          hist_len = 0;
          printf("[chat] context cleared.\n\n");
          continue;
        }

        size_t plen = 0;
        uint32_t *pids = build_chat_turn_ids(tok, sys_prompt, line, hist_len == 0, &plen);

        if (hist_len + (int)plen + max_new_tokens + 16 > hist_cap) {
          hist_cap = (hist_len + (int)plen + max_new_tokens + 1024) * 2;
          hist = (uint32_t *)realloc(hist, (size_t)hist_cap * sizeof(uint32_t));
        }

        float *logits = NULL;
        for (size_t i = 0; i < plen; i++) {
          hist[hist_len++] = pids[i];
          if (kv.len >= cfg.context_length) {
            int keep = cfg.context_length - (cfg.context_length / 4);
            if (keep < 1) keep = 1;
            if (keep > hist_len) keep = hist_len;
            kv.len = 0;
            for (int j = hist_len - keep; j < hist_len; j++) {
              logits = gpt_forward_token(&model, &kv, hist[j]);
            }
          } else {
            logits = gpt_forward_token(&model, &kv, pids[i]);
          }
        }
        free(pids);

        printf("\n");
        for (int step = 0; step < max_new_tokens; step++) {
          uint32_t next_id = sample_logits(logits, cfg.vocab_size, temperature, top_k, top_p, rep_penalty, hist, hist_len, &sample_rng);
          hist[hist_len++] = next_id;
          int is_eot = (tok && tok->eot_id >= 0 && next_id == (uint32_t)tok->eot_id);
          if (!is_eot) {
            if (tok) {
              size_t blen = 0;
              const uint8_t *bytes = bpe_token_bytes(tok, next_id, &blen);
              if (bytes && blen > 0) fwrite(bytes, 1, blen, stdout);
            } else {
              putchar((int)(next_id & 0xFF));
            }
            fflush(stdout);
          }

          if (kv.len >= cfg.context_length) {
            int keep = cfg.context_length - (cfg.context_length / 4);
            if (keep < 1) keep = 1;
            if (keep > hist_len) keep = hist_len;
            kv.len = 0;
            for (int j = hist_len - keep; j < hist_len; j++) {
              logits = gpt_forward_token(&model, &kv, hist[j]);
            }
          } else {
            logits = gpt_forward_token(&model, &kv, next_id);
          }
          if (is_eot) break;
        }
        printf("\n\n");
      }
      free(hist);
      kv_free(&kv);
    } else if (chat_prompt) {
      KVCache kv;
      kv_init(&kv, &model.config);
      size_t plen = 0;
      uint32_t *pids = build_chat_turn_ids(tok, sys_prompt, chat_prompt, 1, &plen);
      int cap = (int)plen + max_new_tokens + 16;
      uint32_t *ids = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
      int len = (int)plen;
      memcpy(ids, pids, plen * sizeof(uint32_t));
      free(pids);
      int start = len > cfg.context_length ? (len - cfg.context_length) : 0;
      float *logits = NULL;
      for (int i = start; i < len; i++) logits = gpt_forward_token(&model, &kv, ids[i]);
      for (int step = 0; step < max_new_tokens; step++) {
        uint32_t next_id = sample_logits(logits, cfg.vocab_size, temperature, top_k, top_p, rep_penalty, ids, len, &sample_rng);
        ids[len++] = next_id;
        if (tok && tok->eot_id >= 0 && next_id == (uint32_t)tok->eot_id) break;
        if (tok) {
          size_t blen = 0;
          const uint8_t *bytes = bpe_token_bytes(tok, next_id, &blen);
          if (bytes && blen > 0) fwrite(bytes, 1, blen, stdout);
        } else {
          putchar((int)(next_id & 0xFF));
        }
        fflush(stdout);
        if (step == max_new_tokens - 1) break;
        if (kv.len >= cfg.context_length) {
          int keep = cfg.context_length - (cfg.context_length / 4);
          if (keep < 1) keep = 1;
          if (keep > len) keep = len;
          kv.len = 0;
          for (int i = len - keep; i < len; i++) logits = gpt_forward_token(&model, &kv, ids[i]);
        } else {
          logits = gpt_forward_token(&model, &kv, next_id);
        }
      }
      putchar('\n');
      free(ids);
      kv_free(&kv);
    } else {
      generate_text(&model, tok, prompt, max_new_tokens, temperature, top_k, top_p, rep_penalty, stop_eot, &sample_rng);
    }
    if (tok) bpe_free(tok);
    gpt_free(&model);
    return 0;
  }

  Dataset ds;
  if (dataset_open(&ds, data_path) != 0) {
    if (tok) bpe_free(tok);
    gpt_free(&model);
    return 1;
  }
  if (tok && !ds.is_u32) {
    fprintf(stderr, "[warn] --tok is set (V=%u) but --data %s is raw bytes, not a .bin token file! Encode first with ./bpe encode.\n",
            tok->vocab_size, data_path);
  }

  size_t min_split = ds.is_sft ? (size_t)batch_size : ((size_t)cfg.context_length + 1);
  int can_val = (val_split > 0.0f && ds.num_tokens >= min_split * 2);
  size_t val_tokens = can_val ? (size_t)((double)ds.num_tokens * val_split) : 0;
  if (can_val && val_tokens < min_split) val_tokens = min_split;
  if (can_val && val_tokens > ds.num_tokens - min_split) val_tokens = ds.num_tokens - min_split;
  size_t train_tokens = ds.num_tokens - val_tokens;

#ifdef USE_METAL
  if (use_metal) {
    if (gpt_attach_metal(&model) != 0) {
      fprintf(stderr, "[setup] Metal unavailable, falling back to CPU (Accelerate+GCD)\n");
    }
  }
#else
  (void)use_metal;
#endif

  printf("[setup] mattgpt-c (Accelerate=%s, GCD=%s, Metal=%s)\n",
#ifdef USE_ACCELERATE
         "on",
#else
         "off",
#endif
#ifdef USE_GCD
         "on",
#else
         "off",
#endif
#ifdef USE_METAL
         model.metal ? metal_device_name(model.metal) : "off"
#else
         "off"
#endif
  );
  printf("[setup] data=%s %s=%zu (train=%zu, val=%zu) tie_weights=%d\n",
         data_path, ds.is_sft ? "sft_examples" : "tokens", ds.num_tokens, train_tokens, val_tokens, cfg.tie_weights);
  printf("[setup] model: arch=%s V=%d T=%d C=%d H=%d L=%d ff=%d params=%zu\n",
         cfg.arch == 2 ? "llama+qknorm" : (cfg.arch == 1 ? "llama" : "gpt2"),
         cfg.vocab_size, cfg.context_length, cfg.embed_dim, cfg.num_heads, cfg.num_layers,
         gpt_ff_dim(&cfg), model.num_params);
  printf("[setup] train: B=%d accum=%d eff_tokens=%d steps=%d lr=%.2e\n",
         batch_size, grad_accum, batch_size * cfg.context_length * grad_accum, max_steps, base_lr);

  size_t bt = (size_t)batch_size * (size_t)cfg.context_length;
  uint32_t *inputs = (uint32_t *)malloc((size_t)grad_accum * bt * sizeof(uint32_t));
  uint32_t *targets = (uint32_t *)malloc((size_t)grad_accum * bt * sizeof(uint32_t));
  uint32_t *all_attn_seeds = (uint32_t *)malloc((size_t)grad_accum * (size_t)cfg.num_layers * sizeof(uint32_t));
  uint32_t *all_mlp_seeds = (uint32_t *)malloc((size_t)grad_accum * (size_t)cfg.num_layers * sizeof(uint32_t));
  char best_ckpt_path[512];
  snprintf(best_ckpt_path, sizeof(best_ckpt_path), "%s.best", ckpt_path);

  Rng data_rng = { .state = seed ^ 0x123456789ABCDEF0ULL };
  Rng sample_rng = { .state = seed ^ 0xCAFEBABE12345678ULL };
  double run_start = now_ms();
  uint64_t initial_tokens = tokens_seen;
  double total_step_ms = 0.0;

  for (int step = start_step; step < max_steps; step++) {
    double s0 = now_ms();
    float lr = lr_schedule(step, base_lr, warmup_steps, max_steps);
    float mean_loss = 0.0f;
    float gnorm = 0.0f;

#ifdef USE_METAL
    if (model.metal) {
      for (int acc = 0; acc < grad_accum; acc++) {
        dataset_sample_batch(&ds, inputs + (size_t)acc * bt, targets + (size_t)acc * bt,
                             batch_size, cfg.context_length, 0, train_tokens, overfit, &data_rng);
        tokens_seen += (uint64_t)bt;
        for (int l = 0; l < cfg.num_layers; l++) {
          all_attn_seeds[(size_t)acc * cfg.num_layers + l] = (uint32_t)rng_u64(&model.rng);
          all_mlp_seeds[(size_t)acc * cfg.num_layers + l] = (uint32_t)rng_u64(&model.rng);
        }
      }
      model.opt_step += 1;
      mean_loss = metal_train_step(
        model.metal, inputs, targets, grad_accum, batch_size, cfg.context_length,
        all_attn_seeds, all_mlp_seeds, model.opt_step,
        lr, 0.9f, 0.999f, 1e-8f, weight_decay, grad_clip, &gnorm
      );
    } else
#endif
    {
      gpt_zero_grad(&model);
      float loss_sum = 0.0f;
      float grad_scale = 1.0f / (float)grad_accum;
      for (int acc = 0; acc < grad_accum; acc++) {
        dataset_sample_batch(&ds, inputs, targets, batch_size, cfg.context_length, 0, train_tokens, overfit, &data_rng);
        tokens_seen += (uint64_t)bt;
        float loss = gpt_forward(&model, inputs, targets, batch_size, cfg.context_length, 1, grad_scale);
        loss_sum += loss;
        gpt_backward(&model, inputs, batch_size, cfg.context_length, 1);
      }
      mean_loss = loss_sum / (float)grad_accum;
      gnorm = gpt_clip_grad_norm(&model, grad_clip);
      gpt_adamw_step(&model, lr, 0.9f, 0.999f, 1e-8f, weight_decay);
    }

    double step_ms = now_ms() - s0;
    total_step_ms += step_ms;

    if (log_every > 0 && step % log_every == 0) {
      int done = step - start_step + 1;
      double elapsed_s = (now_ms() - run_start) / 1000.0;
      double tps = (double)(tokens_seen - initial_tokens) / (elapsed_s > 1e-6 ? elapsed_s : 1e-6);
      printf("[train] step=%d loss=%.4f ppl=%.2f lr=%.2e grad_norm=%.4f avg_step_ms=%.2f elapsed_s=%.1f tokens_seen=%llu tok_per_s=%.0f\n",
             step, mean_loss, expf(mean_loss < 20.0f ? mean_loss : 20.0f), lr, gnorm,
             total_step_ms / done, elapsed_s, (unsigned long long)tokens_seen, tps);
      fflush(stdout);
    }

    if (can_val && val_every > 0 && step > 0 && step % val_every == 0) {
      float vloss = 0.0f;
      for (int vb = 0; vb < val_batches; vb++) {
        dataset_sample_batch(&ds, inputs, targets, batch_size, cfg.context_length, train_tokens, ds.num_tokens, 0, &data_rng);
#ifdef USE_METAL
        if (model.metal) {
          vloss += metal_forward_backward(model.metal, inputs, targets, batch_size, cfg.context_length, 0, 0, 0.0f, NULL, NULL);
        } else
#endif
        {
          vloss += gpt_forward(&model, inputs, targets, batch_size, cfg.context_length, 0, 0.0f);
        }
      }
      vloss /= (float)val_batches;
      printf("[val] step=%d loss=%.4f ppl=%.2f\n", step, vloss, expf(vloss < 20.0f ? vloss : 20.0f));
      if (vloss < best_val_loss) {
        best_val_loss = vloss;
        gpt_save_checkpoint(best_ckpt_path, &model, step + 1, tokens_seen, best_val_loss, save_opt);
        printf("[val] best checkpoint saved step=%d loss=%.4f path=%s\n", step, vloss, best_ckpt_path);
      }
      fflush(stdout);
    }

    if (!overfit && sample_every > 0 && step > 0 && step % sample_every == 0 && (tok != NULL || cfg.vocab_size == 256)) {
      printf("[sample step=%d]\n", step);
      generate_text(&model, tok, prompt, 160, temperature, top_k, top_p, rep_penalty, stop_eot, &sample_rng);
    }

    if (save_every > 0 && step > 0 && step % save_every == 0) {
      gpt_save_checkpoint(ckpt_path, &model, step + 1, tokens_seen, best_val_loss, save_opt);
      printf("[train] checkpoint saved step=%d\n", step);
    }
  }

  gpt_save_checkpoint(ckpt_path, &model, max_steps, tokens_seen, best_val_loss, save_opt);
  printf("[train] done in %.1fs, saved %s\n", (now_ms() - run_start) / 1000.0, ckpt_path);
  if (tok != NULL || cfg.vocab_size == 256) {
    printf("\n[final sample]\n");
    generate_text(&model, tok, prompt, max_new_tokens, temperature, top_k, top_p, rep_penalty, stop_eot, &sample_rng);
  }

  free(inputs);
  free(targets);
  free(all_attn_seeds);
  free(all_mlp_seeds);
  dataset_close(&ds);
  if (tok) bpe_free(tok);
  gpt_free(&model);
  return 0;
}
#endif
