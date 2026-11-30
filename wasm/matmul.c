#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#ifdef __wasm_relaxed_simd__
#define FMA4(a, b, c) wasm_f32x4_relaxed_madd((a), (b), (c))
#else
#define FMA4(a, b, c) wasm_f32x4_add((c), wasm_f32x4_mul((a), (b)))
#endif
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const float GELU_SQRT_2_OVER_PI = 0.7978845608028654f;

extern unsigned char __heap_base;
static uint32_t heap_ptr = 0;

uint32_t alloc(uint32_t size) {
  if (heap_ptr == 0) {
    heap_ptr = (uint32_t)(uintptr_t)&__heap_base;
  }
  uint32_t ptr = heap_ptr;
  uint32_t aligned = (size + 7u) & ~7u;
  heap_ptr += aligned;
  return ptr;
}

void reset_heap(void) {
  heap_ptr = (uint32_t)(uintptr_t)&__heap_base;
}

// Fast stateless deterministic dropout mask (identical between fwd and bwd)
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

#ifdef __wasm_simd128__
// Accurate 4-wide SIMD expf (~1e-7 relative error) using Cody-Waite range reduction
static inline v128_t expf_x4(v128_t x) {
  const v128_t v_min = wasm_f32x4_splat(-88.37626266f);
  const v128_t v_max = wasm_f32x4_splat(88.37626266f);
  x = wasm_f32x4_max(wasm_f32x4_min(x, v_max), v_min);

  const v128_t v_log2e = wasm_f32x4_splat(1.4426950408889634f);
  const v128_t v_ln2_hi = wasm_f32x4_splat(0.693359375f);
  const v128_t v_ln2_lo = wasm_f32x4_splat(-2.12194440e-4f);

  v128_t kf = wasm_f32x4_nearest(wasm_f32x4_mul(x, v_log2e));
  v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(kf, v_ln2_hi));
  r = wasm_f32x4_sub(r, wasm_f32x4_mul(kf, v_ln2_lo));

  // Degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
  v128_t p = wasm_f32x4_splat(1.9875691500e-4f);
  p = FMA4(p, r, wasm_f32x4_splat(1.3981999507e-3f));
  p = FMA4(p, r, wasm_f32x4_splat(8.3334519073e-3f));
  p = FMA4(p, r, wasm_f32x4_splat(4.1665795894e-2f));
  p = FMA4(p, r, wasm_f32x4_splat(1.6666665459e-1f));
  p = FMA4(p, r, wasm_f32x4_splat(5.0000001201e-1f));
  p = FMA4(p, wasm_f32x4_mul(r, r), wasm_f32x4_add(r, wasm_f32x4_splat(1.0f)));

  v128_t ki = wasm_i32x4_trunc_sat_f32x4(kf);
  v128_t pow2k = wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23);
  return wasm_f32x4_mul(p, pow2k);
}

// Accurate 4-wide SIMD tanhf via (1 - exp(-2|x|)) / (1 + exp(-2|x|))
static inline v128_t tanhf_x4(v128_t x) {
  const v128_t sign_mask = wasm_i32x4_splat((int32_t)0x80000000u);
  const v128_t v_one = wasm_f32x4_splat(1.0f);
  const v128_t v_neg2 = wasm_f32x4_splat(-2.0f);

  v128_t sign = wasm_v128_and(x, sign_mask);
  v128_t ax = wasm_f32x4_abs(x);
  v128_t e = expf_x4(wasm_f32x4_mul(v_neg2, ax));
  v128_t t = wasm_f32x4_div(wasm_f32x4_sub(v_one, e), wasm_f32x4_add(v_one, e));
  return wasm_v128_or(t, sign);
}

static inline v128_t gelu_x4(v128_t x) {
  const v128_t vc = wasm_f32x4_splat(GELU_SQRT_2_OVER_PI);
  const v128_t vk = wasm_f32x4_splat(0.044715f);
  const v128_t vhalf = wasm_f32x4_splat(0.5f);
  const v128_t vone = wasm_f32x4_splat(1.0f);

  v128_t x2 = wasm_f32x4_mul(x, x);
  v128_t inner = wasm_f32x4_mul(vc, FMA4(vk, wasm_f32x4_mul(x2, x), x));
  return wasm_f32x4_mul(wasm_f32x4_mul(vhalf, x), wasm_f32x4_add(vone, tanhf_x4(inner)));
}

static inline v128_t gelu_grad_x4(v128_t x) {
  const v128_t vc = wasm_f32x4_splat(GELU_SQRT_2_OVER_PI);
  const v128_t vk = wasm_f32x4_splat(0.044715f);
  const v128_t v3k = wasm_f32x4_splat(3.0f * 0.044715f);
  const v128_t vhalf = wasm_f32x4_splat(0.5f);
  const v128_t vone = wasm_f32x4_splat(1.0f);

  v128_t x2 = wasm_f32x4_mul(x, x);
  v128_t inner = wasm_f32x4_mul(vc, FMA4(vk, wasm_f32x4_mul(x2, x), x));
  v128_t t = tanhf_x4(inner);
  v128_t sech2 = wasm_f32x4_sub(vone, wasm_f32x4_mul(t, t));
  v128_t inner_grad = wasm_f32x4_mul(vc, FMA4(v3k, x2, vone));
  v128_t term1 = wasm_f32x4_mul(vhalf, wasm_f32x4_add(vone, t));
  v128_t term2 = wasm_f32x4_mul(wasm_f32x4_mul(vhalf, x), wasm_f32x4_mul(sech2, inner_grad));
  return wasm_f32x4_add(term1, term2);
}
#endif

static inline float dot_f32(
  const float *restrict a,
  const float *restrict b,
  int32_t n
) {
#ifdef __wasm_simd128__
  v128_t acc0 = wasm_f32x4_splat(0.0f);
  v128_t acc1 = wasm_f32x4_splat(0.0f);
  int32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 = FMA4(wasm_v128_load(a + i), wasm_v128_load(b + i), acc0);
    acc1 = FMA4(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4), acc1);
  }
  acc0 = wasm_f32x4_add(acc0, acc1);
  for (; i + 4 <= n; i += 4) {
    acc0 = FMA4(wasm_v128_load(a + i), wasm_v128_load(b + i), acc0);
  }
  float sum =
    wasm_f32x4_extract_lane(acc0, 0) +
    wasm_f32x4_extract_lane(acc0, 1) +
    wasm_f32x4_extract_lane(acc0, 2) +
    wasm_f32x4_extract_lane(acc0, 3);
  for (; i < n; i++) {
    sum += a[i] * b[i];
  }
  return sum;
#else
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int32_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  float sum = (s0 + s1) + (s2 + s3);
  for (; i < n; i++) {
    sum += a[i] * b[i];
  }
  return sum;
#endif
}

static inline void axpy_f32(
  float *restrict dst,
  const float *restrict src,
  float scale,
  int32_t n
) {
#ifdef __wasm_simd128__
  v128_t vs = wasm_f32x4_splat(scale);
  int32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    wasm_v128_store(dst + i, FMA4(vs, wasm_v128_load(src + i), wasm_v128_load(dst + i)));
    wasm_v128_store(dst + i + 4, FMA4(vs, wasm_v128_load(src + i + 4), wasm_v128_load(dst + i + 4)));
  }
  for (; i + 4 <= n; i += 4) {
    wasm_v128_store(dst + i, FMA4(vs, wasm_v128_load(src + i), wasm_v128_load(dst + i)));
  }
  for (; i < n; i++) {
    dst[i] += scale * src[i];
  }
#else
  for (int32_t i = 0; i < n; i++) {
    dst[i] += scale * src[i];
  }
#endif
}

// Cache-blocked and register-blocked GEMM: C[m, n] += A[m, k] @ B[k, n]
// When lower_a != 0, A[i, p] is known to be 0 for p > i (skips upper-triangle blocks)
static void gemm_nn_add_ex(
  const float *restrict a,
  int32_t lda,
  const float *restrict b,
  int32_t ldb,
  float *restrict c,
  int32_t ldc,
  int32_t m,
  int32_t k,
  int32_t n,
  int32_t lower_a
) {
  const int32_t BM = 32;
  const int32_t BK = 64;
  const int32_t BN = 64;

  for (int32_t i0 = 0; i0 < m; i0 += BM) {
    int32_t i_end = i0 + BM < m ? i0 + BM : m;
    int32_t k_limit = lower_a ? (i_end < k ? i_end : k) : k;
    for (int32_t p0 = 0; p0 < k_limit; p0 += BK) {
      int32_t p_end = p0 + BK < k_limit ? p0 + BK : k_limit;
      for (int32_t j0 = 0; j0 < n; j0 += BN) {
        int32_t j_end = j0 + BN < n ? j0 + BN : n;

        int32_t i = i0;
#ifdef __wasm_simd128__
        // 4x16 register-blocked WASM SIMD128 + FMA microkernel (16 accumulators -> saturates 4 FMA pipes!)
        for (; i + 4 <= i_end; i += 4) {
          const float *a0 = a + (i + 0) * lda;
          const float *a1 = a + (i + 1) * lda;
          const float *a2 = a + (i + 2) * lda;
          const float *a3 = a + (i + 3) * lda;
          float *c0 = c + (i + 0) * ldc;
          float *c1 = c + (i + 1) * ldc;
          float *c2 = c + (i + 2) * ldc;
          float *c3 = c + (i + 3) * ldc;

          int32_t j = j0;
          for (; j + 16 <= j_end; j += 16) {
            v128_t c00 = wasm_v128_load(c0 + j);
            v128_t c01 = wasm_v128_load(c0 + j + 4);
            v128_t c02 = wasm_v128_load(c0 + j + 8);
            v128_t c03 = wasm_v128_load(c0 + j + 12);

            v128_t c10 = wasm_v128_load(c1 + j);
            v128_t c11 = wasm_v128_load(c1 + j + 4);
            v128_t c12 = wasm_v128_load(c1 + j + 8);
            v128_t c13 = wasm_v128_load(c1 + j + 12);

            v128_t c20 = wasm_v128_load(c2 + j);
            v128_t c21 = wasm_v128_load(c2 + j + 4);
            v128_t c22 = wasm_v128_load(c2 + j + 8);
            v128_t c23 = wasm_v128_load(c2 + j + 12);

            v128_t c30 = wasm_v128_load(c3 + j);
            v128_t c31 = wasm_v128_load(c3 + j + 4);
            v128_t c32 = wasm_v128_load(c3 + j + 8);
            v128_t c33 = wasm_v128_load(c3 + j + 12);

            for (int32_t p = p0; p < p_end; p++) {
              const float *bp = b + p * ldb + j;
              v128_t b0 = wasm_v128_load(bp);
              v128_t b1 = wasm_v128_load(bp + 4);
              v128_t b2 = wasm_v128_load(bp + 8);
              v128_t b3 = wasm_v128_load(bp + 12);

              v128_t va0 = wasm_f32x4_splat(a0[p]);
              c00 = FMA4(va0, b0, c00); c01 = FMA4(va0, b1, c01);
              c02 = FMA4(va0, b2, c02); c03 = FMA4(va0, b3, c03);

              v128_t va1 = wasm_f32x4_splat(a1[p]);
              c10 = FMA4(va1, b0, c10); c11 = FMA4(va1, b1, c11);
              c12 = FMA4(va1, b2, c12); c13 = FMA4(va1, b3, c13);

              v128_t va2 = wasm_f32x4_splat(a2[p]);
              c20 = FMA4(va2, b0, c20); c21 = FMA4(va2, b1, c21);
              c22 = FMA4(va2, b2, c22); c23 = FMA4(va2, b3, c23);

              v128_t va3 = wasm_f32x4_splat(a3[p]);
              c30 = FMA4(va3, b0, c30); c31 = FMA4(va3, b1, c31);
              c32 = FMA4(va3, b2, c32); c33 = FMA4(va3, b3, c33);
            }

            wasm_v128_store(c0 + j, c00); wasm_v128_store(c0 + j + 4, c01);
            wasm_v128_store(c0 + j + 8, c02); wasm_v128_store(c0 + j + 12, c03);
            wasm_v128_store(c1 + j, c10); wasm_v128_store(c1 + j + 4, c11);
            wasm_v128_store(c1 + j + 8, c12); wasm_v128_store(c1 + j + 12, c13);
            wasm_v128_store(c2 + j, c20); wasm_v128_store(c2 + j + 4, c21);
            wasm_v128_store(c2 + j + 8, c22); wasm_v128_store(c2 + j + 12, c23);
            wasm_v128_store(c3 + j, c30); wasm_v128_store(c3 + j + 4, c31);
            wasm_v128_store(c3 + j + 8, c32); wasm_v128_store(c3 + j + 12, c33);
          }

          for (; j + 8 <= j_end; j += 8) {
            v128_t c00 = wasm_v128_load(c0 + j);
            v128_t c01 = wasm_v128_load(c0 + j + 4);
            v128_t c10 = wasm_v128_load(c1 + j);
            v128_t c11 = wasm_v128_load(c1 + j + 4);
            v128_t c20 = wasm_v128_load(c2 + j);
            v128_t c21 = wasm_v128_load(c2 + j + 4);
            v128_t c30 = wasm_v128_load(c3 + j);
            v128_t c31 = wasm_v128_load(c3 + j + 4);

            for (int32_t p = p0; p < p_end; p++) {
              const float *bp = b + p * ldb + j;
              v128_t b0 = wasm_v128_load(bp);
              v128_t b1 = wasm_v128_load(bp + 4);

              v128_t va0 = wasm_f32x4_splat(a0[p]);
              c00 = FMA4(va0, b0, c00);
              c01 = FMA4(va0, b1, c01);

              v128_t va1 = wasm_f32x4_splat(a1[p]);
              c10 = FMA4(va1, b0, c10);
              c11 = FMA4(va1, b1, c11);

              v128_t va2 = wasm_f32x4_splat(a2[p]);
              c20 = FMA4(va2, b0, c20);
              c21 = FMA4(va2, b1, c21);

              v128_t va3 = wasm_f32x4_splat(a3[p]);
              c30 = FMA4(va3, b0, c30);
              c31 = FMA4(va3, b1, c31);
            }

            wasm_v128_store(c0 + j, c00);
            wasm_v128_store(c0 + j + 4, c01);
            wasm_v128_store(c1 + j, c10);
            wasm_v128_store(c1 + j + 4, c11);
            wasm_v128_store(c2 + j, c20);
            wasm_v128_store(c2 + j + 4, c21);
            wasm_v128_store(c3 + j, c30);
            wasm_v128_store(c3 + j + 4, c31);
          }

          for (; j < j_end; j++) {
            float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
            for (int32_t p = p0; p < p_end; p++) {
              float bv = b[p * ldb + j];
              s0 += a0[p] * bv;
              s1 += a1[p] * bv;
              s2 += a2[p] * bv;
              s3 += a3[p] * bv;
            }
            c0[j] = s0;
            c1[j] = s1;
            c2[j] = s2;
            c3[j] = s3;
          }
        }
#else
        for (; i + 4 <= i_end; i += 4) {
          const float *a0 = a + (i + 0) * lda;
          const float *a1 = a + (i + 1) * lda;
          const float *a2 = a + (i + 2) * lda;
          const float *a3 = a + (i + 3) * lda;
          float *restrict c0 = c + (i + 0) * ldc;
          float *restrict c1 = c + (i + 1) * ldc;
          float *restrict c2 = c + (i + 2) * ldc;
          float *restrict c3 = c + (i + 3) * ldc;

          for (int32_t p = p0; p < p_end; p++) {
            const float *restrict bp = b + p * ldb;
            float av0 = a0[p], av1 = a1[p], av2 = a2[p], av3 = a3[p];
            for (int32_t j = j0; j < j_end; j++) {
              float bv = bp[j];
              c0[j] += av0 * bv;
              c1[j] += av1 * bv;
              c2[j] += av2 * bv;
              c3[j] += av3 * bv;
            }
          }
        }
#endif

        for (; i < i_end; i++) {
          const float *ai = a + i * lda;
          float *ci = c + i * ldc;
          for (int32_t p = p0; p < p_end; p++) {
            axpy_f32(ci + j0, b + p * ldb + j0, ai[p], j_end - j0);
          }
        }
      }
    }
  }
}

static inline void gemm_nn_add(
  const float *restrict a, int32_t lda,
  const float *restrict b, int32_t ldb,
  float *restrict c, int32_t ldc,
  int32_t m, int32_t k, int32_t n
) {
  gemm_nn_add_ex(a, lda, b, ldb, c, ldc, m, k, n, 0);
}

// Cache-blocked GEMM (NT): C[m, k] += A[m, n] @ B[k, n]^T
// When lower_c != 0, only blocks with i_end > p0 (lower triangle of C) are computed
static void gemm_nt_add_ex(
  const float *restrict a,
  int32_t lda,
  const float *restrict b,
  int32_t ldb,
  float *restrict c,
  int32_t ldc,
  int32_t m,
  int32_t k,
  int32_t n,
  int32_t lower_c
) {
  const int32_t BM = 32;
  const int32_t BK = 32;
  const int32_t BN = 64;
  float bt_pack[64 * 32];

  for (int32_t p0 = 0; p0 < k; p0 += BK) {
    int32_t p_end = p0 + BK < k ? p0 + BK : k;
    int32_t bp = p_end - p0;
    int32_t i_start = lower_c ? (p0 / BM) * BM : 0;

    for (int32_t j0 = 0; j0 < n; j0 += BN) {
      int32_t j_end = j0 + BN < n ? j0 + BN : n;
      int32_t bn = j_end - j0;

      for (int32_t pp = 0; pp < bp; pp++) {
        const float *b_row = b + (p0 + pp) * ldb + j0;
        for (int32_t jj = 0; jj < bn; jj++) {
          bt_pack[jj * bp + pp] = b_row[jj];
        }
      }

      for (int32_t i0 = i_start; i0 < m; i0 += BM) {
        int32_t i_end = i0 + BM < m ? i0 + BM : m;
        int32_t i = i0;

#ifdef __wasm_simd128__
        for (; i + 4 <= i_end; i += 4) {
          const float *a0 = a + (i + 0) * lda + j0;
          const float *a1 = a + (i + 1) * lda + j0;
          const float *a2 = a + (i + 2) * lda + j0;
          const float *a3 = a + (i + 3) * lda + j0;
          float *c0 = c + (i + 0) * ldc + p0;
          float *c1 = c + (i + 1) * ldc + p0;
          float *c2 = c + (i + 2) * ldc + p0;
          float *c3 = c + (i + 3) * ldc + p0;

          int32_t pp = 0;
          for (; pp + 16 <= bp; pp += 16) {
            v128_t c00 = wasm_v128_load(c0 + pp);
            v128_t c01 = wasm_v128_load(c0 + pp + 4);
            v128_t c02 = wasm_v128_load(c0 + pp + 8);
            v128_t c03 = wasm_v128_load(c0 + pp + 12);

            v128_t c10 = wasm_v128_load(c1 + pp);
            v128_t c11 = wasm_v128_load(c1 + pp + 4);
            v128_t c12 = wasm_v128_load(c1 + pp + 8);
            v128_t c13 = wasm_v128_load(c1 + pp + 12);

            v128_t c20 = wasm_v128_load(c2 + pp);
            v128_t c21 = wasm_v128_load(c2 + pp + 4);
            v128_t c22 = wasm_v128_load(c2 + pp + 8);
            v128_t c23 = wasm_v128_load(c2 + pp + 12);

            v128_t c30 = wasm_v128_load(c3 + pp);
            v128_t c31 = wasm_v128_load(c3 + pp + 4);
            v128_t c32 = wasm_v128_load(c3 + pp + 8);
            v128_t c33 = wasm_v128_load(c3 + pp + 12);

            for (int32_t jj = 0; jj < bn; jj++) {
              const float *bt = bt_pack + jj * bp + pp;
              v128_t b0 = wasm_v128_load(bt);
              v128_t b1 = wasm_v128_load(bt + 4);
              v128_t b2 = wasm_v128_load(bt + 8);
              v128_t b3 = wasm_v128_load(bt + 12);

              v128_t va0 = wasm_f32x4_splat(a0[jj]);
              c00 = FMA4(va0, b0, c00); c01 = FMA4(va0, b1, c01);
              c02 = FMA4(va0, b2, c02); c03 = FMA4(va0, b3, c03);

              v128_t va1 = wasm_f32x4_splat(a1[jj]);
              c10 = FMA4(va1, b0, c10); c11 = FMA4(va1, b1, c11);
              c12 = FMA4(va1, b2, c12); c13 = FMA4(va1, b3, c13);

              v128_t va2 = wasm_f32x4_splat(a2[jj]);
              c20 = FMA4(va2, b0, c20); c21 = FMA4(va2, b1, c21);
              c22 = FMA4(va2, b2, c22); c23 = FMA4(va2, b3, c23);

              v128_t va3 = wasm_f32x4_splat(a3[jj]);
              c30 = FMA4(va3, b0, c30); c31 = FMA4(va3, b1, c31);
              c32 = FMA4(va3, b2, c32); c33 = FMA4(va3, b3, c33);
            }

            wasm_v128_store(c0 + pp, c00); wasm_v128_store(c0 + pp + 4, c01);
            wasm_v128_store(c0 + pp + 8, c02); wasm_v128_store(c0 + pp + 12, c03);
            wasm_v128_store(c1 + pp, c10); wasm_v128_store(c1 + pp + 4, c11);
            wasm_v128_store(c1 + pp + 8, c12); wasm_v128_store(c1 + pp + 12, c13);
            wasm_v128_store(c2 + pp, c20); wasm_v128_store(c2 + pp + 4, c21);
            wasm_v128_store(c2 + pp + 8, c22); wasm_v128_store(c2 + pp + 12, c23);
            wasm_v128_store(c3 + pp, c30); wasm_v128_store(c3 + pp + 4, c31);
            wasm_v128_store(c3 + pp + 8, c32); wasm_v128_store(c3 + pp + 12, c33);
          }

          for (; pp + 8 <= bp; pp += 8) {
            v128_t c00 = wasm_v128_load(c0 + pp);
            v128_t c01 = wasm_v128_load(c0 + pp + 4);
            v128_t c10 = wasm_v128_load(c1 + pp);
            v128_t c11 = wasm_v128_load(c1 + pp + 4);
            v128_t c20 = wasm_v128_load(c2 + pp);
            v128_t c21 = wasm_v128_load(c2 + pp + 4);
            v128_t c30 = wasm_v128_load(c3 + pp);
            v128_t c31 = wasm_v128_load(c3 + pp + 4);

            for (int32_t jj = 0; jj < bn; jj++) {
              const float *bt = bt_pack + jj * bp + pp;
              v128_t b0 = wasm_v128_load(bt);
              v128_t b1 = wasm_v128_load(bt + 4);

              v128_t va0 = wasm_f32x4_splat(a0[jj]);
              c00 = FMA4(va0, b0, c00);
              c01 = FMA4(va0, b1, c01);

              v128_t va1 = wasm_f32x4_splat(a1[jj]);
              c10 = FMA4(va1, b0, c10);
              c11 = FMA4(va1, b1, c11);

              v128_t va2 = wasm_f32x4_splat(a2[jj]);
              c20 = FMA4(va2, b0, c20);
              c21 = FMA4(va2, b1, c21);

              v128_t va3 = wasm_f32x4_splat(a3[jj]);
              c30 = FMA4(va3, b0, c30);
              c31 = FMA4(va3, b1, c31);
            }

            wasm_v128_store(c0 + pp, c00);
            wasm_v128_store(c0 + pp + 4, c01);
            wasm_v128_store(c1 + pp, c10);
            wasm_v128_store(c1 + pp + 4, c11);
            wasm_v128_store(c2 + pp, c20);
            wasm_v128_store(c2 + pp + 4, c21);
            wasm_v128_store(c3 + pp, c30);
            wasm_v128_store(c3 + pp + 4, c31);
          }

          for (; pp < bp; pp++) {
            float s0 = c0[pp], s1 = c1[pp], s2 = c2[pp], s3 = c3[pp];
            for (int32_t jj = 0; jj < bn; jj++) {
              float bv = bt_pack[jj * bp + pp];
              s0 += a0[jj] * bv;
              s1 += a1[jj] * bv;
              s2 += a2[jj] * bv;
              s3 += a3[jj] * bv;
            }
            c0[pp] = s0;
            c1[pp] = s1;
            c2[pp] = s2;
            c3[pp] = s3;
          }
        }
#else
        for (; i + 4 <= i_end; i += 4) {
          const float *a0 = a + (i + 0) * lda + j0;
          const float *a1 = a + (i + 1) * lda + j0;
          const float *a2 = a + (i + 2) * lda + j0;
          const float *a3 = a + (i + 3) * lda + j0;
          float *restrict c0 = c + (i + 0) * ldc + p0;
          float *restrict c1 = c + (i + 1) * ldc + p0;
          float *restrict c2 = c + (i + 2) * ldc + p0;
          float *restrict c3 = c + (i + 3) * ldc + p0;

          for (int32_t jj = 0; jj < bn; jj++) {
            const float *restrict bt = bt_pack + jj * bp;
            float av0 = a0[jj], av1 = a1[jj], av2 = a2[jj], av3 = a3[jj];
            for (int32_t pp = 0; pp < bp; pp++) {
              float bv = bt[pp];
              c0[pp] += av0 * bv;
              c1[pp] += av1 * bv;
              c2[pp] += av2 * bv;
              c3[pp] += av3 * bv;
            }
          }
        }
#endif

        for (; i < i_end; i++) {
          const float *ai = a + i * lda + j0;
          float *ci = c + i * ldc + p0;
          for (int32_t jj = 0; jj < bn; jj++) {
            axpy_f32(ci, bt_pack + jj * bp, ai[jj], bp);
          }
        }
      }
    }
  }
}

static inline void gemm_nt_add(
  const float *restrict a, int32_t lda,
  const float *restrict b, int32_t ldb,
  float *restrict c, int32_t ldc,
  int32_t m, int32_t k, int32_t n
) {
  gemm_nt_add_ex(a, lda, b, ldb, c, ldc, m, k, n, 0);
}

// Cache-blocked GEMM (TN): C[k, n] += A[m, k]^T @ B[m, n]
// When lower_a != 0, A[i, p] is 0 for i < p (skips blocks where i_end <= p0)
static void gemm_tn_add_ex(
  const float *restrict a,
  int32_t lda,
  const float *restrict b,
  int32_t ldb,
  float *restrict c,
  int32_t ldc,
  int32_t k,
  int32_t m,
  int32_t n,
  int32_t lower_a
) {
  const int32_t BP = 32;
  const int32_t BM = 64;
  const int32_t BN = 64;

  for (int32_t p0 = 0; p0 < k; p0 += BP) {
    int32_t p_end = p0 + BP < k ? p0 + BP : k;
    int32_t i_start = lower_a ? (p0 / BM) * BM : 0;
    for (int32_t i0 = i_start; i0 < m; i0 += BM) {
      int32_t i_end = i0 + BM < m ? i0 + BM : m;
      for (int32_t j0 = 0; j0 < n; j0 += BN) {
        int32_t j_end = j0 + BN < n ? j0 + BN : n;

        int32_t p = p0;
#ifdef __wasm_simd128__
        for (; p + 4 <= p_end; p += 4) {
          float *c0 = c + (p + 0) * ldc;
          float *c1 = c + (p + 1) * ldc;
          float *c2 = c + (p + 2) * ldc;
          float *c3 = c + (p + 3) * ldc;

          int32_t j = j0;
          for (; j + 16 <= j_end; j += 16) {
            v128_t c00 = wasm_v128_load(c0 + j);
            v128_t c01 = wasm_v128_load(c0 + j + 4);
            v128_t c02 = wasm_v128_load(c0 + j + 8);
            v128_t c03 = wasm_v128_load(c0 + j + 12);

            v128_t c10 = wasm_v128_load(c1 + j);
            v128_t c11 = wasm_v128_load(c1 + j + 4);
            v128_t c12 = wasm_v128_load(c1 + j + 8);
            v128_t c13 = wasm_v128_load(c1 + j + 12);

            v128_t c20 = wasm_v128_load(c2 + j);
            v128_t c21 = wasm_v128_load(c2 + j + 4);
            v128_t c22 = wasm_v128_load(c2 + j + 8);
            v128_t c23 = wasm_v128_load(c2 + j + 12);

            v128_t c30 = wasm_v128_load(c3 + j);
            v128_t c31 = wasm_v128_load(c3 + j + 4);
            v128_t c32 = wasm_v128_load(c3 + j + 8);
            v128_t c33 = wasm_v128_load(c3 + j + 12);

            for (int32_t i = i0; i < i_end; i++) {
              const float *ai = a + i * lda + p;
              const float *bi = b + i * ldb + j;
              v128_t b0 = wasm_v128_load(bi);
              v128_t b1 = wasm_v128_load(bi + 4);
              v128_t b2 = wasm_v128_load(bi + 8);
              v128_t b3 = wasm_v128_load(bi + 12);

              v128_t va0 = wasm_f32x4_splat(ai[0]);
              c00 = FMA4(va0, b0, c00); c01 = FMA4(va0, b1, c01);
              c02 = FMA4(va0, b2, c02); c03 = FMA4(va0, b3, c03);

              v128_t va1 = wasm_f32x4_splat(ai[1]);
              c10 = FMA4(va1, b0, c10); c11 = FMA4(va1, b1, c11);
              c12 = FMA4(va1, b2, c12); c13 = FMA4(va1, b3, c13);

              v128_t va2 = wasm_f32x4_splat(ai[2]);
              c20 = FMA4(va2, b0, c20); c21 = FMA4(va2, b1, c21);
              c22 = FMA4(va2, b2, c22); c23 = FMA4(va2, b3, c23);

              v128_t va3 = wasm_f32x4_splat(ai[3]);
              c30 = FMA4(va3, b0, c30); c31 = FMA4(va3, b1, c31);
              c32 = FMA4(va3, b2, c32); c33 = FMA4(va3, b3, c33);
            }

            wasm_v128_store(c0 + j, c00); wasm_v128_store(c0 + j + 4, c01);
            wasm_v128_store(c0 + j + 8, c02); wasm_v128_store(c0 + j + 12, c03);
            wasm_v128_store(c1 + j, c10); wasm_v128_store(c1 + j + 4, c11);
            wasm_v128_store(c1 + j + 8, c12); wasm_v128_store(c1 + j + 12, c13);
            wasm_v128_store(c2 + j, c20); wasm_v128_store(c2 + j + 4, c21);
            wasm_v128_store(c2 + j + 8, c22); wasm_v128_store(c2 + j + 12, c23);
            wasm_v128_store(c3 + j, c30); wasm_v128_store(c3 + j + 4, c31);
            wasm_v128_store(c3 + j + 8, c32); wasm_v128_store(c3 + j + 12, c33);
          }

          for (; j + 8 <= j_end; j += 8) {
            v128_t c00 = wasm_v128_load(c0 + j);
            v128_t c01 = wasm_v128_load(c0 + j + 4);
            v128_t c10 = wasm_v128_load(c1 + j);
            v128_t c11 = wasm_v128_load(c1 + j + 4);
            v128_t c20 = wasm_v128_load(c2 + j);
            v128_t c21 = wasm_v128_load(c2 + j + 4);
            v128_t c30 = wasm_v128_load(c3 + j);
            v128_t c31 = wasm_v128_load(c3 + j + 4);

            for (int32_t i = i0; i < i_end; i++) {
              const float *ai = a + i * lda + p;
              const float *bi = b + i * ldb + j;
              v128_t b0 = wasm_v128_load(bi);
              v128_t b1 = wasm_v128_load(bi + 4);

              v128_t va0 = wasm_f32x4_splat(ai[0]);
              c00 = FMA4(va0, b0, c00);
              c01 = FMA4(va0, b1, c01);

              v128_t va1 = wasm_f32x4_splat(ai[1]);
              c10 = FMA4(va1, b0, c10);
              c11 = FMA4(va1, b1, c11);

              v128_t va2 = wasm_f32x4_splat(ai[2]);
              c20 = FMA4(va2, b0, c20);
              c21 = FMA4(va2, b1, c21);

              v128_t va3 = wasm_f32x4_splat(ai[3]);
              c30 = FMA4(va3, b0, c30);
              c31 = FMA4(va3, b1, c31);
            }

            wasm_v128_store(c0 + j, c00);
            wasm_v128_store(c0 + j + 4, c01);
            wasm_v128_store(c1 + j, c10);
            wasm_v128_store(c1 + j + 4, c11);
            wasm_v128_store(c2 + j, c20);
            wasm_v128_store(c2 + j + 4, c21);
            wasm_v128_store(c3 + j, c30);
            wasm_v128_store(c3 + j + 4, c31);
          }

          for (; j < j_end; j++) {
            float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
            for (int32_t i = i0; i < i_end; i++) {
              const float *ai = a + i * lda + p;
              float bv = b[i * ldb + j];
              s0 += ai[0] * bv;
              s1 += ai[1] * bv;
              s2 += ai[2] * bv;
              s3 += ai[3] * bv;
            }
            c0[j] = s0;
            c1[j] = s1;
            c2[j] = s2;
            c3[j] = s3;
          }
        }
#else
        for (; p + 4 <= p_end; p += 4) {
          float *restrict c0 = c + (p + 0) * ldc;
          float *restrict c1 = c + (p + 1) * ldc;
          float *restrict c2 = c + (p + 2) * ldc;
          float *restrict c3 = c + (p + 3) * ldc;

          for (int32_t i = i0; i < i_end; i++) {
            const float *ai = a + i * lda + p;
            const float *restrict bi = b + i * ldb;
            float av0 = ai[0], av1 = ai[1], av2 = ai[2], av3 = ai[3];
            for (int32_t j = j0; j < j_end; j++) {
              float bv = bi[j];
              c0[j] += av0 * bv;
              c1[j] += av1 * bv;
              c2[j] += av2 * bv;
              c3[j] += av3 * bv;
            }
          }
        }
#endif

        for (; p < p_end; p++) {
          float *cp = c + p * ldc;
          for (int32_t i = i0; i < i_end; i++) {
            axpy_f32(cp + j0, b + i * ldb + j0, a[i * lda + p], j_end - j0);
          }
        }
      }
    }
  }
}

static inline void gemm_tn_add(
  const float *restrict a, int32_t lda,
  const float *restrict b, int32_t ldb,
  float *restrict c, int32_t ldc,
  int32_t k, int32_t m, int32_t n
) {
  gemm_tn_add_ex(a, lda, b, ldb, c, ldc, k, m, n, 0);
}

void matmul_f32(
  const float *a,
  const float *b,
  float *out,
  int32_t m,
  int32_t k,
  int32_t n
) {
  gemm_nn_add(a, k, b, n, out, n, m, k, n);
}

void matmul_backward_f32(
  const float *a,
  const float *b,
  const float *out_grad,
  float *a_grad,
  float *b_grad,
  int32_t m,
  int32_t k,
  int32_t n,
  int32_t need_a_grad,
  int32_t need_b_grad
) {
  if (need_a_grad) {
    gemm_nt_add(out_grad, n, b, n, a_grad, k, m, k, n);
  }
  if (need_b_grad) {
    gemm_tn_add(a, k, out_grad, n, b_grad, n, k, m, n);
  }
}

void layernorm_f32(
  const float *restrict a,
  const float *restrict gamma,
  const float *restrict beta,
  float *restrict out,
  int32_t rows,
  int32_t axis_size,
  float eps,
  int32_t use_gamma,
  int32_t use_beta
) {
  float inv_axis = 1.0f / (float)axis_size;
  for (int32_t row = 0; row < rows; row++) {
    const float *x = a + row * axis_size;
    float *o = out + row * axis_size;

    float mean = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      mean += x[j];
    }
    mean *= inv_axis;

    float var = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      float diff = x[j] - mean;
      var += diff * diff;
    }
    var *= inv_axis;
    float inv_std = 1.0f / sqrtf(var + eps);

    if (use_gamma && use_beta) {
      for (int32_t j = 0; j < axis_size; j++) {
        o[j] = (x[j] - mean) * inv_std * gamma[j] + beta[j];
      }
    } else if (use_gamma) {
      for (int32_t j = 0; j < axis_size; j++) {
        o[j] = (x[j] - mean) * inv_std * gamma[j];
      }
    } else if (use_beta) {
      for (int32_t j = 0; j < axis_size; j++) {
        o[j] = (x[j] - mean) * inv_std + beta[j];
      }
    } else {
      for (int32_t j = 0; j < axis_size; j++) {
        o[j] = (x[j] - mean) * inv_std;
      }
    }
  }
}

void layernorm_backward_f32(
  const float *restrict a,
  const float *restrict gamma,
  const float *restrict out_grad,
  float *restrict in_grad,
  float *restrict gamma_grad,
  float *restrict beta_grad,
  int32_t rows,
  int32_t axis_size,
  float eps,
  int32_t use_gamma,
  int32_t use_beta,
  int32_t need_in_grad,
  int32_t need_gamma_grad,
  int32_t need_beta_grad
) {
  (void)use_beta;
  float inv_axis = 1.0f / (float)axis_size;
  float y_stack[2048];
  int32_t use_stack = axis_size <= 2048;

  for (int32_t row = 0; row < rows; row++) {
    const float *x = a + row * axis_size;
    const float *og = out_grad + row * axis_size;

    float mean = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      mean += x[j];
    }
    mean *= inv_axis;

    float var = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      float diff = x[j] - mean;
      var += diff * diff;
    }
    var *= inv_axis;
    float inv_std = 1.0f / sqrtf(var + eps);

    float sum_dy = 0.0f;
    float sum_dy_y = 0.0f;
    if (use_stack) {
      for (int32_t j = 0; j < axis_size; j++) {
        float y = (x[j] - mean) * inv_std;
        y_stack[j] = y;
        float dy = og[j];
        float dy_gamma = use_gamma ? dy * gamma[j] : dy;
        sum_dy += dy_gamma;
        sum_dy_y += dy_gamma * y;
      }
      if (need_gamma_grad) {
        for (int32_t j = 0; j < axis_size; j++) {
          gamma_grad[j] += og[j] * y_stack[j];
        }
      }
      if (need_beta_grad) {
        for (int32_t j = 0; j < axis_size; j++) {
          beta_grad[j] += og[j];
        }
      }
      if (need_in_grad) {
        float *ig = in_grad + row * axis_size;
        float scale = inv_std * inv_axis;
        float n_f = (float)axis_size;
        if (use_gamma) {
          for (int32_t j = 0; j < axis_size; j++) {
            float dy_gamma = og[j] * gamma[j];
            ig[j] += scale * (n_f * dy_gamma - sum_dy - y_stack[j] * sum_dy_y);
          }
        } else {
          for (int32_t j = 0; j < axis_size; j++) {
            ig[j] += scale * (n_f * og[j] - sum_dy - y_stack[j] * sum_dy_y);
          }
        }
      }
    } else {
      for (int32_t j = 0; j < axis_size; j++) {
        float dy = og[j];
        float y = (x[j] - mean) * inv_std;
        float dy_gamma = use_gamma ? dy * gamma[j] : dy;
        sum_dy += dy_gamma;
        sum_dy_y += dy_gamma * y;
        if (need_gamma_grad) gamma_grad[j] += dy * y;
        if (need_beta_grad) beta_grad[j] += dy;
      }
      if (need_in_grad) {
        float *ig = in_grad + row * axis_size;
        float scale = inv_std * inv_axis;
        float n_f = (float)axis_size;
        for (int32_t j = 0; j < axis_size; j++) {
          float dy = og[j];
          float y = (x[j] - mean) * inv_std;
          float dy_gamma = use_gamma ? dy * gamma[j] : dy;
          ig[j] += scale * (n_f * dy_gamma - sum_dy - y * sum_dy_y);
        }
      }
    }
  }
}

void cross_entropy_f32(
  const float *restrict logits,
  const float *restrict targets,
  int32_t rows,
  int32_t cols,
  float *restrict out_loss
) {
  float loss = 0.0f;
  for (int32_t row = 0; row < rows; row++) {
    const float *row_logits = logits + row * cols;
    float max_val = -INFINITY;
#ifdef __wasm_simd128__
    v128_t vmax = wasm_f32x4_splat(-INFINITY);
    int32_t j = 0;
    for (; j + 4 <= cols; j += 4) {
      vmax = wasm_f32x4_max(vmax, wasm_v128_load(row_logits + j));
    }
    float m0 = wasm_f32x4_extract_lane(vmax, 0);
    float m1 = wasm_f32x4_extract_lane(vmax, 1);
    float m2 = wasm_f32x4_extract_lane(vmax, 2);
    float m3 = wasm_f32x4_extract_lane(vmax, 3);
    max_val = m0 > m1 ? m0 : m1;
    if (m2 > max_val) max_val = m2;
    if (m3 > max_val) max_val = m3;
    for (; j < cols; j++) {
      if (row_logits[j] > max_val) max_val = row_logits[j];
    }

    v128_t vsum = wasm_f32x4_splat(0.0f);
    v128_t vm = wasm_f32x4_splat(max_val);
    j = 0;
    for (; j + 4 <= cols; j += 4) {
      vsum = wasm_f32x4_add(vsum, expf_x4(wasm_f32x4_sub(wasm_v128_load(row_logits + j), vm)));
    }
    float sum =
      wasm_f32x4_extract_lane(vsum, 0) +
      wasm_f32x4_extract_lane(vsum, 1) +
      wasm_f32x4_extract_lane(vsum, 2) +
      wasm_f32x4_extract_lane(vsum, 3);
    for (; j < cols; j++) {
      sum += expf(row_logits[j] - max_val);
    }
#else
    for (int32_t j = 0; j < cols; j++) {
      float val = row_logits[j];
      if (val > max_val) max_val = val;
    }
    float sum = 0.0f;
    for (int32_t j = 0; j < cols; j++) {
      sum += expf(row_logits[j] - max_val);
    }
#endif
    float log_sum = logf(sum) + max_val;
    int32_t target = (int32_t)targets[row];
    loss += log_sum - row_logits[target];
  }
  *out_loss = loss / (float)rows;
}

void cross_entropy_backward_f32(
  const float *restrict logits,
  const float *restrict targets,
  float *restrict logits_grad,
  int32_t rows,
  int32_t cols,
  float upstream
) {
  if (upstream == 0.0f) {
    return;
  }
  float scale = upstream / (float)rows;
  for (int32_t row = 0; row < rows; row++) {
    const float *row_logits = logits + row * cols;
    float *row_grad = logits_grad + row * cols;

    float max_val = -INFINITY;
    int32_t grad_is_zero = 1;
    for (int32_t j = 0; j < cols; j++) {
      float val = row_logits[j];
      if (val > max_val) max_val = val;
      if (row_grad[j] != 0.0f) grad_is_zero = 0;
    }

    int32_t target = (int32_t)targets[row];
    if (grad_is_zero) {
      float sum = 0.0f;
#ifdef __wasm_simd128__
      v128_t vm = wasm_f32x4_splat(max_val);
      v128_t vsum = wasm_f32x4_splat(0.0f);
      int32_t j = 0;
      for (; j + 4 <= cols; j += 4) {
        v128_t e = expf_x4(wasm_f32x4_sub(wasm_v128_load(row_logits + j), vm));
        wasm_v128_store(row_grad + j, e);
        vsum = wasm_f32x4_add(vsum, e);
      }
      sum =
        wasm_f32x4_extract_lane(vsum, 0) +
        wasm_f32x4_extract_lane(vsum, 1) +
        wasm_f32x4_extract_lane(vsum, 2) +
        wasm_f32x4_extract_lane(vsum, 3);
      for (; j < cols; j++) {
        float e = expf(row_logits[j] - max_val);
        row_grad[j] = e;
        sum += e;
      }
      float factor = scale / sum;
      v128_t vf = wasm_f32x4_splat(factor);
      j = 0;
      for (; j + 4 <= cols; j += 4) {
        wasm_v128_store(row_grad + j, wasm_f32x4_mul(wasm_v128_load(row_grad + j), vf));
      }
      for (; j < cols; j++) {
        row_grad[j] *= factor;
      }
#else
      for (int32_t j = 0; j < cols; j++) {
        float e = expf(row_logits[j] - max_val);
        row_grad[j] = e;
        sum += e;
      }
      float factor = scale / sum;
      for (int32_t j = 0; j < cols; j++) {
        row_grad[j] *= factor;
      }
#endif
      row_grad[target] -= scale;
    } else {
      float sum = 0.0f;
      for (int32_t j = 0; j < cols; j++) {
        sum += expf(row_logits[j] - max_val);
      }
      float factor = scale / sum;
      for (int32_t j = 0; j < cols; j++) {
        row_grad[j] += expf(row_logits[j] - max_val) * factor;
      }
      row_grad[target] -= scale;
    }
  }
}

static inline float gelu_f32(float x) {
  float x2 = x * x;
  float x3 = x2 * x;
  float inner = GELU_SQRT_2_OVER_PI * (x + 0.044715f * x3);
  return 0.5f * x * (1.0f + tanhf(inner));
}

static inline float gelu_grad_f32(float x) {
  float x2 = x * x;
  float x3 = x2 * x;
  float inner = GELU_SQRT_2_OVER_PI * (x + 0.044715f * x3);
  float t = tanhf(inner);
  float sech2 = 1.0f - t * t;
  float inner_grad = GELU_SQRT_2_OVER_PI * (1.0f + 3.0f * 0.044715f * x2);
  return 0.5f * (1.0f + t) + 0.5f * x * sech2 * inner_grad;
}

void matmul_bias_act_f32(
  const float *restrict a,
  const float *restrict b,
  const float *restrict bias,
  float *restrict out,
  float *restrict pre_out,
  int32_t m,
  int32_t k,
  int32_t n,
  int32_t activation,
  uint32_t dropout_seed,
  float dropout_p
) {
  size_t row_bytes = (size_t)n * sizeof(float);
  for (int32_t i = 0; i < m; i++) {
    memcpy(out + i * n, bias, row_bytes);
  }

  gemm_nn_add(a, k, b, n, out, n, m, k, n);

  int32_t total = m * n;
  if (pre_out != NULL && activation != 0) {
    memcpy(pre_out, out, (size_t)total * sizeof(float));
  }

  if (activation == 1) {
#ifdef __wasm_simd128__
    v128_t zero = wasm_f32x4_splat(0.0f);
    int32_t i = 0;
    for (; i + 4 <= total; i += 4) {
      wasm_v128_store(out + i, wasm_f32x4_max(wasm_v128_load(out + i), zero));
    }
    for (; i < total; i++) {
      if (out[i] < 0.0f) out[i] = 0.0f;
    }
#else
    for (int32_t i = 0; i < total; i++) {
      if (out[i] < 0.0f) out[i] = 0.0f;
    }
#endif
  } else if (activation == 2) {
#ifdef __wasm_simd128__
    int32_t i = 0;
    for (; i + 4 <= total; i += 4) {
      wasm_v128_store(out + i, gelu_x4(wasm_v128_load(out + i)));
    }
    for (; i < total; i++) {
      out[i] = gelu_f32(out[i]);
    }
#else
    for (int32_t i = 0; i < total; i++) {
      out[i] = gelu_f32(out[i]);
    }
#endif
  }

  if (dropout_p > 0.0f) {
    float keep_prob = 1.0f - dropout_p;
    float scale = 1.0f / keep_prob;
    uint32_t threshold = (uint32_t)((double)keep_prob * 4294967296.0);
    uint32_t rng = dropout_seed ? dropout_seed : 0x6d2b79f5u;
    for (int32_t i = 0; i < total; i++) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      out[i] = rng < threshold ? out[i] * scale : 0.0f;
    }
  }
}

static void sum_rows_into_bias_grad(
  const float *restrict dz,
  float *restrict bias_grad,
  int32_t m,
  int32_t n
) {
  for (int32_t i = 0; i < m; i++) {
    const float *row = dz + i * n;
#ifdef __wasm_simd128__
    int32_t j = 0;
    for (; j + 4 <= n; j += 4) {
      wasm_v128_store(
        bias_grad + j,
        wasm_f32x4_add(wasm_v128_load(bias_grad + j), wasm_v128_load(row + j))
      );
    }
    for (; j < n; j++) {
      bias_grad[j] += row[j];
    }
#else
    for (int32_t j = 0; j < n; j++) {
      bias_grad[j] += row[j];
    }
#endif
  }
}

void matmul_bias_act_backward_f32(
  const float *restrict a,
  const float *restrict b,
  const float *restrict bias,
  const float *restrict pre,
  const float *restrict out_grad,
  float *restrict a_grad,
  float *restrict b_grad,
  float *restrict bias_grad,
  float *restrict dz_scratch,
  int32_t m,
  int32_t k,
  int32_t n,
  int32_t activation,
  int32_t need_a_grad,
  int32_t need_b_grad,
  int32_t need_bias_grad,
  uint32_t dropout_seed,
  float dropout_p
) {
  // Fast path 1: no activation & no dropout -> zero forward recomputation
  if (activation == 0 && dropout_p <= 0.0f) {
    if (need_bias_grad) {
      sum_rows_into_bias_grad(out_grad, bias_grad, m, n);
    }
    if (need_a_grad) {
      gemm_nt_add(out_grad, n, b, n, a_grad, k, m, k, n);
    }
    if (need_b_grad) {
      gemm_tn_add(a, k, out_grad, n, b_grad, n, k, m, n);
    }
    return;
  }

  // Fast path 2: saved pre-activation (or activation == 0 with dropout) + scratch dZ
  if (dz_scratch != NULL && (activation == 0 || pre != NULL)) {
    int32_t total = m * n;
    if (activation == 0) {
      memcpy(dz_scratch, out_grad, (size_t)total * sizeof(float));
    } else if (activation == 1) {
      for (int32_t idx = 0; idx < total; idx++) {
        dz_scratch[idx] = pre[idx] > 0.0f ? out_grad[idx] : 0.0f;
      }
    } else if (activation == 2) {
#ifdef __wasm_simd128__
      int32_t idx = 0;
      for (; idx + 4 <= total; idx += 4) {
        v128_t g = gelu_grad_x4(wasm_v128_load(pre + idx));
        wasm_v128_store(dz_scratch + idx, wasm_f32x4_mul(wasm_v128_load(out_grad + idx), g));
      }
      for (; idx < total; idx++) {
        dz_scratch[idx] = out_grad[idx] * gelu_grad_f32(pre[idx]);
      }
#else
      for (int32_t idx = 0; idx < total; idx++) {
        dz_scratch[idx] = out_grad[idx] * gelu_grad_f32(pre[idx]);
      }
#endif
    }
    if (dropout_p > 0.0f) {
      float keep_prob = 1.0f - dropout_p;
      float scale = 1.0f / keep_prob;
      uint32_t threshold = (uint32_t)((double)keep_prob * 4294967296.0);
      uint32_t rng = dropout_seed ? dropout_seed : 0x6d2b79f5u;
      for (int32_t idx = 0; idx < total; idx++) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        dz_scratch[idx] = rng < threshold ? dz_scratch[idx] * scale : 0.0f;
      }
    }
    if (need_bias_grad) {
      sum_rows_into_bias_grad(dz_scratch, bias_grad, m, n);
    }
    if (need_a_grad) {
      gemm_nt_add(dz_scratch, n, b, n, a_grad, k, m, k, n);
    }
    if (need_b_grad) {
      gemm_tn_add(a, k, dz_scratch, n, b_grad, n, k, m, n);
    }
    return;
  }

  // Fallback tiled path when pre == NULL or dz_scratch == NULL
  const int32_t TILE_M = 16;
  const int32_t TILE_N = 64;
  float dz[16 * 64];

  for (int32_t i0 = 0; i0 < m; i0 += TILE_M) {
    int32_t bm = i0 + TILE_M < m ? TILE_M : m - i0;
    for (int32_t j0 = 0; j0 < n; j0 += TILE_N) {
      int32_t bn = j0 + TILE_N < n ? TILE_N : n - j0;

      size_t tile_row_bytes = (size_t)bn * sizeof(float);
      for (int32_t ii = 0; ii < bm; ii++) {
        memcpy(dz + ii * bn, bias + j0, tile_row_bytes);
      }
      gemm_nn_add(a + i0 * k, k, b + j0, n, dz, bn, bm, k, bn);

      if (activation == 1) {
        for (int32_t ii = 0; ii < bm; ii++) {
          float *dz_row = dz + ii * bn;
          const float *og_row = out_grad + (i0 + ii) * n + j0;
          for (int32_t jj = 0; jj < bn; jj++) {
            dz_row[jj] = dz_row[jj] > 0.0f ? og_row[jj] : 0.0f;
          }
        }
      } else if (activation == 2) {
        for (int32_t ii = 0; ii < bm; ii++) {
          float *dz_row = dz + ii * bn;
          const float *og_row = out_grad + (i0 + ii) * n + j0;
#ifdef __wasm_simd128__
          int32_t jj = 0;
          for (; jj + 4 <= bn; jj += 4) {
            v128_t g = gelu_grad_x4(wasm_v128_load(dz_row + jj));
            wasm_v128_store(dz_row + jj, wasm_f32x4_mul(wasm_v128_load(og_row + jj), g));
          }
          for (; jj < bn; jj++) {
            dz_row[jj] = og_row[jj] * gelu_grad_f32(dz_row[jj]);
          }
#else
          for (int32_t jj = 0; jj < bn; jj++) {
            dz_row[jj] = og_row[jj] * gelu_grad_f32(dz_row[jj]);
          }
#endif
        }
      }

      if (need_bias_grad) {
        sum_rows_into_bias_grad(dz, bias_grad + j0, bm, bn);
      }
      if (need_a_grad) {
        gemm_nt_add(dz, bn, b + j0, n, a_grad + i0 * k, k, bm, k, bn);
      }
      if (need_b_grad) {
        gemm_tn_add(a + i0 * k, k, dz, bn, b_grad + j0, n, k, bm, bn);
      }
    }
  }
}

static inline float softmax_exp_row(float *scores, int32_t len, float max_val) {
  float sum = 0.0f;
#ifdef __wasm_simd128__
  v128_t vm = wasm_f32x4_splat(max_val);
  v128_t vsum = wasm_f32x4_splat(0.0f);
  int32_t j = 0;
  for (; j + 4 <= len; j += 4) {
    v128_t e = expf_x4(wasm_f32x4_sub(wasm_v128_load(scores + j), vm));
    wasm_v128_store(scores + j, e);
    vsum = wasm_f32x4_add(vsum, e);
  }
  sum =
    wasm_f32x4_extract_lane(vsum, 0) +
    wasm_f32x4_extract_lane(vsum, 1) +
    wasm_f32x4_extract_lane(vsum, 2) +
    wasm_f32x4_extract_lane(vsum, 3);
  for (; j < len; j++) {
    float e = expf(scores[j] - max_val);
    scores[j] = e;
    sum += e;
  }
#else
  for (int32_t j = 0; j < len; j++) {
    float e = expf(scores[j] - max_val);
    scores[j] = e;
    sum += e;
  }
#endif
  return sum;
}

void attention_fwd_f32(
  const float *restrict q,
  const float *restrict k,
  const float *restrict v,
  const float *restrict mask,
  float *restrict out,
  float *restrict scratch,
  int32_t batch,
  int32_t tokens,
  int32_t heads,
  int32_t head_dim,
  int32_t use_mask,
  uint32_t dropout_seed,
  float dropout_p
) {
  float inv_sqrt = 1.0f / sqrtf((float)head_dim);
  int32_t token_stride = heads * head_dim;
  int32_t use_seeded_dropout = (!use_mask && dropout_p > 0.0f);
  float keep_prob = 1.0f - dropout_p;
  float drop_scale = use_seeded_dropout ? (1.0f / keep_prob) : 1.0f;
  uint32_t drop_threshold = use_seeded_dropout
    ? (uint32_t)((double)keep_prob * 4294967296.0)
    : 0u;
  int32_t hd_size = tokens * head_dim;

  // Fast packed-head GEMM path when scratch is provided:
  // scratch layout: qh[T,D], kh[T,D], vh[T,D], oh[T,D], scores[T,T]
  if (scratch != NULL) {
    float *qh = scratch;
    float *kh = qh + hd_size;
    float *vh = kh + hd_size;
    float *oh = vh + hd_size;
    float *scores = oh + hd_size;
    size_t row_bytes = (size_t)head_dim * sizeof(float);

    for (int32_t b = 0; b < batch; b++) {
      int32_t b_base = b * tokens * token_stride;
      for (int32_t h = 0; h < heads; h++) {
        int32_t bh_base = b_base + h * head_dim;
        int32_t mask_bh_base = (b * heads + h) * tokens * tokens;

        // Pack Q, K, V for this head into contiguous L1-resident [T, D] buffers
        for (int32_t t = 0; t < tokens; t++) {
          int32_t src_off = bh_base + t * token_stride;
          int32_t dst_off = t * head_dim;
          memcpy(qh + dst_off, q + src_off, row_bytes);
          memcpy(kh + dst_off, k + src_off, row_bytes);
          memcpy(vh + dst_off, v + src_off, row_bytes);
        }

        // 1. S = Q @ K^T (lower-triangle blocks only -> ~2x fewer FLOPs!)
        memset(scores, 0, (size_t)(tokens * tokens) * sizeof(float));
        gemm_nt_add_ex(qh, head_dim, kh, head_dim, scores, tokens, tokens, tokens, head_dim, 1);

        // 2. Causal masked softmax + optional dropout in place on scores[T, T]
        for (int32_t i = 0; i < tokens; i++) {
          float *srow = scores + i * tokens;
          int32_t len = i + 1;
          float max_val = -INFINITY;
          for (int32_t j = 0; j < len; j++) {
            float sv = srow[j] * inv_sqrt;
            srow[j] = sv;
            if (sv > max_val) max_val = sv;
          }
          float sum = softmax_exp_row(srow, len, max_val);
          float inv_sum = 1.0f / sum;
          int32_t mask_row = mask_bh_base + i * tokens;
          if (use_mask) {
            const float *mi = mask + mask_row;
            for (int32_t j = 0; j < len; j++) {
              srow[j] = srow[j] * inv_sum * mi[j];
            }
          } else if (use_seeded_dropout) {
            for (int32_t j = 0; j < len; j++) {
              float mv = dropout_mask_val(
                dropout_seed,
                (uint32_t)(mask_row + j),
                drop_threshold,
                drop_scale
              );
              srow[j] = srow[j] * inv_sum * mv;
            }
          } else {
#ifdef __wasm_simd128__
            v128_t vis = wasm_f32x4_splat(inv_sum);
            int32_t j = 0;
            for (; j + 4 <= len; j += 4) {
              wasm_v128_store(srow + j, wasm_f32x4_mul(wasm_v128_load(srow + j), vis));
            }
            for (; j < len; j++) {
              srow[j] *= inv_sum;
            }
#else
            for (int32_t j = 0; j < len; j++) {
              srow[j] *= inv_sum;
            }
#endif
          }
          // Zero upper triangle within the diagonal block so lower-block GEMM P @ V is exact
          int32_t zero_end = ((i / 32) + 1) * 32;
          if (zero_end > tokens) zero_end = tokens;
          if (len < zero_end) {
            memset(srow + len, 0, (size_t)(zero_end - len) * sizeof(float));
          }
        }

        // 3. O = P @ V (skipping upper-triangle zero blocks -> ~2x fewer FLOPs!)
        memset(oh, 0, (size_t)hd_size * sizeof(float));
        gemm_nn_add_ex(scores, tokens, vh, head_dim, oh, head_dim, tokens, tokens, head_dim, 1);

        // Unpack O back to [B, T, H, D]
        for (int32_t t = 0; t < tokens; t++) {
          memcpy(out + bh_base + t * token_stride, oh + t * head_dim, row_bytes);
        }
      }
    }
    return;
  }

  float scores[1024];

  for (int32_t b = 0; b < batch; b++) {
    int32_t b_base = b * tokens * token_stride;
    for (int32_t h = 0; h < heads; h++) {
      int32_t bh_base = b_base + h * head_dim;
      int32_t mask_bh_base = (b * heads + h) * tokens * tokens;

      if (tokens <= 1024) {
        for (int32_t i = 0; i < tokens; i++) {
          const float *qi = q + bh_base + i * token_stride;
          float *oi = out + bh_base + i * token_stride;
          int32_t mask_row = mask_bh_base + i * tokens;
          const float *mi = use_mask ? (mask + mask_row) : NULL;

          float max_val = -INFINITY;
          for (int32_t j = 0; j <= i; j++) {
            const float *kj = k + bh_base + j * token_stride;
            float s = dot_f32(qi, kj, head_dim) * inv_sqrt;
            scores[j] = s;
            if (s > max_val) max_val = s;
          }

          float sum = softmax_exp_row(scores, i + 1, max_val);
          float inv_sum = 1.0f / sum;

          memset(oi, 0, (size_t)head_dim * sizeof(float));
          if (use_mask) {
            for (int32_t j = 0; j <= i; j++) {
              float w = scores[j] * inv_sum * mi[j];
              if (w != 0.0f) {
                axpy_f32(oi, v + bh_base + j * token_stride, w, head_dim);
              }
            }
          } else if (use_seeded_dropout) {
            for (int32_t j = 0; j <= i; j++) {
              float mval = dropout_mask_val(
                dropout_seed,
                (uint32_t)(mask_row + j),
                drop_threshold,
                drop_scale
              );
              if (mval != 0.0f) {
                axpy_f32(oi, v + bh_base + j * token_stride, scores[j] * inv_sum * mval, head_dim);
              }
            }
          } else {
            for (int32_t j = 0; j <= i; j++) {
              axpy_f32(oi, v + bh_base + j * token_stride, scores[j] * inv_sum, head_dim);
            }
          }
        }
      } else {
        for (int32_t i = 0; i < tokens; i++) {
          const float *qi = q + bh_base + i * token_stride;
          float *oi = out + bh_base + i * token_stride;
          int32_t mask_row = mask_bh_base + i * tokens;
          const float *mi = use_mask ? (mask + mask_row) : NULL;
          memset(oi, 0, (size_t)head_dim * sizeof(float));

          float max_val = -INFINITY;
          float sum = 0.0f;
          for (int32_t j = 0; j <= i; j++) {
            const float *kj = k + bh_base + j * token_stride;
            const float *vj = v + bh_base + j * token_stride;
            float s = dot_f32(qi, kj, head_dim) * inv_sqrt;
            float mval = use_mask
              ? mi[j]
              : (use_seeded_dropout
                  ? dropout_mask_val(dropout_seed, (uint32_t)(mask_row + j), drop_threshold, drop_scale)
                  : 1.0f);
            if (s > max_val) {
              float rescale = sum > 0.0f ? expf(max_val - s) : 0.0f;
              for (int32_t d = 0; d < head_dim; d++) {
                oi[d] *= rescale;
              }
              sum = sum * rescale + 1.0f;
              max_val = s;
              if (mval != 0.0f) {
                axpy_f32(oi, vj, mval, head_dim);
              }
            } else {
              float e = expf(s - max_val);
              sum += e;
              float w = e * mval;
              if (w != 0.0f) {
                axpy_f32(oi, vj, w, head_dim);
              }
            }
          }
          float inv_sum = 1.0f / sum;
          for (int32_t d = 0; d < head_dim; d++) {
            oi[d] *= inv_sum;
          }
        }
      }
    }
  }
}

void attention_bwd_f32(
  const float *restrict q,
  const float *restrict k,
  const float *restrict v,
  const float *restrict mask,
  const float *restrict out_grad,
  float *restrict q_grad,
  float *restrict k_grad,
  float *restrict v_grad,
  float *restrict scratch,
  int32_t batch,
  int32_t tokens,
  int32_t heads,
  int32_t head_dim,
  int32_t need_q_grad,
  int32_t need_k_grad,
  int32_t need_v_grad,
  int32_t use_mask,
  uint32_t dropout_seed,
  float dropout_p
) {
  float inv_sqrt = 1.0f / sqrtf((float)head_dim);
  int32_t token_stride = heads * head_dim;
  int32_t use_seeded_dropout = (!use_mask && dropout_p > 0.0f);
  float keep_prob = 1.0f - dropout_p;
  float drop_scale = use_seeded_dropout ? (1.0f / keep_prob) : 1.0f;
  uint32_t drop_threshold = use_seeded_dropout
    ? (uint32_t)((double)keep_prob * 4294967296.0)
    : 0u;
  int32_t hd_size = tokens * head_dim;
  int32_t tt_size = tokens * tokens;

  // Fast packed-head GEMM backward path when scratch is provided:
  // scratch layout: qh, kh, vh, ogh, qgh, kgh, vgh (7 * T*D) + P[T,T] + dS[T,T] (2 * T*T)
  if (scratch != NULL) {
    float *qh = scratch;
    float *kh = qh + hd_size;
    float *vh = kh + hd_size;
    float *ogh = vh + hd_size;
    float *qgh = ogh + hd_size;
    float *kgh = qgh + hd_size;
    float *vgh = kgh + hd_size;
    float *P = vgh + hd_size;
    float *dS = P + tt_size;
    size_t row_bytes = (size_t)head_dim * sizeof(float);

    for (int32_t b = 0; b < batch; b++) {
      int32_t b_base = b * tokens * token_stride;
      for (int32_t h = 0; h < heads; h++) {
        int32_t bh_base = b_base + h * head_dim;
        int32_t mask_bh_base = (b * heads + h) * tokens * tokens;

        // Pack Q, K, V, dO into contiguous [T, D] buffers
        for (int32_t t = 0; t < tokens; t++) {
          int32_t src_off = bh_base + t * token_stride;
          int32_t dst_off = t * head_dim;
          memcpy(qh + dst_off, q + src_off, row_bytes);
          memcpy(kh + dst_off, k + src_off, row_bytes);
          memcpy(vh + dst_off, v + src_off, row_bytes);
          memcpy(ogh + dst_off, out_grad + src_off, row_bytes);
        }

        // 1. Recompute S = Q @ K^T (lower-triangle blocks only -> ~2x fewer FLOPs!)
        memset(P, 0, (size_t)tt_size * sizeof(float));
        gemm_nt_add_ex(qh, head_dim, kh, head_dim, P, tokens, tokens, tokens, head_dim, 1);

        // 2. Compute dP_raw = dO @ V^T (lower-triangle blocks only -> ~2x fewer FLOPs!)
        memset(dS, 0, (size_t)tt_size * sizeof(float));
        gemm_nt_add_ex(ogh, head_dim, vh, head_dim, dS, tokens, tokens, tokens, head_dim, 1);

        // 3. Causal softmax + dropout mask -> P_drop (for dV) and dS_scaled (for dQ, dK)
        float row_mvals[1024];
        for (int32_t i = 0; i < tokens; i++) {
          float *prow = P + i * tokens;
          float *dsrow = dS + i * tokens;
          int32_t len = i + 1;

          float max_val = -INFINITY;
          for (int32_t j = 0; j < len; j++) {
            float sv = prow[j] * inv_sqrt;
            prow[j] = sv;
            if (sv > max_val) max_val = sv;
          }
          float sum = softmax_exp_row(prow, len, max_val);
          float inv_sum = 1.0f / sum;
          int32_t mask_row = mask_bh_base + i * tokens;

          float sum_p_dp = 0.0f;
          if (use_mask) {
            const float *mi = mask + mask_row;
            for (int32_t j = 0; j < len; j++) {
              float p = prow[j] * inv_sum;
              float dp = dsrow[j] * mi[j];
              prow[j] = p;
              dsrow[j] = dp;
              sum_p_dp += p * dp;
            }
            for (int32_t j = 0; j < len; j++) {
              float p = prow[j];
              dsrow[j] = p * (dsrow[j] - sum_p_dp) * inv_sqrt;
              prow[j] = p * mi[j];
            }
          } else if (use_seeded_dropout) {
            for (int32_t j = 0; j < len; j++) {
              float p = prow[j] * inv_sum;
              float mv = dropout_mask_val(
                dropout_seed,
                (uint32_t)(mask_row + j),
                drop_threshold,
                drop_scale
              );
              row_mvals[j] = mv;
              float dp = dsrow[j] * mv;
              prow[j] = p;
              dsrow[j] = dp;
              sum_p_dp += p * dp;
            }
            for (int32_t j = 0; j < len; j++) {
              float p = prow[j];
              dsrow[j] = p * (dsrow[j] - sum_p_dp) * inv_sqrt;
              prow[j] = p * row_mvals[j];
            }
          } else {
            for (int32_t j = 0; j < len; j++) {
              float p = prow[j] * inv_sum;
              prow[j] = p;
              sum_p_dp += p * dsrow[j];
            }
            for (int32_t j = 0; j < len; j++) {
              dsrow[j] = prow[j] * (dsrow[j] - sum_p_dp) * inv_sqrt;
            }
          }

          int32_t zero_end = ((i / 64) + 1) * 64;
          if (zero_end > tokens) zero_end = tokens;
          if (len < zero_end) {
            memset(prow + len, 0, (size_t)(zero_end - len) * sizeof(float));
            memset(dsrow + len, 0, (size_t)(zero_end - len) * sizeof(float));
          }
        }

        // 4. Compute dV = P_drop^T @ dO, dQ = dS @ K, dK = dS^T @ Q (lower-block skipping!)
        if (need_v_grad) {
          memset(vgh, 0, (size_t)hd_size * sizeof(float));
          gemm_tn_add_ex(P, tokens, ogh, head_dim, vgh, head_dim, tokens, tokens, head_dim, 1);
          for (int32_t t = 0; t < tokens; t++) {
            float *dst = v_grad + bh_base + t * token_stride;
            const float *src = vgh + t * head_dim;
            for (int32_t d = 0; d < head_dim; d++) dst[d] += src[d];
          }
        }
        if (need_q_grad) {
          memset(qgh, 0, (size_t)hd_size * sizeof(float));
          gemm_nn_add_ex(dS, tokens, kh, head_dim, qgh, head_dim, tokens, tokens, head_dim, 1);
          for (int32_t t = 0; t < tokens; t++) {
            float *dst = q_grad + bh_base + t * token_stride;
            const float *src = qgh + t * head_dim;
            for (int32_t d = 0; d < head_dim; d++) dst[d] += src[d];
          }
        }
        if (need_k_grad) {
          memset(kgh, 0, (size_t)hd_size * sizeof(float));
          gemm_tn_add_ex(dS, tokens, qh, head_dim, kgh, head_dim, tokens, tokens, head_dim, 1);
          for (int32_t t = 0; t < tokens; t++) {
            float *dst = k_grad + bh_base + t * token_stride;
            const float *src = kgh + t * head_dim;
            for (int32_t d = 0; d < head_dim; d++) dst[d] += src[d];
          }
        }
      }
    }
    return;
  }

  float probs[1024];
  float dps[1024];
  float mvals[1024];
  float qg_loc[256];
  int32_t use_qg_loc = need_q_grad && head_dim <= 256;

  for (int32_t b = 0; b < batch; b++) {
    int32_t b_base = b * tokens * token_stride;
    for (int32_t h = 0; h < heads; h++) {
      int32_t bh_base = b_base + h * head_dim;
      int32_t mask_bh_base = (b * heads + h) * tokens * tokens;

      if (tokens <= 1024) {
        for (int32_t i = 0; i < tokens; i++) {
          const float *qi = q + bh_base + i * token_stride;
          const float *ogi = out_grad + bh_base + i * token_stride;
          float *qgi = need_q_grad ? (q_grad + bh_base + i * token_stride) : NULL;
          int32_t mask_row = mask_bh_base + i * tokens;
          const float *mi = use_mask ? (mask + mask_row) : NULL;

          float max_val = -INFINITY;
          for (int32_t j = 0; j <= i; j++) {
            const float *kj = k + bh_base + j * token_stride;
            float s = dot_f32(qi, kj, head_dim) * inv_sqrt;
            probs[j] = s;
            if (s > max_val) max_val = s;
          }

          float sum = softmax_exp_row(probs, i + 1, max_val);
          float inv_sum = 1.0f / sum;

          float sum_p_dp = 0.0f;
          if (use_mask) {
            for (int32_t j = 0; j <= i; j++) {
              float p = probs[j] * inv_sum;
              probs[j] = p;
              float mv = mi[j];
              mvals[j] = mv;
              float dp = mv != 0.0f ? dot_f32(ogi, v + bh_base + j * token_stride, head_dim) * mv : 0.0f;
              dps[j] = dp;
              sum_p_dp += p * dp;
            }
          } else if (use_seeded_dropout) {
            for (int32_t j = 0; j <= i; j++) {
              float p = probs[j] * inv_sum;
              probs[j] = p;
              float mv = dropout_mask_val(dropout_seed, (uint32_t)(mask_row + j), drop_threshold, drop_scale);
              mvals[j] = mv;
              float dp = mv != 0.0f ? dot_f32(ogi, v + bh_base + j * token_stride, head_dim) * mv : 0.0f;
              dps[j] = dp;
              sum_p_dp += p * dp;
            }
          } else {
            for (int32_t j = 0; j <= i; j++) {
              float p = probs[j] * inv_sum;
              probs[j] = p;
              float dp = dot_f32(ogi, v + bh_base + j * token_stride, head_dim);
              dps[j] = dp;
              sum_p_dp += p * dp;
            }
          }

          if (use_qg_loc) {
            memset(qg_loc, 0, (size_t)head_dim * sizeof(float));
          }
          float *qg_target = use_qg_loc ? qg_loc : qgi;
          int32_t has_drop = use_mask || use_seeded_dropout;

          for (int32_t j = 0; j <= i; j++) {
            float p = probs[j];
            float dS_scaled = p * (dps[j] - sum_p_dp) * inv_sqrt;
            if (need_v_grad) {
              float w = has_drop ? p * mvals[j] : p;
              if (w != 0.0f) {
                axpy_f32(v_grad + bh_base + j * token_stride, ogi, w, head_dim);
              }
            }
            if (need_q_grad) {
              axpy_f32(qg_target, k + bh_base + j * token_stride, dS_scaled, head_dim);
            }
            if (need_k_grad) {
              axpy_f32(k_grad + bh_base + j * token_stride, qi, dS_scaled, head_dim);
            }
          }

          if (use_qg_loc) {
            for (int32_t d = 0; d < head_dim; d++) {
              qgi[d] += qg_loc[d];
            }
          }
        }
      } else {
        for (int32_t i = 0; i < tokens; i++) {
          const float *qi = q + bh_base + i * token_stride;
          const float *ogi = out_grad + bh_base + i * token_stride;
          float *qgi = need_q_grad ? (q_grad + bh_base + i * token_stride) : NULL;
          int32_t mask_row = mask_bh_base + i * tokens;
          const float *mi = use_mask ? (mask + mask_row) : NULL;

          float max_val = -INFINITY;
          float sum = 0.0f;
          for (int32_t j = 0; j <= i; j++) {
            float s = dot_f32(qi, k + bh_base + j * token_stride, head_dim) * inv_sqrt;
            if (s > max_val) {
              sum = sum * (sum > 0.0f ? expf(max_val - s) : 0.0f) + 1.0f;
              max_val = s;
            } else {
              sum += expf(s - max_val);
            }
          }
          float inv_sum = 1.0f / sum;

          float sum_p_dp = 0.0f;
          for (int32_t j = 0; j <= i; j++) {
            float s = dot_f32(qi, k + bh_base + j * token_stride, head_dim) * inv_sqrt;
            float p = expf(s - max_val) * inv_sum;
            float mv = use_mask
              ? mi[j]
              : (use_seeded_dropout
                  ? dropout_mask_val(dropout_seed, (uint32_t)(mask_row + j), drop_threshold, drop_scale)
                  : 1.0f);
            float dp = mv != 0.0f ? dot_f32(ogi, v + bh_base + j * token_stride, head_dim) * mv : 0.0f;
            sum_p_dp += p * dp;
          }

          for (int32_t j = 0; j <= i; j++) {
            const float *kj = k + bh_base + j * token_stride;
            float s = dot_f32(qi, kj, head_dim) * inv_sqrt;
            float p = expf(s - max_val) * inv_sum;
            float mv = use_mask
              ? mi[j]
              : (use_seeded_dropout
                  ? dropout_mask_val(dropout_seed, (uint32_t)(mask_row + j), drop_threshold, drop_scale)
                  : 1.0f);
            float dp = mv != 0.0f ? dot_f32(ogi, v + bh_base + j * token_stride, head_dim) * mv : 0.0f;
            float dS_scaled = p * (dp - sum_p_dp) * inv_sqrt;
            if (need_v_grad) {
              float w = p * mv;
              if (w != 0.0f) {
                axpy_f32(v_grad + bh_base + j * token_stride, ogi, w, head_dim);
              }
            }
            if (need_q_grad) {
              axpy_f32(qgi, kj, dS_scaled, head_dim);
            }
            if (need_k_grad) {
              axpy_f32(k_grad + bh_base + j * token_stride, qi, dS_scaled, head_dim);
            }
          }
        }
      }
    }
  }
}

void adamw_f32(
  float *restrict param,
  const float *restrict grad,
  float *restrict m,
  float *restrict v,
  int32_t size,
  float lr,
  float beta1,
  float beta2,
  float eps,
  float weight_decay,
  float bias_correction1,
  float bias_correction2
) {
  float one_minus_b1 = 1.0f - beta1;
  float one_minus_b2 = 1.0f - beta2;
  float inv_bc1 = 1.0f / bias_correction1;
  float inv_bc2 = 1.0f / bias_correction2;
  float lr_wd = lr * weight_decay;

#ifdef __wasm_simd128__
  v128_t vb1 = wasm_f32x4_splat(beta1);
  v128_t v1mb1 = wasm_f32x4_splat(one_minus_b1);
  v128_t vb2 = wasm_f32x4_splat(beta2);
  v128_t v1mb2 = wasm_f32x4_splat(one_minus_b2);
  v128_t vinv_bc1 = wasm_f32x4_splat(inv_bc1);
  v128_t vinv_bc2 = wasm_f32x4_splat(inv_bc2);
  v128_t veps = wasm_f32x4_splat(eps);
  v128_t vlr = wasm_f32x4_splat(lr);
  v128_t vlr_wd = wasm_f32x4_splat(lr_wd);

  int32_t i = 0;
  for (; i + 4 <= size; i += 4) {
    v128_t g = wasm_v128_load(grad + i);
    v128_t mv = FMA4(v1mb1, g, wasm_f32x4_mul(vb1, wasm_v128_load(m + i)));
    v128_t vv = FMA4(v1mb2, wasm_f32x4_mul(g, g), wasm_f32x4_mul(vb2, wasm_v128_load(v + i)));
    wasm_v128_store(m + i, mv);
    wasm_v128_store(v + i, vv);

    v128_t m_hat = wasm_f32x4_mul(mv, vinv_bc1);
    v128_t v_hat = wasm_f32x4_mul(vv, vinv_bc2);
    v128_t update = wasm_f32x4_div(m_hat, wasm_f32x4_add(wasm_f32x4_sqrt(v_hat), veps));
    v128_t p = wasm_v128_load(param + i);
    v128_t next_p = wasm_f32x4_sub(p, FMA4(vlr_wd, p, wasm_f32x4_mul(vlr, update)));
    wasm_v128_store(param + i, next_p);
  }
  for (; i < size; i++) {
    float g = grad[i];
    float m_val = m[i] = beta1 * m[i] + one_minus_b1 * g;
    float v_val = v[i] = beta2 * v[i] + one_minus_b2 * g * g;
    float m_hat = m_val * inv_bc1;
    float v_hat = v_val * inv_bc2;
    float update = m_hat / (sqrtf(v_hat) + eps);
    param[i] -= lr * update + lr_wd * param[i];
  }
#else
  if (weight_decay == 0.0f) {
    for (int32_t i = 0; i < size; i++) {
      float g = grad[i];
      float m_val = m[i] = beta1 * m[i] + one_minus_b1 * g;
      float v_val = v[i] = beta2 * v[i] + one_minus_b2 * g * g;
      float m_hat = m_val * inv_bc1;
      float v_hat = v_val * inv_bc2;
      param[i] -= lr * (m_hat / (sqrtf(v_hat) + eps));
    }
  } else {
    for (int32_t i = 0; i < size; i++) {
      float g = grad[i];
      float m_val = m[i] = beta1 * m[i] + one_minus_b1 * g;
      float v_val = v[i] = beta2 * v[i] + one_minus_b2 * g * g;
      float m_hat = m_val * inv_bc1;
      float v_hat = v_val * inv_bc2;
      param[i] -= lr * (m_hat / (sqrtf(v_hat) + eps)) + lr_wd * param[i];
    }
  }
#endif
}
