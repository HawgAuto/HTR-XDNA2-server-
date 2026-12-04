#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sys/mman.h>
#include <immintrin.h>
#include <omp.h>

extern void* xdna_open(const char* uri);
extern void  xdna_close(void* handle);
extern void* xdna_load_elf(void* handle, const char* elf_path, const char* func_name);
extern void  xdna_free_elf(void* exec_handle);
extern void* xdna_alloc(void* handle, size_t byte_length);
extern void* xdna_buf_ptr(void* buf_handle);
extern int   xdna_buf_write(void* buf_handle, size_t offset, const void* src, size_t len);
extern int   xdna_buf_read(void* buf_handle, size_t offset, void* dst, size_t len);
extern void  xdna_free(void* buf_handle);
extern uint64_t xdna_dispatch_async(void* handle, void* exec_handle,
                                    void** bufs, const size_t* offsets, const size_t* lengths,
                                    int n_bufs, uint64_t wait_val);
extern int   xdna_wait(void* handle, uint64_t wait_val);
extern int   xdna_dispatch(void* handle, void* exec_handle,
                           void** bufs, const size_t* offsets, const size_t* lengths,
                           int n_bufs);

#define INK_H            2304
#define INK_N_LAYERS     24
#define INK_LOOP_START   6
#define INK_LOOP_END     18
#define INK_LOOP_PASSES  3
#define INK_CACHE_LAYERS 48
#define INK_N_HEADS      24
#define INK_N_KV         8
#define INK_GQA          3
#define INK_HEAD_DIM     128
#define INK_Q_DIM        3072
#define INK_KV_DIM       1024
#define INK_D_REL        16
#define INK_REL_EXTENT   1024
#define INK_SWA_WIN      1024
#define INK_CONV_K       4
#define INK_BLOCK_SZ     6
#define INK_N_EXPERTS    128
#define INK_TOP_K        8
#define INK_I_MOE        1152
#define INK_I_MOE_PAD    1280
#define INK_GATE_RANK    64
#define INK_VOCAB        200058
#define INK_LM_HALF_N    100352
#define INK_LUT_BYTES    16384
#define INK_RMS_EPS      1.0e-6f
#define INK_QK_CLIP      22.627416997969522f
#define INK_REL_CLIP     8.0f
#define INK_LOG_N_FLOOR  8192.0f
#define INK_LOG_ALPHA    0.1f
#define INK_GATE_CAP     4.0f
#define INK_UP_CAP       25.0f
#define INK_LOGIT_CAP    30.0f
#define INK_ROUTE_SCALE  8.0f
#define INK_MAX_CHUNK    2048
#define INK_MOE_L2_MAX   512
#define INK_HUGE_BATCH   4096
#define INK_PF_SH_OUT    6
#define INK_SO4_PF_SH_OUT 5

// Multi-Slot Continuous Batching & Paged 16-Token Block Radix Prefix Cache
#define INK_MAX_SLOTS    8
#define INK_KV_BLK       16
#define INK_MAX_BLOCKS   1024   // up to 16,384 tokens per slot
#define INK_CONV_FLOATS_PER_L (3 * INK_KV_DIM * 2 + 3 * INK_H * 2) // 19,968 floats
#define INK_CONV_STATE_FLOATS ((size_t)INK_CACHE_LAYERS * INK_CONV_FLOATS_PER_L)
#define INK_CONV_STATE_BYTES  (INK_CONV_STATE_FLOATS * sizeof(float)) // 3,833,856 B (~3.66 MiB)

#define INK_MOE_W13_TOP_B   ((size_t)2048 * 2304 * 3 / 8)
#define INK_MOE_W2_TOP_B    ((size_t)2048 * 1280 * 3 / 8)
#define INK_MOE_TOP_STRIDE  (INK_MOE_W13_TOP_B + INK_MOE_W2_TOP_B)
#define INK_MOE_W13_TAIL_B  ((size_t)(2304 / 8) * 8 * 96)
#define INK_MOE_W2_TAIL_B   ((size_t)(1280 / 8) * 8 * 96)
#define INK_MOE_TAIL_STRIDE (INK_MOE_W13_TAIL_B + INK_MOE_W2_TAIL_B)
#define INK_MOE_SC_FLOATS   (2304 * 3 + 1280 + 2304 * 2)
#define INK_MOE_WSUM_INTS   4608

static inline double ink_now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void* ink_alloc_huge(size_t nbytes) {
  size_t align = 2u * 1024u * 1024u;
  size_t sz = (nbytes + align - 1u) & ~(align - 1u);
  if (sz == 0) sz = align;
  void* p = aligned_alloc(align, sz);
  if (p) madvise(p, sz, MADV_HUGEPAGE);
  return p;
}

void ink_free_huge(void* p) {
  free(p);
}

size_t ink_engine_conv_state_bytes(void) {
  return INK_CONV_STATE_BYTES;
}

static inline void ink_clflush_range(const void* ptr, size_t len) {
  const uint8_t* p = (const uint8_t*)((uintptr_t)ptr & ~(uintptr_t)63);
  const uint8_t* end = (const uint8_t*)ptr + len;
  size_t n_lines = (size_t)((end - p + 63) >> 6);
  if (n_lines >= 2048) {
    #pragma omp parallel
    {
      #pragma omp for schedule(static)
      for (size_t i = 0; i < n_lines; ++i) _mm_clflushopt((void*)(p + i * 64));
      _mm_sfence();
    }
  } else {
    for (size_t i = 0; i < n_lines; ++i) _mm_clflushopt((void*)(p + i * 64));
    _mm_sfence();
  }
}

static inline void ink_build_kt_map(int K, int* kt_map) {
  int q = (K / 64) / 4;
  const int cands[7] = {8, 6, 5, 4, 3, 2, 1};
  int burst_kt = 1;
  for (int i = 0; i < 7; ++i) { if (q % cands[i] == 0) { burst_kt = cands[i]; break; } }
  int n_bursts = q / burst_kt;
  int io = 0;
  for (int bg = 0; bg < n_bursts; ++bg)
    for (int r = 0; r < 4; ++r)
      for (int bkt = 0; bkt < burst_kt; ++bkt)
        kt_map[io++] = r * q + bg * burst_kt + bkt;
}

static inline void ink_fwht128_unscaled_regs(__m512 v[8]) {
  const __m512 s1 = _mm512_setr_ps(1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1);
  const __m512 s2 = _mm512_setr_ps(1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1);
  const __m512 s4 = _mm512_setr_ps(1,1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1);
  const __m512 s8 = _mm512_setr_ps(1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1);
  for (int i = 0; i < 8; ++i) {
    __m512 x = v[i];
    x = _mm512_fmadd_ps(x, s1, _mm512_permute_ps(x, 0xB1));
    x = _mm512_fmadd_ps(x, s2, _mm512_permute_ps(x, 0x4E));
    x = _mm512_fmadd_ps(x, s4, _mm512_shuffle_f32x4(x, x, 0xB1));
    x = _mm512_fmadd_ps(x, s8, _mm512_shuffle_f32x4(x, x, 0x4E));
    v[i] = x;
  }
  for (int i = 0; i < 8; i += 2) {
    __m512 a = v[i], b = v[i+1];
    v[i] = _mm512_add_ps(a, b); v[i+1] = _mm512_sub_ps(a, b);
  }
  for (int i = 0; i < 8; i += 4) {
    for (int j = 0; j < 2; ++j) {
      __m512 a = v[i+j], b = v[i+j+2];
      v[i+j] = _mm512_add_ps(a, b); v[i+j+2] = _mm512_sub_ps(a, b);
    }
  }
  for (int j = 0; j < 4; ++j) {
    __m512 a = v[j], b = v[j+4];
    v[j]   = _mm512_add_ps(a, b);
    v[j+4] = _mm512_sub_ps(a, b);
  }
}

static inline void ink_fwht128_regs(__m512 v[8]) {
  const __m512 s1 = _mm512_setr_ps(1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1);
  const __m512 s2 = _mm512_setr_ps(1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1);
  const __m512 s4 = _mm512_setr_ps(1,1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1);
  const __m512 s8 = _mm512_setr_ps(1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1);
  for (int i = 0; i < 8; ++i) {
    __m512 x = v[i];
    x = _mm512_fmadd_ps(x, s1, _mm512_permute_ps(x, 0xB1));
    x = _mm512_fmadd_ps(x, s2, _mm512_permute_ps(x, 0x4E));
    x = _mm512_fmadd_ps(x, s4, _mm512_shuffle_f32x4(x, x, 0xB1));
    x = _mm512_fmadd_ps(x, s8, _mm512_shuffle_f32x4(x, x, 0x4E));
    v[i] = x;
  }
  for (int i = 0; i < 8; i += 2) {
    __m512 a = v[i], b = v[i+1];
    v[i] = _mm512_add_ps(a, b); v[i+1] = _mm512_sub_ps(a, b);
  }
  for (int i = 0; i < 8; i += 4) {
    for (int j = 0; j < 2; ++j) {
      __m512 a = v[i+j], b = v[i+j+2];
      v[i+j] = _mm512_add_ps(a, b); v[i+j+2] = _mm512_sub_ps(a, b);
    }
  }
  const __m512 inv = _mm512_set1_ps(0.08838834764831845f);
  for (int j = 0; j < 4; ++j) {
    __m512 a = v[j], b = v[j+4];
    v[j]   = _mm512_mul_ps(_mm512_add_ps(a, b), inv);
    v[j+4] = _mm512_mul_ps(_mm512_sub_ps(a, b), inv);
  }
}

static inline __m512 ink_fast_exp_avx512(__m512 x) {
  __m512 xc = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
  __m512 z = _mm512_mul_ps(xc, _mm512_set1_ps(1.4426950408889634f));
  __m512 kf = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 f = _mm512_sub_ps(z, kf);
  __m512 p = _mm512_fmadd_ps(f, _mm512_set1_ps(0.0096181291f), _mm512_set1_ps(0.05550410866f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.24022650695f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.69314718056f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
  __m512i ki = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(ki));
}

static inline __m512 ink_fast_sigmoid_avx512(__m512 x) {
  __m512 e = ink_fast_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), x));
  __m512 d = _mm512_add_ps(_mm512_set1_ps(1.0f), e);
  __m512 r = _mm512_rcp14_ps(d);
  return _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.0f)));
}

static inline __m512 ink_fast_tanh_avx512(__m512 x) {
  __m512 s = ink_fast_sigmoid_avx512(_mm512_add_ps(x, x));
  return _mm512_fmsub_ps(_mm512_set1_ps(2.0f), s, _mm512_set1_ps(1.0f));
}

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static inline void f32_to_bf16_vec(const float* src, uint16_t* dst, size_t n) {
  size_t n32 = n & ~(size_t)31;
  for (size_t i = 0; i < n32; i += 32) {
    __m512 lo = _mm512_loadu_ps(src + i);
    __m512 hi = _mm512_loadu_ps(src + i + 16);
    _mm512_storeu_si512((void*)(dst + i), (__m512i)_mm512_cvtne2ps_pbh(hi, lo));
  }
  for (size_t i = n32; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}

static uint16_t* alloc_convert_bf16(const float* src, size_t n) {
  if (!src) return NULL;
  size_t bytes = ((n * sizeof(uint16_t) + 63u) & ~(size_t)63u);
  uint16_t* dst = (uint16_t*)aligned_alloc(64, bytes);
  if (!dst) return NULL;
  f32_to_bf16_vec(src, dst, n);
  return dst;
}

// Column-blocked BF16 pack: [N/16][K/2][16 lanes][2 bf16] -> ZERO horizontal reductions in vdpbf16ps!
static uint16_t* alloc_pack_bf16_nb16(const float* src, int N, int K) {
  if (!src) return NULL;
  size_t n = (size_t)N * (size_t)K;
  size_t bytes = ((n * sizeof(uint16_t) + 63u) & ~(size_t)63u);
  uint16_t* dst = (uint16_t*)aligned_alloc(64, bytes);
  if (!dst) return NULL;
  int n_blk = N / 16, k_pairs = K / 2;
  for (int nb = 0; nb < n_blk; ++nb) {
    uint16_t* d_nb = dst + (size_t)nb * (size_t)k_pairs * 32;
    for (int lane = 0; lane < 16; ++lane) {
      const float* row = src + (size_t)(nb * 16 + lane) * (size_t)K;
      for (int kp = 0; kp < k_pairs; ++kp) {
        d_nb[(size_t)kp * 32 + lane * 2 + 0] = f32_to_bf16(row[kp * 2 + 0]);
        d_nb[(size_t)kp * 32 + lane * 2 + 1] = f32_to_bf16(row[kp * 2 + 1]);
      }
    }
  }
  return dst;
}

static inline float vec_dot_bf16(const uint16_t* a, const uint16_t* b, int n) {
  __m512 acc0 = _mm512_setzero_ps();
  for (int i = 0; i + 32 <= n; i += 32)
    acc0 = _mm512_dpbf16_ps(acc0, (__m512bh)_mm512_loadu_si512((const void*)(a + i)),
                                  (__m512bh)_mm512_loadu_si512((const void*)(b + i)));
  return _mm512_reduce_add_ps(acc0);
}

static inline void bf16_gemv_4row_range(const uint16_t* x, const uint16_t* W, float* y, int n0, int n1, int K) {
  int n = n0;
  for (; n + 4 <= n1; n += 4) {
    const uint16_t* w0 = W + (size_t)(n + 0) * K;
    const uint16_t* w1 = W + (size_t)(n + 1) * K;
    const uint16_t* w2 = W + (size_t)(n + 2) * K;
    const uint16_t* w3 = W + (size_t)(n + 3) * K;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    for (int k = 0; k < K; k += 32) {
      __m512bh xv = (__m512bh)_mm512_loadu_si512((const void*)(x + k));
      a0 = _mm512_dpbf16_ps(a0, xv, (__m512bh)_mm512_loadu_si512((const void*)(w0 + k)));
      a1 = _mm512_dpbf16_ps(a1, xv, (__m512bh)_mm512_loadu_si512((const void*)(w1 + k)));
      a2 = _mm512_dpbf16_ps(a2, xv, (__m512bh)_mm512_loadu_si512((const void*)(w2 + k)));
      a3 = _mm512_dpbf16_ps(a3, xv, (__m512bh)_mm512_loadu_si512((const void*)(w3 + k)));
    }
    y[n+0] = _mm512_reduce_add_ps(a0);
    y[n+1] = _mm512_reduce_add_ps(a1);
    y[n+2] = _mm512_reduce_add_ps(a2);
    y[n+3] = _mm512_reduce_add_ps(a3);
  }
  for (; n < n1; ++n) y[n] = vec_dot_bf16(x, W + (size_t)n * K, K);
}

static inline __m128 ink_hsum4_zmm(__m512 v0, __m512 v1, __m512 v2, __m512 v3) {
  __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1));
  __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1));
  __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1));
  __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1));
  __m128 b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
  __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
  __m128 b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
  __m128 b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
  _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
  return _mm_add_ps(_mm_add_ps(b0, b2), _mm_add_ps(b1, b3));
}

static void bf16_gemm_4x4(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int y_stride
) {
  int n_m6 = (M + 5) / 6;
  int n_n4 = N / 4;

  // L2-resident X (12 tokens = 54-72 KiB in L2) + Shared-L3 W blocking with 6x4 register microkernel!
  if (M >= 96 && n_n4 >= 6) {
    int n_mblk = (n_m6 + 1) / 2; // 12 tokens per task -> 43 tasks @512, 86 @1024, 171 @2048!
    #pragma omp parallel for schedule(static)
    for (int mb = 0; mb < n_mblk; ++mb) {
      int mt0 = mb * 2;
      int mt1 = mt0 + 2; if (mt1 > n_m6) mt1 = n_m6;
      for (int nt = 0; nt < n_n4; ++nt) {
        int n0 = nt * 4;
        const uint16_t* w0 = W + (size_t)(n0 + 0) * K;
        const uint16_t* w1 = W + (size_t)(n0 + 1) * K;
        const uint16_t* w2 = W + (size_t)(n0 + 2) * K;
        const uint16_t* w3 = W + (size_t)(n0 + 3) * K;
        for (int mt = mt0; mt < mt1; ++mt) {
          int m0 = mt * 6;
          if (m0 + 6 <= M) {
            const uint16_t* x0 = X + (size_t)(m0 + 0) * K;
            const uint16_t* x1 = X + (size_t)(m0 + 1) * K;
            const uint16_t* x2 = X + (size_t)(m0 + 2) * K;
            const uint16_t* x3 = X + (size_t)(m0 + 3) * K;
            const uint16_t* x4 = X + (size_t)(m0 + 4) * K;
            const uint16_t* x5 = X + (size_t)(m0 + 5) * K;
            __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c02=_mm512_setzero_ps(), c03=_mm512_setzero_ps();
            __m512 c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps(), c12=_mm512_setzero_ps(), c13=_mm512_setzero_ps();
            __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c22=_mm512_setzero_ps(), c23=_mm512_setzero_ps();
            __m512 c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps(), c32=_mm512_setzero_ps(), c33=_mm512_setzero_ps();
            __m512 c40=_mm512_setzero_ps(), c41=_mm512_setzero_ps(), c42=_mm512_setzero_ps(), c43=_mm512_setzero_ps();
            __m512 c50=_mm512_setzero_ps(), c51=_mm512_setzero_ps(), c52=_mm512_setzero_ps(), c53=_mm512_setzero_ps();
            for (int k = 0; k < K; k += 32) {
              __m512bh bw0 = (__m512bh)_mm512_loadu_si512((const void*)(w0 + k));
              __m512bh bw1 = (__m512bh)_mm512_loadu_si512((const void*)(w1 + k));
              __m512bh bw2 = (__m512bh)_mm512_loadu_si512((const void*)(w2 + k));
              __m512bh bw3 = (__m512bh)_mm512_loadu_si512((const void*)(w3 + k));
              __m512bh bx;
              bx = (__m512bh)_mm512_loadu_si512((const void*)(x0 + k));
              c00 = _mm512_dpbf16_ps(c00, bx, bw0); c01 = _mm512_dpbf16_ps(c01, bx, bw1);
              c02 = _mm512_dpbf16_ps(c02, bx, bw2); c03 = _mm512_dpbf16_ps(c03, bx, bw3);
              bx = (__m512bh)_mm512_loadu_si512((const void*)(x1 + k));
              c10 = _mm512_dpbf16_ps(c10, bx, bw0); c11 = _mm512_dpbf16_ps(c11, bx, bw1);
              c12 = _mm512_dpbf16_ps(c12, bx, bw2); c13 = _mm512_dpbf16_ps(c13, bx, bw3);
              bx = (__m512bh)_mm512_loadu_si512((const void*)(x2 + k));
              c20 = _mm512_dpbf16_ps(c20, bx, bw0); c21 = _mm512_dpbf16_ps(c21, bx, bw1);
              c22 = _mm512_dpbf16_ps(c22, bx, bw2); c23 = _mm512_dpbf16_ps(c23, bx, bw3);
              bx = (__m512bh)_mm512_loadu_si512((const void*)(x3 + k));
              c30 = _mm512_dpbf16_ps(c30, bx, bw0); c31 = _mm512_dpbf16_ps(c31, bx, bw1);
              c32 = _mm512_dpbf16_ps(c32, bx, bw2); c33 = _mm512_dpbf16_ps(c33, bx, bw3);
              bx = (__m512bh)_mm512_loadu_si512((const void*)(x4 + k));
              c40 = _mm512_dpbf16_ps(c40, bx, bw0); c41 = _mm512_dpbf16_ps(c41, bx, bw1);
              c42 = _mm512_dpbf16_ps(c42, bx, bw2); c43 = _mm512_dpbf16_ps(c43, bx, bw3);
              bx = (__m512bh)_mm512_loadu_si512((const void*)(x5 + k));
              c50 = _mm512_dpbf16_ps(c50, bx, bw0); c51 = _mm512_dpbf16_ps(c51, bx, bw1);
              c52 = _mm512_dpbf16_ps(c52, bx, bw2); c53 = _mm512_dpbf16_ps(c53, bx, bw3);
            }
            _mm_storeu_ps(Y + (size_t)(m0 + 0) * y_stride + n0, ink_hsum4_zmm(c00, c01, c02, c03));
            _mm_storeu_ps(Y + (size_t)(m0 + 1) * y_stride + n0, ink_hsum4_zmm(c10, c11, c12, c13));
            _mm_storeu_ps(Y + (size_t)(m0 + 2) * y_stride + n0, ink_hsum4_zmm(c20, c21, c22, c23));
            _mm_storeu_ps(Y + (size_t)(m0 + 3) * y_stride + n0, ink_hsum4_zmm(c30, c31, c32, c33));
            _mm_storeu_ps(Y + (size_t)(m0 + 4) * y_stride + n0, ink_hsum4_zmm(c40, c41, c42, c43));
            _mm_storeu_ps(Y + (size_t)(m0 + 5) * y_stride + n0, ink_hsum4_zmm(c50, c51, c52, c53));
          } else {
            for (int m = m0; m < M; ++m)
              bf16_gemv_4row_range(X + (size_t)m * K, W, Y + (size_t)m * y_stride, n0, n0 + 4, K);
          }
        }
      }
    }
    return;
  }

  if (M <= 32 && n_n4 >= 16) {
    // Small-M weight-reuse path: nt OUTER loads w0..w3 ONCE per 4 rows across all M tokens (2x less DRAM BW at M=5..8!)
    #pragma omp parallel for schedule(static)
    for (int nt = 0; nt < n_n4; ++nt) {
      int n0 = nt * 4;
      const uint16_t* w0 = W + (size_t)(n0 + 0) * K;
      const uint16_t* w1 = W + (size_t)(n0 + 1) * K;
      const uint16_t* w2 = W + (size_t)(n0 + 2) * K;
      const uint16_t* w3 = W + (size_t)(n0 + 3) * K;
      int m0 = 0;
      for (; m0 + 6 <= M; m0 += 6) {
        const uint16_t* x0 = X + (size_t)(m0 + 0) * K;
        const uint16_t* x1 = X + (size_t)(m0 + 1) * K;
        const uint16_t* x2 = X + (size_t)(m0 + 2) * K;
        const uint16_t* x3 = X + (size_t)(m0 + 3) * K;
        const uint16_t* x4 = X + (size_t)(m0 + 4) * K;
        const uint16_t* x5 = X + (size_t)(m0 + 5) * K;
        __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c02=_mm512_setzero_ps(), c03=_mm512_setzero_ps();
        __m512 c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps(), c12=_mm512_setzero_ps(), c13=_mm512_setzero_ps();
        __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c22=_mm512_setzero_ps(), c23=_mm512_setzero_ps();
        __m512 c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps(), c32=_mm512_setzero_ps(), c33=_mm512_setzero_ps();
        __m512 c40=_mm512_setzero_ps(), c41=_mm512_setzero_ps(), c42=_mm512_setzero_ps(), c43=_mm512_setzero_ps();
        __m512 c50=_mm512_setzero_ps(), c51=_mm512_setzero_ps(), c52=_mm512_setzero_ps(), c53=_mm512_setzero_ps();
        for (int k = 0; k < K; k += 32) {
          __m512bh bw0 = (__m512bh)_mm512_loadu_si512((const void*)(w0 + k));
          __m512bh bw1 = (__m512bh)_mm512_loadu_si512((const void*)(w1 + k));
          __m512bh bw2 = (__m512bh)_mm512_loadu_si512((const void*)(w2 + k));
          __m512bh bw3 = (__m512bh)_mm512_loadu_si512((const void*)(w3 + k));
          __m512bh bx;
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x0 + k));
          c00 = _mm512_dpbf16_ps(c00, bx, bw0); c01 = _mm512_dpbf16_ps(c01, bx, bw1);
          c02 = _mm512_dpbf16_ps(c02, bx, bw2); c03 = _mm512_dpbf16_ps(c03, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x1 + k));
          c10 = _mm512_dpbf16_ps(c10, bx, bw0); c11 = _mm512_dpbf16_ps(c11, bx, bw1);
          c12 = _mm512_dpbf16_ps(c12, bx, bw2); c13 = _mm512_dpbf16_ps(c13, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x2 + k));
          c20 = _mm512_dpbf16_ps(c20, bx, bw0); c21 = _mm512_dpbf16_ps(c21, bx, bw1);
          c22 = _mm512_dpbf16_ps(c22, bx, bw2); c23 = _mm512_dpbf16_ps(c23, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x3 + k));
          c30 = _mm512_dpbf16_ps(c30, bx, bw0); c31 = _mm512_dpbf16_ps(c31, bx, bw1);
          c32 = _mm512_dpbf16_ps(c32, bx, bw2); c33 = _mm512_dpbf16_ps(c33, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x4 + k));
          c40 = _mm512_dpbf16_ps(c40, bx, bw0); c41 = _mm512_dpbf16_ps(c41, bx, bw1);
          c42 = _mm512_dpbf16_ps(c42, bx, bw2); c43 = _mm512_dpbf16_ps(c43, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x5 + k));
          c50 = _mm512_dpbf16_ps(c50, bx, bw0); c51 = _mm512_dpbf16_ps(c51, bx, bw1);
          c52 = _mm512_dpbf16_ps(c52, bx, bw2); c53 = _mm512_dpbf16_ps(c53, bx, bw3);
        }
        _mm_storeu_ps(Y + (size_t)(m0 + 0) * y_stride + n0, ink_hsum4_zmm(c00, c01, c02, c03));
        _mm_storeu_ps(Y + (size_t)(m0 + 1) * y_stride + n0, ink_hsum4_zmm(c10, c11, c12, c13));
        _mm_storeu_ps(Y + (size_t)(m0 + 2) * y_stride + n0, ink_hsum4_zmm(c20, c21, c22, c23));
        _mm_storeu_ps(Y + (size_t)(m0 + 3) * y_stride + n0, ink_hsum4_zmm(c30, c31, c32, c33));
        _mm_storeu_ps(Y + (size_t)(m0 + 4) * y_stride + n0, ink_hsum4_zmm(c40, c41, c42, c43));
        _mm_storeu_ps(Y + (size_t)(m0 + 5) * y_stride + n0, ink_hsum4_zmm(c50, c51, c52, c53));
      }
      for (; m0 + 4 <= M; m0 += 4) {
        const uint16_t* x0 = X + (size_t)(m0 + 0) * K;
        const uint16_t* x1 = X + (size_t)(m0 + 1) * K;
        const uint16_t* x2 = X + (size_t)(m0 + 2) * K;
        const uint16_t* x3 = X + (size_t)(m0 + 3) * K;
        __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c02=_mm512_setzero_ps(), c03=_mm512_setzero_ps();
        __m512 c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps(), c12=_mm512_setzero_ps(), c13=_mm512_setzero_ps();
        __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c22=_mm512_setzero_ps(), c23=_mm512_setzero_ps();
        __m512 c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps(), c32=_mm512_setzero_ps(), c33=_mm512_setzero_ps();
        for (int k = 0; k < K; k += 32) {
          __m512bh bw0 = (__m512bh)_mm512_loadu_si512((const void*)(w0 + k));
          __m512bh bw1 = (__m512bh)_mm512_loadu_si512((const void*)(w1 + k));
          __m512bh bw2 = (__m512bh)_mm512_loadu_si512((const void*)(w2 + k));
          __m512bh bw3 = (__m512bh)_mm512_loadu_si512((const void*)(w3 + k));
          __m512bh bx;
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x0 + k));
          c00 = _mm512_dpbf16_ps(c00, bx, bw0); c01 = _mm512_dpbf16_ps(c01, bx, bw1);
          c02 = _mm512_dpbf16_ps(c02, bx, bw2); c03 = _mm512_dpbf16_ps(c03, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x1 + k));
          c10 = _mm512_dpbf16_ps(c10, bx, bw0); c11 = _mm512_dpbf16_ps(c11, bx, bw1);
          c12 = _mm512_dpbf16_ps(c12, bx, bw2); c13 = _mm512_dpbf16_ps(c13, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x2 + k));
          c20 = _mm512_dpbf16_ps(c20, bx, bw0); c21 = _mm512_dpbf16_ps(c21, bx, bw1);
          c22 = _mm512_dpbf16_ps(c22, bx, bw2); c23 = _mm512_dpbf16_ps(c23, bx, bw3);
          bx = (__m512bh)_mm512_loadu_si512((const void*)(x3 + k));
          c30 = _mm512_dpbf16_ps(c30, bx, bw0); c31 = _mm512_dpbf16_ps(c31, bx, bw1);
          c32 = _mm512_dpbf16_ps(c32, bx, bw2); c33 = _mm512_dpbf16_ps(c33, bx, bw3);
        }
        _mm_storeu_ps(Y + (size_t)(m0 + 0) * y_stride + n0, ink_hsum4_zmm(c00, c01, c02, c03));
        _mm_storeu_ps(Y + (size_t)(m0 + 1) * y_stride + n0, ink_hsum4_zmm(c10, c11, c12, c13));
        _mm_storeu_ps(Y + (size_t)(m0 + 2) * y_stride + n0, ink_hsum4_zmm(c20, c21, c22, c23));
        _mm_storeu_ps(Y + (size_t)(m0 + 3) * y_stride + n0, ink_hsum4_zmm(c30, c31, c32, c33));
      }
      if (m0 + 2 <= M) {
        const uint16_t* x0 = X + (size_t)(m0 + 0) * K;
        const uint16_t* x1 = X + (size_t)(m0 + 1) * K;
        __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c02=_mm512_setzero_ps(), c03=_mm512_setzero_ps();
        __m512 c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps(), c12=_mm512_setzero_ps(), c13=_mm512_setzero_ps();
        for (int k = 0; k < K; k += 32) {
          __m512bh bw0 = (__m512bh)_mm512_loadu_si512((const void*)(w0 + k));
          __m512bh bw1 = (__m512bh)_mm512_loadu_si512((const void*)(w1 + k));
          __m512bh bw2 = (__m512bh)_mm512_loadu_si512((const void*)(w2 + k));
          __m512bh bw3 = (__m512bh)_mm512_loadu_si512((const void*)(w3 + k));
          __m512bh bx0 = (__m512bh)_mm512_loadu_si512((const void*)(x0 + k));
          __m512bh bx1 = (__m512bh)_mm512_loadu_si512((const void*)(x1 + k));
          c00 = _mm512_dpbf16_ps(c00, bx0, bw0); c01 = _mm512_dpbf16_ps(c01, bx0, bw1);
          c02 = _mm512_dpbf16_ps(c02, bx0, bw2); c03 = _mm512_dpbf16_ps(c03, bx0, bw3);
          c10 = _mm512_dpbf16_ps(c10, bx1, bw0); c11 = _mm512_dpbf16_ps(c11, bx1, bw1);
          c12 = _mm512_dpbf16_ps(c12, bx1, bw2); c13 = _mm512_dpbf16_ps(c13, bx1, bw3);
        }
        _mm_storeu_ps(Y + (size_t)(m0 + 0) * y_stride + n0, ink_hsum4_zmm(c00, c01, c02, c03));
        _mm_storeu_ps(Y + (size_t)(m0 + 1) * y_stride + n0, ink_hsum4_zmm(c10, c11, c12, c13));
        m0 += 2;
      }
      for (; m0 < M; ++m0)
        bf16_gemv_4row_range(X + (size_t)m0 * K, W, Y + (size_t)m0 * y_stride, n0, n0 + 4, K);
    }
    return;
  }

  int n_m4 = (M + 3) / 4;
  #pragma omp parallel for collapse(2) schedule(static)
  for (int mt = 0; mt < n_m4; ++mt) {
    for (int nt = 0; nt < n_n4; ++nt) {
      int m0 = mt * 4, n0 = nt * 4;
      const uint16_t* w0 = W + (size_t)(n0 + 0) * K;
      const uint16_t* w1 = W + (size_t)(n0 + 1) * K;
      const uint16_t* w2 = W + (size_t)(n0 + 2) * K;
      const uint16_t* w3 = W + (size_t)(n0 + 3) * K;
      if (m0 + 4 <= M) {
        const uint16_t* x0 = X + (size_t)(m0 + 0) * K;
        const uint16_t* x1 = X + (size_t)(m0 + 1) * K;
        const uint16_t* x2 = X + (size_t)(m0 + 2) * K;
        const uint16_t* x3 = X + (size_t)(m0 + 3) * K;
        __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c02=_mm512_setzero_ps(), c03=_mm512_setzero_ps();
        __m512 c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps(), c12=_mm512_setzero_ps(), c13=_mm512_setzero_ps();
        __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c22=_mm512_setzero_ps(), c23=_mm512_setzero_ps();
        __m512 c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps(), c32=_mm512_setzero_ps(), c33=_mm512_setzero_ps();
        for (int k = 0; k < K; k += 32) {
          __m512bh bw0 = (__m512bh)_mm512_loadu_si512((const void*)(w0 + k));
          __m512bh bw1 = (__m512bh)_mm512_loadu_si512((const void*)(w1 + k));
          __m512bh bw2 = (__m512bh)_mm512_loadu_si512((const void*)(w2 + k));
          __m512bh bw3 = (__m512bh)_mm512_loadu_si512((const void*)(w3 + k));
          __m512bh bx0 = (__m512bh)_mm512_loadu_si512((const void*)(x0 + k));
          __m512bh bx1 = (__m512bh)_mm512_loadu_si512((const void*)(x1 + k));
          __m512bh bx2 = (__m512bh)_mm512_loadu_si512((const void*)(x2 + k));
          __m512bh bx3 = (__m512bh)_mm512_loadu_si512((const void*)(x3 + k));
          c00 = _mm512_dpbf16_ps(c00, bx0, bw0); c01 = _mm512_dpbf16_ps(c01, bx0, bw1);
          c02 = _mm512_dpbf16_ps(c02, bx0, bw2); c03 = _mm512_dpbf16_ps(c03, bx0, bw3);
          c10 = _mm512_dpbf16_ps(c10, bx1, bw0); c11 = _mm512_dpbf16_ps(c11, bx1, bw1);
          c12 = _mm512_dpbf16_ps(c12, bx1, bw2); c13 = _mm512_dpbf16_ps(c13, bx1, bw3);
          c20 = _mm512_dpbf16_ps(c20, bx2, bw0); c21 = _mm512_dpbf16_ps(c21, bx2, bw1);
          c22 = _mm512_dpbf16_ps(c22, bx2, bw2); c23 = _mm512_dpbf16_ps(c23, bx2, bw3);
          c30 = _mm512_dpbf16_ps(c30, bx3, bw0); c31 = _mm512_dpbf16_ps(c31, bx3, bw1);
          c32 = _mm512_dpbf16_ps(c32, bx3, bw2); c33 = _mm512_dpbf16_ps(c33, bx3, bw3);
        }
        _mm_storeu_ps(Y + (size_t)(m0 + 0) * y_stride + n0, ink_hsum4_zmm(c00, c01, c02, c03));
        _mm_storeu_ps(Y + (size_t)(m0 + 1) * y_stride + n0, ink_hsum4_zmm(c10, c11, c12, c13));
        _mm_storeu_ps(Y + (size_t)(m0 + 2) * y_stride + n0, ink_hsum4_zmm(c20, c21, c22, c23));
        _mm_storeu_ps(Y + (size_t)(m0 + 3) * y_stride + n0, ink_hsum4_zmm(c30, c31, c32, c33));
      } else {
        for (int m = m0; m < M; ++m)
          bf16_gemv_4row_range(X + (size_t)m * K, W, Y + (size_t)m * y_stride, n0, n0 + 4, K);
      }
    }
  }
}

static inline float vec_dot_f32(const float* a, const float* b, int n) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
  }
  for (; i + 16 <= n; i += 16)
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
  float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

static inline float vec_dot_bf16_128(const __m512bh q_bh[4], const uint16_t* kb) {
  __m512 a = _mm512_dpbf16_ps(_mm512_setzero_ps(), q_bh[0], (__m512bh)_mm512_loadu_si512((const void*)(kb + 0)));
  a = _mm512_dpbf16_ps(a, q_bh[1], (__m512bh)_mm512_loadu_si512((const void*)(kb + 32)));
  a = _mm512_dpbf16_ps(a, q_bh[2], (__m512bh)_mm512_loadu_si512((const void*)(kb + 64)));
  a = _mm512_dpbf16_ps(a, q_bh[3], (__m512bh)_mm512_loadu_si512((const void*)(kb + 96)));
  return _mm512_reduce_add_ps(a);
}

static inline void vec_axpy_bf16_128(__m512 acc[8], const uint16_t* vb, float alpha) {
  __m512 va = _mm512_set1_ps(alpha);
  for (int i = 0; i < 8; ++i) {
    __m256i bv = _mm256_loadu_si256((const __m256i*)(vb + i * 16));
    __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
    acc[i] = _mm512_fmadd_ps(va, fv, acc[i]);
  }
}

static inline void unweighted_rmsnorm(const float* x, float* y, int n, float eps) {
  __m512 s = _mm512_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) { __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); }
  float ss = _mm512_reduce_add_ps(s);
  for (; i < n; ++i) ss += x[i] * x[i];
  float inv = 1.0f / sqrtf(ss / (float)n + eps);
  __m512 vinv = _mm512_set1_ps(inv);
  for (i = 0; i + 16 <= n; i += 16)
    _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
  for (; i < n; ++i) y[i] = x[i] * inv;
}

static inline void unweighted_rmsnorm_bf16(const float* x, uint16_t* y_bf16, int n, float eps) {
  __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    __m512 v0 = _mm512_loadu_ps(x + i);
    __m512 v1 = _mm512_loadu_ps(x + i + 16);
    s0 = _mm512_fmadd_ps(v0, v0, s0);
    s1 = _mm512_fmadd_ps(v1, v1, s1);
  }
  float ss = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
  for (; i < n; ++i) ss += x[i] * x[i];
  float inv = 1.0f / sqrtf(ss / (float)n + eps);
  __m512 vinv = _mm512_set1_ps(inv);
  for (i = 0; i + 32 <= n; i += 32) {
    __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv);
    __m512 hi = _mm512_mul_ps(_mm512_loadu_ps(x + i + 16), vinv);
    _mm512_storeu_si512((void*)(y_bf16 + i), (__m512i)_mm512_cvtne2ps_pbh(hi, lo));
  }
  for (; i < n; ++i) y_bf16[i] = f32_to_bf16(x[i] * inv);
}

static inline void rmsnorm_weighted(const float* x, const float* w, float* y, int n, float eps) {
  __m512 s = _mm512_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) { __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); }
  float ss = _mm512_reduce_add_ps(s);
  for (; i < n; ++i) ss += x[i] * x[i];
  float inv = 1.0f / sqrtf(ss / (float)n + eps);
  __m512 vinv = _mm512_set1_ps(inv);
  for (i = 0; i + 16 <= n; i += 16)
    _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i)));
  for (; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// =========================================================================
// Struct Definitions
// =========================================================================
typedef struct {
  size_t w_off;
  size_t w_len;
  int N, K;
  const float* su;
  const float* sv;
  const float* rs;
  const int32_t* w_sum;
} ink_lin_t;

typedef struct {
  uint16_t* down_bf16;
  uint16_t* forget_bf16;
  uint16_t* gain_bf16;
} ink_ctrl_t;

typedef struct {
  int is_local;
  const float* attn_res_q;
  const float* mlp_res_q;
  uint16_t* attn_res_q_bf16;
  uint16_t* mlp_res_q_bf16;
  const float* attn_norm;
  const float* q_input_norm;
  const float* k_input_norm;
  const float* v_input_norm;
  const float* mlp_norm;

  ink_lin_t wq_du;
  ink_lin_t gate_attn;
  ink_lin_t wk_dv;
  ink_lin_t wv_dv;
  ink_lin_t wo_ud_top;
  uint16_t* wo_ud_tail_bf16;

  const float* q_l2_scale;
  const float* rel_l2_scale;
  uint16_t* wr_du_bf16;
  float* rel_proj_pack; // [64 d-blocks][16 r][16 floats] -> zero 4KB L1D set aliasing!
  uint16_t* sink_proj_bf16;

  const float* k_sconv_w;
  const float* v_sconv_w;
  const float* k_sconv_static;
  const float* k_sconv_proj;
  const float* v_sconv_static;
  const float* v_sconv_proj;
  const float* attn_sconv_w;
  const float* mlp_sconv_w;
  float* k_sconv_w_t;
  float* v_sconv_w_t;
  float* attn_sconv_w_t;
  float* mlp_sconv_w_t;

  int has_ctrl;
  ink_ctrl_t ctrl_q, ctrl_k, ctrl_v, ctrl_mlp;

  uint16_t* router_w_bf16;
  const float* router_b;
  void* bo_moe;
  const uint8_t* moe_top_ptr;
  uint8_t* moe_tail_tr;
  const float* moe_scales;
  const int32_t* moe_wsum;
} ink_layer_t;

// Per-sequence slot state (Paged 16-token KV block table + contiguous 3.66 MiB ShortConv state!)
typedef struct {
  int pos;
  int n_blocks;
  int32_t block_table[INK_MAX_BLOCKS];
  float* conv_state; // [INK_CACHE_LAYERS * INK_CONV_FLOATS_PER_L]
} ink_slot_t;

// Helper pointer accessors inside flat per-slot conv_state:
// Per cache layer c: [conv_k(3*1024), conv_v(3*1024), conv_attn(3*2304), conv_mlp(3*2304)]
static inline float* slot_conv_k(float* base, int c)    { return base + (size_t)c * INK_CONV_FLOATS_PER_L + 0; }
static inline float* slot_conv_v(float* base, int c)    { return base + (size_t)c * INK_CONV_FLOATS_PER_L + 3 * INK_KV_DIM; }
static inline float* slot_conv_attn(float* base, int c) { return base + (size_t)c * INK_CONV_FLOATS_PER_L + 6 * INK_KV_DIM; }
static inline float* slot_conv_mlp(float* base, int c)  { return base + (size_t)c * INK_CONV_FLOATS_PER_L + 6 * INK_KV_DIM + 3 * INK_H; }

typedef struct {
  void* ctx;
  int max_seq;
  int num_kv_blocks; // total physical 16-token blocks in shared pool!

  int dense_vnni_max_m;
  int moe_vnni_max_m;
  int pf_npu_min_m;
  int lm_mode;
  int npu_moe_min_cnt;
  int npu_moe_max_ex;
  int npu_moe_feeders;
  int npu_moe_mode; // 0 = i8_pf512, 1 = zero-copy so4_pf256/512 + mega-fused SwiGLU!

  // Decode ELF handles
  void* ex_3072x2304;
  void* ex_1024x2304;
  void* ex_2048x3072;
  void* ex_2048x2304;
  void* ex_2048x1280;
  void* ex_100352x2304;

  // Turbo Prefill i8_pf512_128 ELF handles
  int has_i8_pf;
  void* pf_3072x2304;
  void* pf_1024x2304;
  void* pf_2048x3072;
  void* pf_2048x2304;
  void* pf_2048x1280;

  // Wave 6A On-NPU SO4-3.00 Prefill (M=256 & M=512 v2) ELF handles (ZERO CPU weight dequant!)
  int has_so4_pf;
  void* pf256_2048x2304;
  void* pf256_2048x1280;
  void* pf512_2048x2304;
  void* pf512_2048x1280;

  void* bo_dense;
  uint8_t* dense_ram;
  uint32_t cb_u32[2048] __attribute__((aligned(64)));

  int kt_map_2304[36];
  int kt_map_3072[48];
  int kt_map_1280[20];

  // Decode NPU DMA buffers
  void* lx_2304; size_t lx_2304_row_b; int dirty_2304;
  void* lx_3072; size_t lx_3072_row_b; int dirty_3072;
  void* lx_1280; size_t lx_1280_row_b; int dirty_1280;
  void* y_dec;   size_t y_dec_bytes;

  // Wave 6A On-NPU SO4 Prefill LUT+X DMA buffers (4 rows x [16K LUT + retained X])
  void* lx_pf256_2304[2]; size_t lx_pf256_2304_row_b;
  void* lx_pf256_1280[2]; size_t lx_pf256_1280_row_b;
  void* lx_pf512_2304[2]; size_t lx_pf512_2304_row_b;
  void* lx_pf512_1280[2]; size_t lx_pf512_1280_row_b;

  // Turbo Prefill i8_pf512_128 Double-Buffered DMA buffers
  void* w_i8_buf[2];
  void* x_i8_2304[2];
  void* x_i8_3072[2];
  void* y_pf_buf[2];

  // L2-hot per-thread scratch buffers
  int      max_thr;
  int8_t*  w_vnni_buf;
  uint8_t* x_u8_pf;
  uint8_t* x_u8_pf_qkv; // 4 x INK_MAX_CHUNK x INK_H for fused 64-task Q+G+K+V and 16-task K+V!
  int32_t* y_i32_pf;
  float*   thr_scores;  // max_thr x 12 x max_seq floats for 12Q/3-GQA vectorized 2-pass AVX-512 softmax!
  float*   sconv_dyn;   // INK_MAX_CHUNK x 32 floats for parallel dynamic sconv!

  // Per-thread L2-resident MoE buffers + heap-allocated routing tables (safe stack for INK_MAX_CHUNK=2048!)
  float*   moe_thr_gu;      // max_thr x INK_MOE_L2_MAX x INK_H
  uint8_t* moe_thr_x1;      // max_thr x INK_MOE_L2_MAX x INK_H
  uint8_t* moe_thr_x1_lin;  // max_thr x 8 x INK_H
  uint8_t* moe_thr_x2;      // max_thr x INK_MOE_L2_MAX x INK_I_MOE_PAD
  uint8_t* moe_thr_x2_lin;  // max_thr x 8 x INK_I_MOE_PAD
  int*     moe_exp_toks;    // INK_N_EXPERTS x INK_MAX_CHUNK
  int*     moe_exp_ks;      // INK_N_EXPERTS x INK_MAX_CHUNK
  int*     moe_top_idx;     // INK_MAX_CHUNK x INK_TOP_K
  float*   moe_top_w;       // INK_MAX_CHUNK x INK_TOP_K
  int*     moe_tok_out_slot;// INK_MAX_CHUNK x INK_TOP_K

  const uint16_t* embed_bf16;
  const float* embed_norm;
  const float* final_norm;
  const float* output_query;
  const float* msg_queries;
  uint16_t* output_query_bf16;
  uint16_t* msg_queries_bf16;
  ink_lin_t lm_head_0;
  ink_lin_t lm_head_1;

  ink_layer_t layers[INK_N_LAYERS];

  // Wave 6B-3: Global Paged 16-Token Block Symmetric INT8 KV Pool (2MB HugePages, 2x smaller RAM & 2x faster VNNI!)
  // Block index: idx = ((cache_idx * num_kv_blocks + pb) * INK_N_KV + kvh)
  uint32_t* kv_k_i8_pool;    // [slots][512] = [32 d-quads][16 tokens] (2048 B/blk)
  float*    kv_k_scale_pool; // [slots][16]  (64 B/blk)
  int32_t*  kv_k_bias_pool;  // [slots][16]  (64 B/blk = 128 * sum_d kq[d])
  uint32_t* kv_v_i8_pool;    // [slots][512] = [4 kquads][8 d16][16 lanes x 4B] (2048 B/blk)
  float*    kv_v_scale_pool; // [slots][16]  (64 B/blk)

  // Multi-slot state (8 independent concurrent sequences!)
  ink_slot_t slots[INK_MAX_SLOTS];
  // Speculative decode ShortConv rollback history (8 post-token states = 29 MiB!)
  float* spec_conv_hist[8];
  int    spec_old_pos;
  int    spec_slot;

  // Mid-chunk ShortConv prefix-cache snapshots (up to 8 simultaneous zero-overhead captures per pass!)
  #define INK_MAX_SNAPS 8
  int    n_snaps_cur;
  int    snap_m_cur[INK_MAX_SNAPS];
  float* snap_conv_dst[INK_MAX_SNAPS];

  // Wave 6C-1: Multi-slot batched prefill descriptors (n_segs_cur == 0 for single-slot/batch/spec)
  int    n_segs_cur;
  int    seg_slot_cur[INK_MAX_SLOTS];
  int    seg_m0_cur[INK_MAX_SLOTS];
  int    seg_len_cur[INK_MAX_SLOTS];
  int    seg_n_snaps_cur[INK_MAX_SLOTS];
  int    seg_snap_m_cur[INK_MAX_SLOTS][INK_MAX_SNAPS];
  float* seg_snap_dst_cur[INK_MAX_SLOTS][INK_MAX_SNAPS];

  // Pre-allocated forward scratch buffers
  float* h_cur;
  float* h_nxt;
  float* pre_loop_h;
  uint16_t* prev_pass_h;
  uint16_t* prev_pass_blk;
  uint16_t* blk_pool[8];
  float* msg_buf;
  float* sc_q_in;
  float* sc_k_in;
  float* sc_v_in;
  float* sc_Q;
  float* sc_K;
  float* sc_V;
  float* sc_gate;
  float* sc_aout;
  float* sc_min;
  float* sc_mout;
  float* ex_gu;
  float* ex_out;
  float* all_logits; // [8 * 2 * INK_LM_HALF_N] for batched lm_head M=1..8!
  uint16_t* q_in_bf16;

  float*   moe_fused_gu;
  float*   moe_fused_act;
  float*   moe_fused_out;
  uint8_t* moe_x_slab;
  uint8_t* moe_x_lin;

  double t_dense;
  double t_attn;
  double t_moe;
  double t_lm;
  double t_misc;
  double t_npu;
  long long npu_dispatches;
} ink_engine_t;

// =========================================================================
// Zero-STLF Register SO4 Decode + Background NPU i8 Dequantizer
// =========================================================================
static const int8_t INK_ROT1_EARLY[64] __attribute__((aligned(64))) = {
  63, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
  15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,
  31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,
  47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62
};

#define INK_DEQ_B64_REG(B64, SGN32, CB, ROT1, V7, VZERO, V0, V1, V2, V3) do { \
  __m512i _vb = _mm512_loadu_si512((const void*)(B64)); \
  __m512i _vp = _mm512_and_si512(_mm512_permutexvar_epi8((ROT1), _vb), (V7)); \
  __m512i _ilo = _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(_vp)), 8), \
                                 _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_vb))); \
  __m512i _ihi = _mm512_or_si512(_mm512_slli_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(_vp, 1)), 8), \
                                 _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(_vb, 1))); \
  __m128i _x0, _x1; uint64_t _a, _b, _c, _d, _m64; __m128i _r0, _r1, _r2, _r3; \
  _x0 = _mm512_extracti32x4_epi32(_ilo, 0); _x1 = _mm512_extracti32x4_epi32(_ilo, 1); \
  _a=(uint64_t)_mm_cvtsi128_si64(_x0); _b=(uint64_t)_mm_extract_epi64(_x0,1); _c=(uint64_t)_mm_cvtsi128_si64(_x1); _d=(uint64_t)_mm_extract_epi64(_x1,1); \
  _r0=_mm_set_epi32((int)(CB)[_a>>48],(int)(CB)[(_a>>32)&0xFFFF],(int)(CB)[(_a>>16)&0xFFFF],(int)(CB)[_a&0xFFFF]); \
  _r1=_mm_set_epi32((int)(CB)[_b>>48],(int)(CB)[(_b>>32)&0xFFFF],(int)(CB)[(_b>>16)&0xFFFF],(int)(CB)[_b&0xFFFF]); \
  _r2=_mm_set_epi32((int)(CB)[_c>>48],(int)(CB)[(_c>>32)&0xFFFF],(int)(CB)[(_c>>16)&0xFFFF],(int)(CB)[_c&0xFFFF]); \
  _r3=_mm_set_epi32((int)(CB)[_d>>48],(int)(CB)[(_d>>32)&0xFFFF],(int)(CB)[(_d>>16)&0xFFFF],(int)(CB)[_d&0xFFFF]); \
  (V0)=_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(_r0),_r1,1),_r2,2),_r3,3); \
  memcpy(&_m64,(SGN32)+0,8); (V0)=_mm512_mask_sub_epi8((V0),(__mmask64)_m64,(VZERO),(V0)); \
  _x0 = _mm512_extracti32x4_epi32(_ilo, 2); _x1 = _mm512_extracti32x4_epi32(_ilo, 3); \
  _a=(uint64_t)_mm_cvtsi128_si64(_x0); _b=(uint64_t)_mm_extract_epi64(_x0,1); _c=(uint64_t)_mm_cvtsi128_si64(_x1); _d=(uint64_t)_mm_extract_epi64(_x1,1); \
  _r0=_mm_set_epi32((int)(CB)[_a>>48],(int)(CB)[(_a>>32)&0xFFFF],(int)(CB)[(_a>>16)&0xFFFF],(int)(CB)[_a&0xFFFF]); \
  _r1=_mm_set_epi32((int)(CB)[_b>>48],(int)(CB)[(_b>>32)&0xFFFF],(int)(CB)[(_b>>16)&0xFFFF],(int)(CB)[_b&0xFFFF]); \
  _r2=_mm_set_epi32((int)(CB)[_c>>48],(int)(CB)[(_c>>32)&0xFFFF],(int)(CB)[(_c>>16)&0xFFFF],(int)(CB)[_c&0xFFFF]); \
  _r3=_mm_set_epi32((int)(CB)[_d>>48],(int)(CB)[(_d>>32)&0xFFFF],(int)(CB)[(_d>>16)&0xFFFF],(int)(CB)[_d&0xFFFF]); \
  (V1)=_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(_r0),_r1,1),_r2,2),_r3,3); \
  memcpy(&_m64,(SGN32)+8,8); (V1)=_mm512_mask_sub_epi8((V1),(__mmask64)_m64,(VZERO),(V1)); \
  _x0 = _mm512_extracti32x4_epi32(_ihi, 0); _x1 = _mm512_extracti32x4_epi32(_ihi, 1); \
  _a=(uint64_t)_mm_cvtsi128_si64(_x0); _b=(uint64_t)_mm_extract_epi64(_x0,1); _c=(uint64_t)_mm_cvtsi128_si64(_x1); _d=(uint64_t)_mm_extract_epi64(_x1,1); \
  _r0=_mm_set_epi32((int)(CB)[_a>>48],(int)(CB)[(_a>>32)&0xFFFF],(int)(CB)[(_a>>16)&0xFFFF],(int)(CB)[_a&0xFFFF]); \
  _r1=_mm_set_epi32((int)(CB)[_b>>48],(int)(CB)[(_b>>32)&0xFFFF],(int)(CB)[(_b>>16)&0xFFFF],(int)(CB)[_b&0xFFFF]); \
  _r2=_mm_set_epi32((int)(CB)[_c>>48],(int)(CB)[(_c>>32)&0xFFFF],(int)(CB)[(_c>>16)&0xFFFF],(int)(CB)[_c&0xFFFF]); \
  _r3=_mm_set_epi32((int)(CB)[_d>>48],(int)(CB)[(_d>>32)&0xFFFF],(int)(CB)[(_d>>16)&0xFFFF],(int)(CB)[_d&0xFFFF]); \
  (V2)=_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(_r0),_r1,1),_r2,2),_r3,3); \
  memcpy(&_m64,(SGN32)+16,8); (V2)=_mm512_mask_sub_epi8((V2),(__mmask64)_m64,(VZERO),(V2)); \
  _x0 = _mm512_extracti32x4_epi32(_ihi, 2); _x1 = _mm512_extracti32x4_epi32(_ihi, 3); \
  _a=(uint64_t)_mm_cvtsi128_si64(_x0); _b=(uint64_t)_mm_extract_epi64(_x0,1); _c=(uint64_t)_mm_cvtsi128_si64(_x1); _d=(uint64_t)_mm_extract_epi64(_x1,1); \
  _r0=_mm_set_epi32((int)(CB)[_a>>48],(int)(CB)[(_a>>32)&0xFFFF],(int)(CB)[(_a>>16)&0xFFFF],(int)(CB)[_a&0xFFFF]); \
  _r1=_mm_set_epi32((int)(CB)[_b>>48],(int)(CB)[(_b>>32)&0xFFFF],(int)(CB)[(_b>>16)&0xFFFF],(int)(CB)[_b&0xFFFF]); \
  _r2=_mm_set_epi32((int)(CB)[_c>>48],(int)(CB)[(_c>>32)&0xFFFF],(int)(CB)[(_c>>16)&0xFFFF],(int)(CB)[_c&0xFFFF]); \
  _r3=_mm_set_epi32((int)(CB)[_d>>48],(int)(CB)[(_d>>32)&0xFFFF],(int)(CB)[(_d>>16)&0xFFFF],(int)(CB)[_d&0xFFFF]); \
  (V3)=_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(_r0),_r1,1),_r2,2),_r3,3); \
  memcpy(&_m64,(SGN32)+24,8); (V3)=_mm512_mask_sub_epi8((V3),(__mmask64)_m64,(VZERO),(V3)); \
} while(0)

// 16-Core OpenMP SO4->INT8 Dequantizer (Supports Split-N: N_npu <= N_total!)
static void ink_dequant_slab_k128_omp_ex(
    const ink_engine_t* e, const uint8_t* __restrict__ so4_src, int N_npu, int N_total, int K, int slot
) {
  const uint32_t* __restrict__ cb_u32 = e->cb_u32;
  int8_t* __restrict__ i8_dst = (int8_t*)xdna_buf_ptr(e->w_i8_buf[slot]);
  int n_passes_512 = N_npu / 512;
  int src_passes_512 = N_total / 512;
  int k_tiles = K / 64;
  int aligned64 = (((uintptr_t)i8_dst & 63u) == 0);
  int np1024_tot = n_passes_512 >> 1;
  size_t k128_tiles = (size_t)k_tiles >> 1;
  size_t col_pairs = (size_t)n_passes_512 * k128_tiles;
  size_t n_pairs = 8 * col_pairs;

  #pragma omp parallel
  {
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i rot1  = _mm512_load_si512((const void*)INK_ROT1_EARLY);
    const __m512i v7    = _mm512_set1_epi8(7);
    #pragma omp for schedule(static)
    for (size_t pair_i = 0; pair_i < n_pairs; ++pair_i) {
      size_t col   = pair_i / col_pairs;
      size_t rem   = pair_i - col * col_pairs;
      size_t np512 = rem / k128_tiles;
      size_t k128  = rem - np512 * k128_tiles;
      size_t dst_ti = ((col * (size_t)np1024_tot + (np512 >> 1)) * k128_tiles + k128) * 2 + (np512 & 1);
      int8_t* dst_tile = i8_dst + dst_ti * 8192;
      size_t ti_base = (col * (size_t)src_passes_512 + np512) * (size_t)k_tiles + k128 * 2;

      for (int sub = 0; sub < 2; ++sub) {
        const uint8_t* src_tile = so4_src + (ti_base + (size_t)sub) * 1536;
        _mm_prefetch((const char*)(src_tile + 1536), _MM_HINT_T0);
        int k8_base = sub << 3;
        for (int pi = 0; pi < 8; ++pi) {
          int nh = pi >> 2, kp = pi & 3;
          const uint8_t* p = src_tile + pi * 192;
          for (int hi = 0; hi < 2; ++hi) {
            int k8 = k8_base + (kp << 1) + hi;
            __m512i vs[4];
            INK_DEQ_B64_REG(p + hi * 64, p + 128 + hi * 32, cb_u32, rot1, v7, vzero, vs[0], vs[1], vs[2], vs[3]);
            for (int ns = 0; ns < 4; ++ns) {
              int nb = (nh << 1) + (ns >> 1), wh = ns & 1;
              int8_t* out64 = dst_tile + (size_t)((((nb << 4) + k8) << 1) | wh) * 64;
              if (aligned64) _mm512_stream_si512((__m512i*)out64, vs[ns]);
              else           _mm512_storeu_si512((void*)out64, vs[ns]);
            }
          }
        }
      }
      _mm_sfence();
      for (size_t o = 0; o < 8192; o += 64) _mm_clflushopt((void*)(dst_tile + o));
    }
    _mm_sfence();
  }
}

static inline void ink_dequant_slab_k128_omp(
    const ink_engine_t* e, const uint8_t* __restrict__ so4_src, int N, int K, int slot
) {
  ink_dequant_slab_k128_omp_ex(e, so4_src, N, N, K, slot);
}

// =========================================================================
// 16+ TOP/s Inline-ASM Zen 5 6x4 VNNI + L2-Resident Fused b128 Kernel
// =========================================================================
static const int8_t INK_TR_VNNI8X8[64] __attribute__((aligned(64))) = {
   0, 8,16,24,  1, 9,17,25,  2,10,18,26,  3,11,19,27,
   4,12,20,28,  5,13,21,29,  6,14,22,30,  7,15,23,31,
  32,40,48,56, 33,41,49,57, 34,42,50,58, 35,43,51,59,
  36,44,52,60, 37,45,53,61, 38,46,54,62, 39,47,55,63
};

static inline void ink_z5_vnni_6x4_u4(
    const uint8_t* x0, const uint8_t* x1, const uint8_t* x2,
    const uint8_t* x3, const uint8_t* x4, const uint8_t* x5,
    const int8_t* wp, const int32_t* wsum_p,
    int32_t* y0, size_t y_stride, int k4_tot
) {
  size_t k16_cnt = (size_t)(k4_tot >> 2);
  __asm__ __volatile__ (
    "vpxord %%zmm8,  %%zmm8,  %%zmm8\n\t"  "vpxord %%zmm9,  %%zmm9,  %%zmm9\n\t"
    "vpxord %%zmm10, %%zmm10, %%zmm10\n\t" "vpxord %%zmm11, %%zmm11, %%zmm11\n\t"
    "vpxord %%zmm12, %%zmm12, %%zmm12\n\t" "vpxord %%zmm13, %%zmm13, %%zmm13\n\t"
    "vpxord %%zmm14, %%zmm14, %%zmm14\n\t" "vpxord %%zmm15, %%zmm15, %%zmm15\n\t"
    "vpxord %%zmm16, %%zmm16, %%zmm16\n\t" "vpxord %%zmm17, %%zmm17, %%zmm17\n\t"
    "vpxord %%zmm18, %%zmm18, %%zmm18\n\t" "vpxord %%zmm19, %%zmm19, %%zmm19\n\t"
    "vpxord %%zmm20, %%zmm20, %%zmm20\n\t" "vpxord %%zmm21, %%zmm21, %%zmm21\n\t"
    "vpxord %%zmm22, %%zmm22, %%zmm22\n\t" "vpxord %%zmm23, %%zmm23, %%zmm23\n\t"
    "vpxord %%zmm24, %%zmm24, %%zmm24\n\t" "vpxord %%zmm25, %%zmm25, %%zmm25\n\t"
    "vpxord %%zmm26, %%zmm26, %%zmm26\n\t" "vpxord %%zmm27, %%zmm27, %%zmm27\n\t"
    "vpxord %%zmm28, %%zmm28, %%zmm28\n\t" "vpxord %%zmm29, %%zmm29, %%zmm29\n\t"
    "vpxord %%zmm30, %%zmm30, %%zmm30\n\t" "vpxord %%zmm31, %%zmm31, %%zmm31\n\t"
    ".p2align 5\n\t"
    "1:\n\t"
    "vmovdqa64    0(%[wp]), %%zmm4\n\t" "vmovdqa64   64(%[wp]), %%zmm5\n\t"
    "vmovdqa64  128(%[wp]), %%zmm6\n\t" "vmovdqa64  192(%[wp]), %%zmm7\n\t"
    "vpbroadcastd  0(%[x0]), %%zmm0\n\t" "vpbroadcastd  0(%[x1]), %%zmm1\n\t" "vpbroadcastd  0(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd  0(%[x3]), %%zmm0\n\t" "vpbroadcastd  0(%[x4]), %%zmm1\n\t" "vpbroadcastd  0(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    "vmovdqa64  256(%[wp]), %%zmm4\n\t" "vmovdqa64  320(%[wp]), %%zmm5\n\t"
    "vmovdqa64  384(%[wp]), %%zmm6\n\t" "vmovdqa64  448(%[wp]), %%zmm7\n\t"
    "vpbroadcastd  4(%[x0]), %%zmm0\n\t" "vpbroadcastd  4(%[x1]), %%zmm1\n\t" "vpbroadcastd  4(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd  4(%[x3]), %%zmm0\n\t" "vpbroadcastd  4(%[x4]), %%zmm1\n\t" "vpbroadcastd  4(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    "vmovdqa64  512(%[wp]), %%zmm4\n\t" "vmovdqa64  576(%[wp]), %%zmm5\n\t"
    "vmovdqa64  640(%[wp]), %%zmm6\n\t" "vmovdqa64  704(%[wp]), %%zmm7\n\t"
    "vpbroadcastd  8(%[x0]), %%zmm0\n\t" "vpbroadcastd  8(%[x1]), %%zmm1\n\t" "vpbroadcastd  8(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd  8(%[x3]), %%zmm0\n\t" "vpbroadcastd  8(%[x4]), %%zmm1\n\t" "vpbroadcastd  8(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    "vmovdqa64  768(%[wp]), %%zmm4\n\t" "vmovdqa64  832(%[wp]), %%zmm5\n\t"
    "vmovdqa64  896(%[wp]), %%zmm6\n\t" "vmovdqa64  960(%[wp]), %%zmm7\n\t"
    "vpbroadcastd 12(%[x0]), %%zmm0\n\t" "vpbroadcastd 12(%[x1]), %%zmm1\n\t" "vpbroadcastd 12(%[x2]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm8\n\t"  "vpdpbusd %%zmm5, %%zmm0, %%zmm9\n\t"  "vpdpbusd %%zmm6, %%zmm0, %%zmm10\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm11\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm12\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm13\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm14\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm15\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm16\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm17\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm18\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm19\n\t"
    "vpbroadcastd 12(%[x3]), %%zmm0\n\t" "vpbroadcastd 12(%[x4]), %%zmm1\n\t" "vpbroadcastd 12(%[x5]), %%zmm2\n\t"
    "vpdpbusd %%zmm4, %%zmm0, %%zmm20\n\t" "vpdpbusd %%zmm5, %%zmm0, %%zmm21\n\t" "vpdpbusd %%zmm6, %%zmm0, %%zmm22\n\t" "vpdpbusd %%zmm7, %%zmm0, %%zmm23\n\t"
    "vpdpbusd %%zmm4, %%zmm1, %%zmm24\n\t" "vpdpbusd %%zmm5, %%zmm1, %%zmm25\n\t" "vpdpbusd %%zmm6, %%zmm1, %%zmm26\n\t" "vpdpbusd %%zmm7, %%zmm1, %%zmm27\n\t"
    "vpdpbusd %%zmm4, %%zmm2, %%zmm28\n\t" "vpdpbusd %%zmm5, %%zmm2, %%zmm29\n\t" "vpdpbusd %%zmm6, %%zmm2, %%zmm30\n\t" "vpdpbusd %%zmm7, %%zmm2, %%zmm31\n\t"
    "add $1024, %[wp]\n\t"
    "add $16, %[x0]\n\t" "add $16, %[x1]\n\t" "add $16, %[x2]\n\t"
    "add $16, %[x3]\n\t" "add $16, %[x4]\n\t" "add $16, %[x5]\n\t"
    "dec %[kc]\n\t"
    "jnz 1b\n\t"
    "vpslld $7,   0(%[ws]), %%zmm4\n\t" "vpslld $7,  64(%[ws]), %%zmm5\n\t"
    "vpslld $7, 128(%[ws]), %%zmm6\n\t" "vpslld $7, 192(%[ws]), %%zmm7\n\t"
    "vpsubd %%zmm4, %%zmm8,  %%zmm8\n\t"  "vmovdqu32 %%zmm8,    0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm9,  %%zmm9\n\t"  "vmovdqu32 %%zmm9,   64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm10, %%zmm10\n\t" "vmovdqu32 %%zmm10, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm11, %%zmm11\n\t" "vmovdqu32 %%zmm11, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm12, %%zmm12\n\t" "vmovdqu32 %%zmm12,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm13, %%zmm13\n\t" "vmovdqu32 %%zmm13,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm14, %%zmm14\n\t" "vmovdqu32 %%zmm14, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm15, %%zmm15\n\t" "vmovdqu32 %%zmm15, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm16, %%zmm16\n\t" "vmovdqu32 %%zmm16,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm17, %%zmm17\n\t" "vmovdqu32 %%zmm17,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm18, %%zmm18\n\t" "vmovdqu32 %%zmm18, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm19, %%zmm19\n\t" "vmovdqu32 %%zmm19, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm20, %%zmm20\n\t" "vmovdqu32 %%zmm20,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm21, %%zmm21\n\t" "vmovdqu32 %%zmm21,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm22, %%zmm22\n\t" "vmovdqu32 %%zmm22, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm23, %%zmm23\n\t" "vmovdqu32 %%zmm23, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm24, %%zmm24\n\t" "vmovdqu32 %%zmm24,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm25, %%zmm25\n\t" "vmovdqu32 %%zmm25,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm26, %%zmm26\n\t" "vmovdqu32 %%zmm26, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm27, %%zmm27\n\t" "vmovdqu32 %%zmm27, 192(%[y])\n\t"
    "add %[ys], %[y]\n\t"
    "vpsubd %%zmm4, %%zmm28, %%zmm28\n\t" "vmovdqu32 %%zmm28,   0(%[y])\n\t"
    "vpsubd %%zmm5, %%zmm29, %%zmm29\n\t" "vmovdqu32 %%zmm29,  64(%[y])\n\t"
    "vpsubd %%zmm6, %%zmm30, %%zmm30\n\t" "vmovdqu32 %%zmm30, 128(%[y])\n\t"
    "vpsubd %%zmm7, %%zmm31, %%zmm31\n\t" "vmovdqu32 %%zmm31, 192(%[y])\n\t"
    : [wp]"+r"(wp), [x0]"+r"(x0), [x1]"+r"(x1), [x2]"+r"(x2),
      [x3]"+r"(x3), [x4]"+r"(x4), [x5]"+r"(x5), [kc]"+r"(k16_cnt), [y]"+r"(y0)
    : [ws]"r"(wsum_p), [ys]"r"(y_stride)
    : "zmm0","zmm1","zmm2","zmm4","zmm5","zmm6","zmm7",
      "zmm8","zmm9","zmm10","zmm11","zmm12","zmm13","zmm14","zmm15",
      "zmm16","zmm17","zmm18","zmm19","zmm20","zmm21","zmm22","zmm23",
      "zmm24","zmm25","zmm26","zmm27","zmm28","zmm29","zmm30","zmm31",
      "cc","memory"
  );
}

static inline void ink_l2_fused_b128_ex(
    const ink_engine_t* e,
    const uint8_t* slab, const uint8_t* tail_tr,
    int N_top, int K,
    const int32_t* wsum, const float* rs, const float* sv,
    int b128,
    const uint8_t* X_u8, const float* sx, int M,
    int out_stride, float* y_out,
    int8_t* w_loc, int32_t* y_loc,
    int use_nt_out
) {
  const uint32_t* cb_u32 = e->cb_u32;
  int n_passes_512 = N_top / 512;
  int k_tiles = K / 64;
  int k4_tot = k_tiles * 16;
  int nb8 = K / 8;
  const int* kt_map = (K == 2304) ? e->kt_map_2304 : ((K == 3072) ? e->kt_map_3072 : e->kt_map_1280);
  const __m512i tr_vnni = _mm512_load_si512((const void*)INK_TR_VNNI8X8);
  const __m512i rot1    = _mm512_load_si512((const void*)INK_ROT1_EARLY);
  const __m512i v7      = _mm512_set1_epi8(7);
  const __m512i vzero   = _mm512_setzero_si512();
  const size_t y_stride = 128 * sizeof(int32_t);
  int n64_top = N_top / 64;

  for (int half = 0; half < 2; ++half) {
    int n64 = b128 * 2 + half;
    if (n64 < n64_top) {
      int np512 = n64 >> 3, col = n64 & 7;
      const uint8_t* p_cur = slab + (size_t)(col * n_passes_512 + np512) * (size_t)k_tiles * 1536;
      for (int io = 0; io < k_tiles; ++io) {
        _mm_prefetch((const char*)(p_cur + 1536), _MM_HINT_T0);
        _mm_prefetch((const char*)(p_cur + 3072), _MM_HINT_T0);
        for (int pi = 0; pi < 8; ++pi) {
          int nh = pi >> 2, kp = pi & 3;
          const uint8_t* p = p_cur + pi * 192;
          for (int hi = 0; hi < 2; ++hi) {
            size_t k4_lo = (size_t)io * 16 + (size_t)(kp * 2 + hi) * 2;
            int8_t* dst_lo = w_loc + k4_lo * 256;
            int8_t* dst_hi = dst_lo + 256;
            __m512i vs[4];
            INK_DEQ_B64_REG(p + hi * 64, p + 128 + hi * 32, cb_u32, rot1, v7, vzero, vs[0], vs[1], vs[2], vs[3]);
            for (int ns = 0; ns < 4; ++ns) {
              __m512i vp = _mm512_permutexvar_epi8(tr_vnni, vs[ns]);
              size_t noff = (size_t)(nh * 32 + ns * 8) * 4;
              _mm256_store_si256((__m256i*)(dst_lo + noff), _mm512_castsi512_si256(vp));
              _mm256_store_si256((__m256i*)(dst_hi + noff), _mm512_extracti64x4_epi64(vp, 1));
            }
          }
        }
        p_cur += 1536;
      }
    } else {
      int tn = n64 - n64_top;
      int tb = tn >> 1, dni_base = (tn & 1) * 2;
      const uint8_t* tb_base = tail_tr + (size_t)tb * (size_t)nb8 * 384;
      for (int io = 0; io < k_tiles; ++io) {
        int kt = kt_map[io];
        for (int kb8 = 0; kb8 < 8; ++kb8) {
          const uint8_t* row_kb = tb_base + (size_t)(kt * 8 + kb8) * 384;
          size_t k4_lo = (size_t)io * 16 + (size_t)kb8 * 2;
          int8_t* dst_lo = w_loc + k4_lo * 256;
          int8_t* dst_hi = dst_lo + 256;
          for (int dd = 0; dd < 2; ++dd) {
            const uint8_t* blk = row_kb + (size_t)(dni_base + dd) * 96;
            __m512i vs[4];
            INK_DEQ_B64_REG(blk, blk + 64, cb_u32, rot1, v7, vzero, vs[0], vs[1], vs[2], vs[3]);
            for (int ns = 0; ns < 4; ++ns) {
              __m512i vp = _mm512_permutexvar_epi8(tr_vnni, vs[ns]);
              size_t noff = (size_t)(dd * 32 + ns * 8) * 4;
              _mm256_store_si256((__m256i*)(dst_lo + noff), _mm512_castsi512_si256(vp));
              _mm256_store_si256((__m256i*)(dst_hi + noff), _mm512_extracti64x4_epi64(vp, 1));
            }
          }
        }
      }
    }

    const int32_t* wsum_p = wsum + n64 * 64;
    int32_t* y_half = y_loc + half * 64;
    int m0 = 0;
    for (; m0 + 6 <= M; m0 += 6) {
      ink_z5_vnni_6x4_u4(
          X_u8 + (size_t)(m0 + 0) * K, X_u8 + (size_t)(m0 + 1) * K, X_u8 + (size_t)(m0 + 2) * K,
          X_u8 + (size_t)(m0 + 3) * K, X_u8 + (size_t)(m0 + 4) * K, X_u8 + (size_t)(m0 + 5) * K,
          w_loc, wsum_p, y_half + (size_t)m0 * 128, y_stride, k4_tot);
    }
    int rem = M - m0;
    if (rem >= 2) {
      int32_t y_pad[6 * 64] __attribute__((aligned(64)));
      const uint8_t* xp0 = X_u8 + (size_t)(m0 + 0) * K;
      const uint8_t* xp1 = X_u8 + (size_t)(m0 + 1) * K;
      const uint8_t* xp2 = X_u8 + (size_t)(m0 + (rem > 2 ? 2 : 0)) * K;
      const uint8_t* xp3 = X_u8 + (size_t)(m0 + (rem > 3 ? 3 : 0)) * K;
      const uint8_t* xp4 = X_u8 + (size_t)(m0 + (rem > 4 ? 4 : 0)) * K;
      ink_z5_vnni_6x4_u4(xp0, xp1, xp2, xp3, xp4, xp0, w_loc, wsum_p, y_pad, 64 * sizeof(int32_t), k4_tot);
      for (int r = 0; r < rem; ++r)
        memcpy(y_half + (size_t)(m0 + r) * 128, y_pad + (size_t)r * 64, 64 * sizeof(int32_t));
    } else if (rem == 1) {
      __m512i ws0 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p +  0)), 7);
      __m512i ws1 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p + 16)), 7);
      __m512i ws2 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p + 32)), 7);
      __m512i ws3 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_p + 48)), 7);
      __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
      const int32_t* xp = (const int32_t*)(X_u8 + (size_t)m0 * K);
      const int8_t* wp = w_loc;
      for (int k = 0; k < k4_tot; ++k, wp += 256) {
        __m512i vx = _mm512_set1_epi32(xp[k]);
        a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_load_si512((const void*)(wp +   0)));
        a1 = _mm512_dpbusd_epi32(a1, vx, _mm512_load_si512((const void*)(wp +  64)));
        a2 = _mm512_dpbusd_epi32(a2, vx, _mm512_load_si512((const void*)(wp + 128)));
        a3 = _mm512_dpbusd_epi32(a3, vx, _mm512_load_si512((const void*)(wp + 192)));
      }
      int32_t* dst = y_half + (size_t)m0 * 128;
      _mm512_store_si512((void*)(dst +  0), _mm512_sub_epi32(a0, ws0));
      _mm512_store_si512((void*)(dst + 16), _mm512_sub_epi32(a1, ws1));
      _mm512_store_si512((void*)(dst + 32), _mm512_sub_epi32(a2, ws2));
      _mm512_store_si512((void*)(dst + 48), _mm512_sub_epi32(a3, ws3));
    }
  }

  int n_base = b128 * 128;
  const float* rs_p = rs + n_base;
  const float* sv_p = sv + n_base;
  const float inv32 = 1.0f / 32.0f;
  __m512 rs_v[8], sv_v[8];
  for (int i = 0; i < 8; ++i) {
    rs_v[i] = _mm512_loadu_ps(rs_p + i * 16);
    sv_v[i] = _mm512_loadu_ps(sv_p + i * 16);
  }
  int do_nt = (use_nt_out && (((uintptr_t)(y_out + n_base) & 63u) == 0) && ((out_stride & 15) == 0)) ? 1 : 0;
  for (int m = 0; m < M; ++m) {
    __m512 vsc = _mm512_set1_ps(sx[m] * inv32);
    const int32_t* ym = y_loc + (size_t)m * 128;
    __m512 v[8];
    for (int vi = 0; vi < 8; ++vi)
      v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512((const void*)(ym + vi * 16))), _mm512_mul_ps(rs_v[vi], vsc));
    ink_fwht128_regs(v);
    float* dst_m = y_out + (size_t)m * out_stride + n_base;
    if (do_nt) {
      for (int i = 0; i < 8; ++i) _mm512_stream_ps(dst_m + i * 16, _mm512_mul_ps(v[i], sv_v[i]));
    } else {
      for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst_m + i * 16, _mm512_mul_ps(v[i], sv_v[i]));
    }
  }
}

static inline void ink_l2_fused_b128(
    const ink_engine_t* e,
    const uint8_t* slab, const uint8_t* tail_tr,
    int N_top, int K,
    const int32_t* wsum, const float* rs, const float* sv,
    int b128,
    const uint8_t* X_u8, const float* sx, int M,
    int out_stride, float* y_out,
    int8_t* w_loc, int32_t* y_loc
) {
  ink_l2_fused_b128_ex(e, slab, tail_tr, N_top, K, wsum, rs, sv, b128, X_u8, sx, M, out_stride, y_out, w_loc, y_loc, 0);
}

// =========================================================================
// XDNA2 NPU i8_pf512_128 X-Pack & Y-Unpack (30 TOP/s!)
// =========================================================================
// Direct-Stream XDNA2 NPU i8_pf512_128 X-Pack (ZERO DRAM read-back memcpy + Unscaled FWHT-128 + Optional Split-N x_u8!)
static void ink_pf_pack_x_i8_ex(
    ink_engine_t* e, const float* x_in, const float* su,
    int M, int N, int K, void* x_dma_buf, float* sx_out, uint8_t* x_u8_slab_out
) {
  const int* kt_map = (K == 2304) ? e->kt_map_2304 : ((K == 3072) ? e->kt_map_3072 : e->kt_map_1280);
  int k_tiles = K / 64;
  size_t pass_b = (size_t)k_tiles * 8192;
  int n_passes = N / 1024;
  int x_reps = (K <= 2048) ? 1 : n_passes;
  size_t row_b = (size_t)x_reps * pass_b;
  uint8_t* lx_ptr = (uint8_t*)xdna_buf_ptr(x_dma_buf);
  int use_nt = (((uintptr_t)lx_ptr & 63u) == 0) ? 1 : 0;
  int active_rows = (M + 127) / 128; if (active_rows > 4) active_rows = 4;

  #pragma omp parallel
  {
    #pragma omp for collapse(2) schedule(dynamic, 1) nowait
    for (int r = 0; r < active_rows; ++r) {
      for (int mb = 0; mb < 16; ++mb) {
        int8_t* row_dst = (int8_t*)(lx_ptr + (size_t)r * row_b);
        int tm0 = r * 128 + mb * 8;
        if (tm0 >= M) {
          __m512i vz = _mm512_setzero_si512();
          size_t mb_off = (size_t)(mb >> 1) * 2048 + (size_t)(mb & 1) * 64;
          for (int io = 0; io < k_tiles; ++io) {
            size_t base_off = (size_t)(io >> 1) * 16384 + mb_off + (size_t)((io & 1) << 3) * 128;
            for (int p = 0; p < x_reps; ++p) {
              int8_t* d = row_dst + (size_t)p * pass_b + base_off;
              if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 128), vz); }
              else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(d + kb * 128), vz); }
            }
          }
          continue;
        }
        int cnt = M - tm0; if (cnt > 8) cnt = 8;
        int8_t xq8[8][3072] __attribute__((aligned(64)));
        const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
        for (int dm = 0; dm < cnt; ++dm) {
          int m = tm0 + dm;
          float xrot[3072] __attribute__((aligned(64)));
          const float* xm = x_in + (size_t)m * K;
          __m512 vmax = _mm512_setzero_ps();
          for (int b = 0; b < K; b += 128) {
            __m512 v[8];
            for (int i = 0; i < 8; ++i)
              v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i * 16), _mm512_loadu_ps(su + b + i * 16));
            ink_fwht128_unscaled_regs(v);
            for (int i = 0; i < 8; ++i) {
              _mm512_store_ps(xrot + b + i * 16, v[i]);
              vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
            }
          }
          float amax = _mm512_reduce_max_ps(vmax);
          float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
          sx_out[m] = sx_u * 0.08838834764831845f;
          __m512 vinv = _mm512_set1_ps(1.0f / sx_u);
          for (int k = 0; k < K; k += 16) {
            __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
            _mm_storeu_si128((__m128i*)(xq8[dm] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
          }
          if (x_u8_slab_out) {
            const __m512i v128 = _mm512_set1_epi8((char)128);
            uint8_t* dst_s = x_u8_slab_out + (size_t)m * K;
            for (int io = 0; io < k_tiles; ++io)
              _mm512_store_si512((void*)(dst_s + io * 64), _mm512_add_epi8(_mm512_load_si512((const void*)(xq8[dm] + kt_map[io] * 64)), v128));
          }
        }
        for (int dm = cnt; dm < 8; ++dm) memset(xq8[dm], 0, (size_t)K);
        for (int io = 0; io < k_tiles; ++io) {
          int kt = kt_map[io];
          size_t base_off = (size_t)(io >> 1) * 16384 + (size_t)(mb >> 1) * 2048
                          + (size_t)((io & 1) << 3) * 128 + (size_t)(mb & 1) * 64;
          __m512i rr[8];
          for (int dm = 0; dm < 8; ++dm) rr[dm] = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
          __m512i t0 = _mm512_unpacklo_epi64(rr[0], rr[1]), t1 = _mm512_unpackhi_epi64(rr[0], rr[1]);
          __m512i t2 = _mm512_unpacklo_epi64(rr[2], rr[3]), t3 = _mm512_unpackhi_epi64(rr[2], rr[3]);
          __m512i t4 = _mm512_unpacklo_epi64(rr[4], rr[5]), t5 = _mm512_unpackhi_epi64(rr[4], rr[5]);
          __m512i t6 = _mm512_unpacklo_epi64(rr[6], rr[7]), t7 = _mm512_unpackhi_epi64(rr[6], rr[7]);
          __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
          __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
          __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
          __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
          __m512i s0 = _mm512_shuffle_i64x2(u0, u4, 0x88), s1 = _mm512_shuffle_i64x2(u1, u5, 0x88);
          __m512i s2 = _mm512_shuffle_i64x2(u2, u6, 0x88), s3 = _mm512_shuffle_i64x2(u3, u7, 0x88);
          __m512i s4 = _mm512_shuffle_i64x2(u0, u4, 0xDD), s5 = _mm512_shuffle_i64x2(u1, u5, 0xDD);
          __m512i s6 = _mm512_shuffle_i64x2(u2, u6, 0xDD), s7 = _mm512_shuffle_i64x2(u3, u7, 0xDD);
          for (int p = 0; p < x_reps; ++p) {
            int8_t* dst_mb = row_dst + (size_t)p * pass_b + base_off;
            if (use_nt) {
              _mm512_stream_si512((__m512i*)(dst_mb + 0 * 128), s0);
              _mm512_stream_si512((__m512i*)(dst_mb + 1 * 128), s1);
              _mm512_stream_si512((__m512i*)(dst_mb + 2 * 128), s2);
              _mm512_stream_si512((__m512i*)(dst_mb + 3 * 128), s3);
              _mm512_stream_si512((__m512i*)(dst_mb + 4 * 128), s4);
              _mm512_stream_si512((__m512i*)(dst_mb + 5 * 128), s5);
              _mm512_stream_si512((__m512i*)(dst_mb + 6 * 128), s6);
              _mm512_stream_si512((__m512i*)(dst_mb + 7 * 128), s7);
            } else {
              _mm512_storeu_si512((void*)(dst_mb + 0 * 128), s0);
              _mm512_storeu_si512((void*)(dst_mb + 1 * 128), s1);
              _mm512_storeu_si512((void*)(dst_mb + 2 * 128), s2);
              _mm512_storeu_si512((void*)(dst_mb + 3 * 128), s3);
              _mm512_storeu_si512((void*)(dst_mb + 4 * 128), s4);
              _mm512_storeu_si512((void*)(dst_mb + 5 * 128), s5);
              _mm512_storeu_si512((void*)(dst_mb + 6 * 128), s6);
              _mm512_storeu_si512((void*)(dst_mb + 7 * 128), s7);
            }
          }
        }
      }
    }
    if (use_nt) _mm_sfence();
    #pragma omp barrier
    size_t total_lines = ((size_t)active_rows * row_b) >> 6;
    #pragma omp for schedule(static)
    for (size_t i = 0; i < total_lines; ++i) _mm_clflushopt((void*)(lx_ptr + (i << 6)));
    _mm_sfence();
  }
}

static inline void ink_pf_pack_x_i8(
    ink_engine_t* e, const float* x_in, const float* su,
    int M, int N, int K, void* x_dma_buf, float* sx_out
) {
  ink_pf_pack_x_i8_ex(e, x_in, su, M, N, K, x_dma_buf, sx_out, NULL);
}

// Lock-free 10-ns Sense-Reversing Atomic Spin-Barrier for Cooperative K-Core NPU-MoE Feeders!
typedef struct {
  int count;
  int n_thr;
  int sense;
  int pad[13];
} ink_mini_barrier_t __attribute__((aligned(64)));

static inline void ink_mini_barrier_wait(ink_mini_barrier_t* b, int* lsense) {
  if (b->n_thr <= 1) return;
  int s = !(*lsense);
  *lsense = s;
  if (__atomic_add_fetch(&b->count, 1, __ATOMIC_ACQ_REL) == b->n_thr) {
    __atomic_store_n(&b->count, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&b->sense, s, __ATOMIC_RELEASE);
  } else {
    while (__atomic_load_n(&b->sense, __ATOMIC_ACQUIRE) != s) _mm_pause();
  }
}

// K-Thread Cooperative Helpers for Wave 5B Heterogeneous K-Core+NPU MoE Expert Offload (called by tid = 0..K_f-1!)
static void ink_dequant_slab_k128_kt(
    const ink_engine_t* e, const uint8_t* __restrict__ so4_src, int N, int K, int slot,
    int f_id, int K_f
) {
  const uint32_t* __restrict__ cb_u32 = e->cb_u32;
  int8_t* __restrict__ i8_dst = (int8_t*)xdna_buf_ptr(e->w_i8_buf[slot]);
  int n_passes_512 = N / 512, k_tiles = K / 64;
  int aligned64 = (((uintptr_t)i8_dst & 63u) == 0);
  int np1024_tot = n_passes_512 >> 1;
  size_t k128_tiles = (size_t)k_tiles >> 1;
  size_t col_pairs = (size_t)n_passes_512 * k128_tiles;
  size_t n_pairs = 8 * col_pairs;
  size_t p_start = (n_pairs * (size_t)f_id) / (size_t)K_f;
  size_t p_end   = (n_pairs * (size_t)(f_id + 1)) / (size_t)K_f;
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i rot1  = _mm512_load_si512((const void*)INK_ROT1_EARLY);
  const __m512i v7    = _mm512_set1_epi8(7);
  for (size_t pair_i = p_start; pair_i < p_end; ++pair_i) {
    size_t col = pair_i / col_pairs, rem = pair_i - col * col_pairs;
    size_t np512 = rem / k128_tiles, k128 = rem - np512 * k128_tiles;
    size_t dst_ti = ((col * (size_t)np1024_tot + (np512 >> 1)) * k128_tiles + k128) * 2 + (np512 & 1);
    int8_t* dst_tile = i8_dst + dst_ti * 8192;
    size_t ti_base = (col * (size_t)n_passes_512 + np512) * (size_t)k_tiles + k128 * 2;
    for (int sub = 0; sub < 2; ++sub) {
      const uint8_t* src_tile = so4_src + (ti_base + (size_t)sub) * 1536;
      _mm_prefetch((const char*)(src_tile + 1536), _MM_HINT_T0);
      int k8_base = sub << 3;
      for (int pi = 0; pi < 8; ++pi) {
        int nh = pi >> 2, kp = pi & 3;
        const uint8_t* p = src_tile + pi * 192;
        for (int hi = 0; hi < 2; ++hi) {
          int k8 = k8_base + (kp << 1) + hi;
          __m512i vs[4];
          INK_DEQ_B64_REG(p + hi * 64, p + 128 + hi * 32, cb_u32, rot1, v7, vzero, vs[0], vs[1], vs[2], vs[3]);
          for (int ns = 0; ns < 4; ++ns) {
            int nb = (nh << 1) + (ns >> 1), wh = ns & 1;
            int8_t* out64 = dst_tile + (size_t)((((nb << 4) + k8) << 1) | wh) * 64;
            if (aligned64) _mm512_stream_si512((__m512i*)out64, vs[ns]);
            else           _mm512_storeu_si512((void*)out64, vs[ns]);
          }
        }
      }
    }
    _mm_sfence();
    for (size_t o = 0; o < 8192; o += 64) _mm_clflushopt((void*)(dst_tile + o));
  }
  _mm_sfence();
}

static void ink_pf_pack_x_i8_kt(
    const ink_engine_t* e, const float* x_in, const int* toks, const float* su,
    int M, int N, int K, int x_row_stride, void* x_dma_buf, float* sx_out, uint8_t* lx_slab_out,
    int f_id, int K_f, ink_mini_barrier_t* bar, int* lsense
) {
  const int* kt_map = (K == 2304) ? e->kt_map_2304 : ((K == 3072) ? e->kt_map_3072 : e->kt_map_1280);
  int k_tiles = K / 64;
  size_t pass_b = (size_t)k_tiles * 8192;
  int n_passes = N / 1024;
  int x_reps = (K <= 2048) ? 1 : n_passes;
  size_t row_b = (size_t)x_reps * pass_b;
  uint8_t* lx_ptr = (uint8_t*)xdna_buf_ptr(x_dma_buf);
  int use_nt = (((uintptr_t)lx_ptr & 63u) == 0) ? 1 : 0;
  int active_rows = (M + 127) / 128; if (active_rows > 4) active_rows = 4;
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const __m512i v128 = _mm512_set1_epi8((char)128);
  int total_mb = active_rows * 16;

  for (int idx = f_id; idx < total_mb; idx += K_f) {
    int r = idx >> 4, mb = idx & 15;
    int8_t* row_dst = (int8_t*)(lx_ptr + (size_t)r * row_b);
    int tm0 = r * 128 + mb * 8;
    if (tm0 >= M) {
      __m512i vz = _mm512_setzero_si512();
      size_t mb_off = (size_t)(mb >> 1) * 2048 + (size_t)(mb & 1) * 64;
      for (int io = 0; io < k_tiles; ++io) {
        size_t base_off = (size_t)(io >> 1) * 16384 + mb_off + (size_t)((io & 1) << 3) * 128;
        for (int p = 0; p < x_reps; ++p) {
          int8_t* d = row_dst + (size_t)p * pass_b + base_off;
          if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 128), vz); }
          else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(d + kb * 128), vz); }
        }
      }
      continue;
    }
    int cnt = M - tm0; if (cnt > 8) cnt = 8;
    int8_t xq8[8][2304] __attribute__((aligned(64)));
    for (int dm = 0; dm < cnt; ++dm) {
      int m = tm0 + dm;
      float xrot[2304] __attribute__((aligned(64)));
      const float* xm = x_in + (size_t)(toks ? toks[m] : m) * x_row_stride;
      __m512 vmax = _mm512_setzero_ps();
      for (int b = 0; b < K; b += 128) {
        __m512 v[8];
        for (int i = 0; i < 8; ++i)
          v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i * 16), _mm512_loadu_ps(su + b + i * 16));
        ink_fwht128_regs(v);
        for (int i = 0; i < 8; ++i) {
          _mm512_store_ps(xrot + b + i * 16, v[i]);
          vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
        }
      }
      float amax = _mm512_reduce_max_ps(vmax);
      float sx = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      sx_out[m] = sx;
      __m512 vinv = _mm512_set1_ps(1.0f / sx);
      for (int k = 0; k < K; k += 16) {
        __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
        _mm_storeu_si128((__m128i*)(xq8[dm] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
      }
      if (lx_slab_out) {
        uint8_t* dst_s = lx_slab_out + (size_t)m * K;
        for (int io = 0; io < k_tiles; ++io)
          _mm512_store_si512((void*)(dst_s + io * 64), _mm512_add_epi8(_mm512_load_si512((const void*)(xq8[dm] + kt_map[io] * 64)), v128));
      }
    }
    for (int dm = cnt; dm < 8; ++dm) memset(xq8[dm], 0, (size_t)K);
    for (int io = 0; io < k_tiles; ++io) {
      int kt = kt_map[io];
      size_t base_off = (size_t)(io >> 1) * 16384 + (size_t)(mb >> 1) * 2048
                      + (size_t)((io & 1) << 3) * 128 + (size_t)(mb & 1) * 64;
      __m512i rr[8];
      for (int dm = 0; dm < 8; ++dm) rr[dm] = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
      __m512i t0 = _mm512_unpacklo_epi64(rr[0], rr[1]), t1 = _mm512_unpackhi_epi64(rr[0], rr[1]);
      __m512i t2 = _mm512_unpacklo_epi64(rr[2], rr[3]), t3 = _mm512_unpackhi_epi64(rr[2], rr[3]);
      __m512i t4 = _mm512_unpacklo_epi64(rr[4], rr[5]), t5 = _mm512_unpackhi_epi64(rr[4], rr[5]);
      __m512i t6 = _mm512_unpacklo_epi64(rr[6], rr[7]), t7 = _mm512_unpackhi_epi64(rr[6], rr[7]);
      __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
      __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
      __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
      __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
      __m512i s0 = _mm512_shuffle_i64x2(u0, u4, 0x88), s1 = _mm512_shuffle_i64x2(u1, u5, 0x88);
      __m512i s2 = _mm512_shuffle_i64x2(u2, u6, 0x88), s3 = _mm512_shuffle_i64x2(u3, u7, 0x88);
      __m512i s4 = _mm512_shuffle_i64x2(u0, u4, 0xDD), s5 = _mm512_shuffle_i64x2(u1, u5, 0xDD);
      __m512i s6 = _mm512_shuffle_i64x2(u2, u6, 0xDD), s7 = _mm512_shuffle_i64x2(u3, u7, 0xDD);
      for (int p = 0; p < x_reps; ++p) {
        int8_t* dst_mb = row_dst + (size_t)p * pass_b + base_off;
        if (use_nt) {
          _mm512_stream_si512((__m512i*)(dst_mb + 0 * 128), s0);
          _mm512_stream_si512((__m512i*)(dst_mb + 1 * 128), s1);
          _mm512_stream_si512((__m512i*)(dst_mb + 2 * 128), s2);
          _mm512_stream_si512((__m512i*)(dst_mb + 3 * 128), s3);
          _mm512_stream_si512((__m512i*)(dst_mb + 4 * 128), s4);
          _mm512_stream_si512((__m512i*)(dst_mb + 5 * 128), s5);
          _mm512_stream_si512((__m512i*)(dst_mb + 6 * 128), s6);
          _mm512_stream_si512((__m512i*)(dst_mb + 7 * 128), s7);
        } else {
          _mm512_storeu_si512((void*)(dst_mb + 0 * 128), s0);
          _mm512_storeu_si512((void*)(dst_mb + 1 * 128), s1);
          _mm512_storeu_si512((void*)(dst_mb + 2 * 128), s2);
          _mm512_storeu_si512((void*)(dst_mb + 3 * 128), s3);
          _mm512_storeu_si512((void*)(dst_mb + 4 * 128), s4);
          _mm512_storeu_si512((void*)(dst_mb + 5 * 128), s5);
          _mm512_storeu_si512((void*)(dst_mb + 6 * 128), s6);
          _mm512_storeu_si512((void*)(dst_mb + 7 * 128), s7);
        }
      }
    }
  }
  _mm_sfence();
  ink_mini_barrier_wait(bar, lsense);
  size_t total_lines = ((size_t)active_rows * row_b) >> 6;
  size_t l_start = (total_lines * (size_t)f_id) / (size_t)K_f;
  size_t l_end   = (total_lines * (size_t)(f_id + 1)) / (size_t)K_f;
  for (size_t i = l_start; i < l_end; ++i) _mm_clflushopt((void*)(lx_ptr + (i << 6)));
  _mm_sfence();
}

static void ink_pf_unpack_i8_y_kt(
    void* y_dma_buf, const float* rs, const float* sv, const float* sx,
    int M, int N, int out_stride, float* y_out,
    int f_id, int K_f, ink_mini_barrier_t* bar, int* lsense
) {
  int n_passes = N / 1024;
  size_t y_lines = ((size_t)512 * (size_t)N * 2) >> 6;
  const uint8_t* p_raw = (const uint8_t*)xdna_buf_ptr(y_dma_buf);
  size_t l_start = (y_lines * (size_t)f_id) / (size_t)K_f;
  size_t l_end   = (y_lines * (size_t)(f_id + 1)) / (size_t)K_f;
  for (size_t i = l_start; i < l_end; ++i) _mm_clflushopt((void*)(p_raw + (i << 6)));
  _mm_sfence();
  ink_mini_barrier_wait(bar, lsense);
  const int16_t* y_raw = (const int16_t*)p_raw;
  size_t half_stride = (size_t)128 * 64;
  size_t r_stride    = (size_t)2 * half_stride;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = (float)(1 << INK_PF_SH_OUT) / 32.0f;
  int nb128 = N / 128;
  int active_rows = (M + 127) / 128; if (active_rows > 4) active_rows = 4;
  int total_mb = active_rows * 16;

  for (int idx = f_id; idx < total_mb; idx += K_f) {
    int r_idx = idx >> 4, mb = idx & 15;
    int tm0 = r_idx * 128 + mb * 8;
    if (tm0 >= M) continue;
    int cnt = M - tm0; if (cnt > 8) cnt = 8;
    int pair = r_idx >> 1, rip = r_idx & 1;
    size_t pr_off = (size_t)pair * pair_stride + (size_t)rip * r_stride
                  + (size_t)(mb >> 1) * 1024 + (size_t)(mb & 1) * 128;
    for (int b128 = 0; b128 < nb128; ++b128) {
      int n_base = b128 * 128, np_i = b128 >> 3, cpair = b128 & 3;
      size_t h_off = (size_t)((b128 >> 2) & 1) * half_stride;
      const int16_t* ps[2] = {
        y_raw + (size_t)(cpair * 2 + 0) * col_stride + (size_t)np_i * pass_stride + pr_off + h_off,
        y_raw + (size_t)(cpair * 2 + 1) * col_stride + (size_t)np_i * pass_stride + pr_off + h_off
      };
      const float* rs_p = rs + n_base;
      const float* sv_p = sv + n_base;
      for (int dm = 0; dm < cnt; ++dm) {
        int m = tm0 + dm;
        __m512 vsc = _mm512_set1_ps(sx[m] * shift_scale);
        __m512 v[8];
        for (int dc = 0; dc < 2; ++dc) {
          const int16_t* p = ps[dc];
          for (int nh = 0; nh < 2; ++nh) {
            for (int g = 0; g < 2; ++g) {
              int off0 = (nh * 2 + g) * 256 + dm * 8;
              __m128i s0 = _mm_loadu_si128((const __m128i*)(p + off0));
              __m128i s1 = _mm_loadu_si128((const __m128i*)(p + off0 + 64));
              __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
              int vi = dc * 4 + nh * 2 + g;
              __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
              v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), vrs);
            }
          }
        }
        ink_fwht128_regs(v);
        float* dst = y_out + (size_t)m * out_stride + n_base;
        for (int i = 0; i < 8; ++i)
          _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
      }
    }
  }
}

static inline void ink_softcapped_swiglu_vec(const float* gate, const float* up, float* act) {
  const __m512 inv_g = _mm512_set1_ps(1.0f / INK_GATE_CAP);
  const __m512 cap_g = _mm512_set1_ps(INK_GATE_CAP);
  const __m512 inv_u = _mm512_set1_ps(1.0f / INK_UP_CAP);
  const __m512 cap_u = _mm512_set1_ps(INK_UP_CAP);
  for (int j = 0; j < INK_I_MOE; j += 16) {
    __m512 g = _mm512_loadu_ps(gate + j);
    __m512 u = _mm512_loadu_ps(up + j);
    __m512 gc = _mm512_mul_ps(ink_fast_tanh_avx512(_mm512_mul_ps(g, inv_g)), cap_g);
    __m512 sig = ink_fast_sigmoid_avx512(g);
    __m512 uc = _mm512_mul_ps(ink_fast_tanh_avx512(_mm512_mul_ps(u, inv_u)), cap_u);
    _mm512_storeu_ps(act + j, _mm512_mul_ps(_mm512_mul_ps(gc, sig), uc));
  }
  memset(act + INK_I_MOE, 0, (INK_I_MOE_PAD - INK_I_MOE) * sizeof(float));
}

// K-Core Cooperative + 32-Core XDNA2 NPU MoE Expert Runner (called by tid = 0..K_f-1 concurrently with tid = K_f..15 Zen5 l2_ex!)
static void ink_moe_expert_npu_kcore(
    ink_engine_t* e, const ink_layer_t* L, int ex, const int* toks, int cnt,
    float* out_dst, float* gu_buf, uint8_t* x_slab_buf,
    float* sx1, float* sx2, uint64_t* sig_p,
    int8_t* w_loc, int32_t* y_loc,
    int f_id, int K_f, ink_mini_barrier_t* bar, int* lsense
) {
  const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
  const int32_t* ws13 = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS;
  const int32_t* ws2  = ws13 + 2304;
  const uint8_t* w13_top  = L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE;
  const uint8_t* w2_top   = w13_top + INK_MOE_W13_TOP_B;
  const uint8_t* w13_tail = L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE;
  const uint8_t* w2_tail  = w13_tail + INK_MOE_W13_TAIL_B;
  int n_sc = (cnt + 511) / 512;
  const size_t o3[3] = {0, 0, 0};
  const size_t l13[3] = {(size_t)4 * 2 * (INK_H / 64) * 8192, (size_t)2048 * INK_H, (size_t)512 * 2048 * 2};
  const size_t l2[3]  = {(size_t)4 * 1 * (INK_I_MOE_PAD / 64) * 8192, (size_t)2048 * INK_I_MOE_PAD, (size_t)512 * 2048 * 2};

  // Phase 1: w13_top on NPU || w13_tail (b128=16,17) + deq(w2_top) across K_f feeder cores!
  ink_dequant_slab_k128_kt(e, w13_top, 2048, INK_H, 0, f_id, K_f);
  int mc0 = (cnt > 512) ? 512 : cnt;
  ink_pf_pack_x_i8_kt(e, e->sc_min, toks, sc, mc0, 2048, INK_H, INK_H, e->x_i8_2304[0], sx1, x_slab_buf, f_id, K_f, bar, lsense);
  ink_mini_barrier_wait(bar, lsense);
  if (f_id == 0) {
    void* b13_0[3] = {e->x_i8_2304[0], e->w_i8_buf[0], e->y_pf_buf[0]};
    *sig_p = xdna_dispatch_async(e->ctx, e->pf_2048x2304, b13_0, o3, l13, 3, 0);
    e->npu_dispatches++;
  }

  for (int sc_i = 1; sc_i < n_sc; ++sc_i) {
    if (sc_i >= 2) {
      int p_off = (sc_i - 2) * 512;
      int p_mc = cnt - p_off; if (p_mc > 512) p_mc = 512;
      ink_pf_unpack_i8_y_kt(e->y_pf_buf[(sc_i - 2) & 1], sc + 4608, sc + 2304, sx1 + p_off, p_mc, 2048, INK_H, gu_buf + (size_t)p_off * INK_H, f_id, K_f, bar, lsense);
    }
    int t_off = (sc_i - 1) * 512;
    int t_mc = cnt - t_off; if (t_mc > 512) t_mc = 512;
    for (int b = 16 + f_id; b < 18; b += K_f)
      ink_l2_fused_b128(e, w13_top, w13_tail, 2048, INK_H, ws13, sc + 4608, sc + 2304, b,
                        x_slab_buf + (size_t)t_off * INK_H, sx1 + t_off, t_mc, INK_H, gu_buf + (size_t)t_off * INK_H, w_loc, y_loc);
    int m_off = sc_i * 512;
    int mc = cnt - m_off; if (mc > 512) mc = 512;
    ink_pf_pack_x_i8_kt(e, e->sc_min, toks + m_off, sc, mc, 2048, INK_H, INK_H, e->x_i8_2304[sc_i & 1], sx1 + m_off, x_slab_buf + (size_t)m_off * INK_H, f_id, K_f, bar, lsense);
    ink_mini_barrier_wait(bar, lsense);
    if (f_id == 0) {
      xdna_wait(e->ctx, *sig_p);
      void* bj[3] = {e->x_i8_2304[sc_i & 1], e->w_i8_buf[0], e->y_pf_buf[sc_i & 1]};
      *sig_p = xdna_dispatch_async(e->ctx, e->pf_2048x2304, bj, o3, l13, 3, 0);
      e->npu_dispatches++;
    }
    ink_mini_barrier_wait(bar, lsense);
  }
  if (n_sc >= 2) {
    int p_off = (n_sc - 2) * 512;
    int p_mc = cnt - p_off; if (p_mc > 512) p_mc = 512;
    ink_pf_unpack_i8_y_kt(e->y_pf_buf[(n_sc - 2) & 1], sc + 4608, sc + 2304, sx1 + p_off, p_mc, 2048, INK_H, gu_buf + (size_t)p_off * INK_H, f_id, K_f, bar, lsense);
  }
  {
    int l_off = (n_sc - 1) * 512;
    int l_mc = cnt - l_off; if (l_mc > 512) l_mc = 512;
    for (int b = 16 + f_id; b < 18; b += K_f)
      ink_l2_fused_b128(e, w13_top, w13_tail, 2048, INK_H, ws13, sc + 4608, sc + 2304, b,
                        x_slab_buf + (size_t)l_off * INK_H, sx1 + l_off, l_mc, INK_H, gu_buf + (size_t)l_off * INK_H, w_loc, y_loc);
    ink_dequant_slab_k128_kt(e, w2_top, 2048, INK_I_MOE_PAD, 1, f_id, K_f);
    ink_mini_barrier_wait(bar, lsense);
    if (f_id == 0) xdna_wait(e->ctx, *sig_p);
    ink_mini_barrier_wait(bar, lsense);
    ink_pf_unpack_i8_y_kt(e->y_pf_buf[(n_sc - 1) & 1], sc + 4608, sc + 2304, sx1 + l_off, l_mc, 2048, INK_H, gu_buf + (size_t)l_off * INK_H, f_id, K_f, bar, lsense);
  }
  ink_mini_barrier_wait(bar, lsense);

  // Phase 2: Race-free per-row in-place SwiGLU (writes into gu_buf[i][0..1279], stride INK_H!) -> w2_top on NPU || w2_tail on K_f cores!
  float act_tmp[INK_I_MOE_PAD] __attribute__((aligned(64)));
  for (int sc_i = 0; sc_i < n_sc; ++sc_i) {
    int m_off = sc_i * 512;
    int mc = cnt - m_off; if (mc > 512) mc = 512;
    for (int i = f_id; i < mc; i += K_f) {
      float* gu_i = gu_buf + (size_t)(m_off + i) * INK_H;
      ink_softcapped_swiglu_vec(gu_i, gu_i + INK_I_MOE, act_tmp);
      memcpy(gu_i, act_tmp, INK_I_MOE_PAD * sizeof(float));
    }
    ink_mini_barrier_wait(bar, lsense);
    ink_pf_pack_x_i8_kt(e, gu_buf + (size_t)m_off * INK_H, NULL, sc + 6912, mc, 2048, INK_I_MOE_PAD, INK_H,
                        e->x_i8_2304[sc_i & 1], sx2 + m_off, x_slab_buf + (size_t)m_off * INK_I_MOE_PAD, f_id, K_f, bar, lsense);
    if (sc_i > 0) {
      if (sc_i >= 2) {
        int p_off = (sc_i - 2) * 512;
        int p_mc = cnt - p_off; if (p_mc > 512) p_mc = 512;
        ink_pf_unpack_i8_y_kt(e->y_pf_buf[(sc_i - 2) & 1], sc + 10496, sc + 8192, sx2 + p_off, p_mc, 2048, INK_H, out_dst + (size_t)p_off * INK_H, f_id, K_f, bar, lsense);
      }
      int t_off = (sc_i - 1) * 512;
      int t_mc = cnt - t_off; if (t_mc > 512) t_mc = 512;
      for (int b = 16 + f_id; b < 18; b += K_f)
        ink_l2_fused_b128(e, w2_top, w2_tail, 2048, INK_I_MOE_PAD, ws2, sc + 10496, sc + 8192, b,
                          x_slab_buf + (size_t)t_off * INK_I_MOE_PAD, sx2 + t_off, t_mc, INK_H, out_dst + (size_t)t_off * INK_H, w_loc, y_loc);
    }
    ink_mini_barrier_wait(bar, lsense);
    if (f_id == 0) {
      if (sc_i > 0) xdna_wait(e->ctx, *sig_p);
      void* bj[3] = {e->x_i8_2304[sc_i & 1], e->w_i8_buf[1], e->y_pf_buf[sc_i & 1]};
      *sig_p = xdna_dispatch_async(e->ctx, e->pf_2048x1280, bj, o3, l2, 3, 0);
      e->npu_dispatches++;
    }
    ink_mini_barrier_wait(bar, lsense);
  }
  if (n_sc >= 2) {
    int p_off = (n_sc - 2) * 512;
    int p_mc = cnt - p_off; if (p_mc > 512) p_mc = 512;
    ink_pf_unpack_i8_y_kt(e->y_pf_buf[(n_sc - 2) & 1], sc + 10496, sc + 8192, sx2 + p_off, p_mc, 2048, INK_H, out_dst + (size_t)p_off * INK_H, f_id, K_f, bar, lsense);
  }
  {
    int l_off = (n_sc - 1) * 512;
    int l_mc = cnt - l_off; if (l_mc > 512) l_mc = 512;
    for (int b = 16 + f_id; b < 18; b += K_f)
      ink_l2_fused_b128(e, w2_top, w2_tail, 2048, INK_I_MOE_PAD, ws2, sc + 10496, sc + 8192, b,
                        x_slab_buf + (size_t)l_off * INK_I_MOE_PAD, sx2 + l_off, l_mc, INK_H, out_dst + (size_t)l_off * INK_H, w_loc, y_loc);
    ink_mini_barrier_wait(bar, lsense);
    if (f_id == 0) xdna_wait(e->ctx, *sig_p);
    ink_mini_barrier_wait(bar, lsense);
    ink_pf_unpack_i8_y_kt(e->y_pf_buf[(n_sc - 1) & 1], sc + 10496, sc + 8192, sx2 + l_off, l_mc, 2048, INK_H, out_dst + (size_t)l_off * INK_H, f_id, K_f, bar, lsense);
  }
  ink_mini_barrier_wait(bar, lsense);
}

// =========================================================================
// Wave 6A: Zero-Copy On-NPU SO4-3.00 Prefill MoE (so4_pf256 / so4_pf512 v2)
//   - ZERO CPU weight dequant, ZERO weight copy, ZERO weight clflushopt!
//   - Unscaled FWHT-128 + Non-Temporal _mm512_stream_si512 + L1D Mega-Fused u1->SwiGLU->pk2!
// =========================================================================
static void ink_pf_pack_x_so4_kt(
    const ink_engine_t* e, const float* x_in, const int* toks, const float* su,
    int M, int m_per_row, int K, int x_row_stride,
    void* lx_dma_buf, size_t row_b, float* sx_out, uint8_t* lx_slab_out,
    int f_id, int K_f, ink_mini_barrier_t* bar, int* lsense
) {
  const int* kt_map = (K == 2304) ? e->kt_map_2304 : ((K == 3072) ? e->kt_map_3072 : e->kt_map_1280);
  int k_tiles = K / 64;
  int m_blks = m_per_row / 8; // 8 for pf256, 16 for pf512
  size_t rec_bytes = (size_t)m_per_row * 64;
  uint8_t* lx_ptr = (uint8_t*)xdna_buf_ptr(lx_dma_buf);
  int use_nt = (((uintptr_t)lx_ptr & 63u) == 0) ? 1 : 0;
  int active_rows = (M + m_per_row - 1) / m_per_row;
  if (active_rows > 4) active_rows = 4;
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const __m512i v128 = _mm512_set1_epi8((char)128);
  int total_mb = active_rows * m_blks;

  for (int idx = f_id; idx < total_mb; idx += K_f) {
    int r = idx / m_blks, mb = idx % m_blks;
    int8_t* row_dst = (int8_t*)(lx_ptr + (size_t)r * row_b + INK_LUT_BYTES);
    int tm0 = r * m_per_row + mb * 8;
    if (tm0 >= M) {
      __m512i vz = _mm512_setzero_si512();
      for (int io = 0; io < k_tiles; ++io) {
        int8_t* d = row_dst + (size_t)io * rec_bytes + (size_t)mb * 512;
        if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 64), vz); }
        else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(d + kb * 64), vz); }
      }
      continue;
    }
    int cnt = M - tm0; if (cnt > 8) cnt = 8;
    int8_t xq8[8][2304] __attribute__((aligned(64)));
    for (int dm = 0; dm < cnt; ++dm) {
      int m = tm0 + dm;
      float xrot[2304] __attribute__((aligned(64)));
      const float* xm = x_in + (size_t)(toks ? toks[m] : m) * x_row_stride;
      __m512 vmax = _mm512_setzero_ps();
      for (int b = 0; b < K; b += 128) {
        __m512 v[8];
        for (int i = 0; i < 8; ++i)
          v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i * 16), _mm512_loadu_ps(su + b + i * 16));
        ink_fwht128_unscaled_regs(v);
        for (int i = 0; i < 8; ++i) {
          _mm512_store_ps(xrot + b + i * 16, v[i]);
          vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
        }
      }
      float amax = _mm512_reduce_max_ps(vmax);
      float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      sx_out[m] = sx_u * 0.08838834764831845f;
      __m512 vinv = _mm512_set1_ps(1.0f / sx_u);
      for (int k = 0; k < K; k += 16) {
        __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
        _mm_storeu_si128((__m128i*)(xq8[dm] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
      }
      if (lx_slab_out) {
        uint8_t* dst_s = lx_slab_out + (size_t)m * K;
        for (int io = 0; io < k_tiles; ++io)
          _mm512_store_si512((void*)(dst_s + io * 64), _mm512_add_epi8(_mm512_load_si512((const void*)(xq8[dm] + kt_map[io] * 64)), v128));
      }
    }
    for (int dm = cnt; dm < 8; ++dm) memset(xq8[dm], 0, (size_t)K);
    for (int io = 0; io < k_tiles; ++io) {
      int kt = kt_map[io];
      int8_t* d = row_dst + (size_t)io * rec_bytes + (size_t)mb * 512;
      __m512i rr[8];
      for (int dm = 0; dm < 8; ++dm) rr[dm] = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
      __m512i t0 = _mm512_unpacklo_epi64(rr[0], rr[1]), t1 = _mm512_unpackhi_epi64(rr[0], rr[1]);
      __m512i t2 = _mm512_unpacklo_epi64(rr[2], rr[3]), t3 = _mm512_unpackhi_epi64(rr[2], rr[3]);
      __m512i t4 = _mm512_unpacklo_epi64(rr[4], rr[5]), t5 = _mm512_unpackhi_epi64(rr[4], rr[5]);
      __m512i t6 = _mm512_unpacklo_epi64(rr[6], rr[7]), t7 = _mm512_unpackhi_epi64(rr[6], rr[7]);
      __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
      __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
      __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
      __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
      if (use_nt) {
        _mm512_stream_si512((__m512i*)(d + 0 * 64), _mm512_shuffle_i64x2(u0, u4, 0x88));
        _mm512_stream_si512((__m512i*)(d + 1 * 64), _mm512_shuffle_i64x2(u1, u5, 0x88));
        _mm512_stream_si512((__m512i*)(d + 2 * 64), _mm512_shuffle_i64x2(u2, u6, 0x88));
        _mm512_stream_si512((__m512i*)(d + 3 * 64), _mm512_shuffle_i64x2(u3, u7, 0x88));
        _mm512_stream_si512((__m512i*)(d + 4 * 64), _mm512_shuffle_i64x2(u0, u4, 0xDD));
        _mm512_stream_si512((__m512i*)(d + 5 * 64), _mm512_shuffle_i64x2(u1, u5, 0xDD));
        _mm512_stream_si512((__m512i*)(d + 6 * 64), _mm512_shuffle_i64x2(u2, u6, 0xDD));
        _mm512_stream_si512((__m512i*)(d + 7 * 64), _mm512_shuffle_i64x2(u3, u7, 0xDD));
      } else {
        _mm512_storeu_si512((void*)(d + 0 * 64), _mm512_shuffle_i64x2(u0, u4, 0x88));
        _mm512_storeu_si512((void*)(d + 1 * 64), _mm512_shuffle_i64x2(u1, u5, 0x88));
        _mm512_storeu_si512((void*)(d + 2 * 64), _mm512_shuffle_i64x2(u2, u6, 0x88));
        _mm512_storeu_si512((void*)(d + 3 * 64), _mm512_shuffle_i64x2(u3, u7, 0x88));
        _mm512_storeu_si512((void*)(d + 4 * 64), _mm512_shuffle_i64x2(u0, u4, 0xDD));
        _mm512_storeu_si512((void*)(d + 5 * 64), _mm512_shuffle_i64x2(u1, u5, 0xDD));
        _mm512_storeu_si512((void*)(d + 6 * 64), _mm512_shuffle_i64x2(u2, u6, 0xDD));
        _mm512_storeu_si512((void*)(d + 7 * 64), _mm512_shuffle_i64x2(u3, u7, 0xDD));
      }
    }
  }
  _mm_sfence();
  ink_mini_barrier_wait(bar, lsense);
  // Flush ONLY X payload (skip read-only 16 KiB LUT!) across active_rows!
  size_t x_lines_per_row = (row_b - INK_LUT_BYTES) >> 6;
  size_t total_lines = (size_t)active_rows * x_lines_per_row;
  size_t l_start = (total_lines * (size_t)f_id) / (size_t)K_f;
  size_t l_end   = (total_lines * (size_t)(f_id + 1)) / (size_t)K_f;
  for (size_t li = l_start; li < l_end; ++li) {
    size_t r = li / x_lines_per_row;
    size_t l = li - r * x_lines_per_row;
    _mm_clflushopt((void*)(lx_ptr + r * row_b + INK_LUT_BYTES + (l << 6)));
  }
  _mm_sfence();
}

// L1D MEGA-FUSED: Unpack w13_top (2048 ch) + Tail (256 ch) -> Softcapped SwiGLU -> RHT128 -> Quant -> NT-Stream lx_w2 + x_slab_w2!
// Eliminates 100% of gu_buf[0..2047] & act_buf DRAM round-trips!
static void ink_pf_unpack_swiglu_pack_x2_so4_kt(
    const ink_engine_t* e,
    void* y13_dma_buf, const float* rs13, const float* sv13, const float* sx1,
    const float* gu_tail_buf, // stride INK_H; channels [2048..2303] hold w13_tail output!
    const float* su2,
    int M, int m_per_row,
    void* lx2_dma_buf, size_t lx2_row_b, float* sx2_out, uint8_t* x2_slab_out,
    int f_id, int K_f, ink_mini_barrier_t* bar, int* lsense
) {
  const int N13 = 2048, K2 = INK_I_MOE_PAD;
  const int n_passes = N13 / 512; // 4
  const int k2_tiles = K2 / 64;   // 20
  const int m_blks = m_per_row / 8;
  size_t y_lines = ((size_t)4 * (size_t)m_per_row * (size_t)N13 * 2) >> 6;
  const uint8_t* p_raw = (const uint8_t*)xdna_buf_ptr(y13_dma_buf);
  size_t yl0 = (y_lines * (size_t)f_id) / (size_t)K_f;
  size_t yl1 = (y_lines * (size_t)(f_id + 1)) / (size_t)K_f;
  for (size_t i = yl0; i < yl1; ++i) _mm_clflushopt((void*)(p_raw + (i << 6)));
  _mm_sfence();
  ink_mini_barrier_wait(bar, lsense);

  const int16_t* y_raw = (const int16_t*)p_raw;
  size_t r_stride    = (size_t)m_per_row * 64;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = ((float)(1 << INK_SO4_PF_SH_OUT) / 32.0f) * 0.08838834764831845f;

  uint8_t* lx2_ptr = (uint8_t*)xdna_buf_ptr(lx2_dma_buf);
  int use_nt = (((uintptr_t)lx2_ptr & 63u) == 0) ? 1 : 0;
  size_t rec2_bytes = (size_t)m_per_row * 64;
  const int* kt_map2 = e->kt_map_1280;
  int active_rows = (M + m_per_row - 1) / m_per_row;
  if (active_rows > 4) active_rows = 4;
  int total_mb = active_rows * m_blks;

  const __m512 inv_g = _mm512_set1_ps(1.0f / INK_GATE_CAP);
  const __m512 cap_g = _mm512_set1_ps(INK_GATE_CAP);
  const __m512 inv_u = _mm512_set1_ps(1.0f / INK_UP_CAP);
  const __m512 cap_u = _mm512_set1_ps(INK_UP_CAP);
  const __m512 absm  = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo   = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const __m512i v128 = _mm512_set1_epi8((char)128);

  for (int idx = f_id; idx < total_mb; idx += K_f) {
    int r_idx = idx / m_blks, mb = idx % m_blks;
    int8_t* row_dst = (int8_t*)(lx2_ptr + (size_t)r_idx * lx2_row_b + INK_LUT_BYTES);
    int tm0 = r_idx * m_per_row + mb * 8;
    if (tm0 >= M) {
      __m512i vz = _mm512_setzero_si512();
      for (int io = 0; io < k2_tiles; ++io) {
        int8_t* d = row_dst + (size_t)io * rec2_bytes + (size_t)mb * 512;
        if (use_nt) { for (int kb = 0; kb < 8; ++kb) _mm512_stream_si512((__m512i*)(d + kb * 64), vz); }
        else        { for (int kb = 0; kb < 8; ++kb) _mm512_storeu_si512((void*)(d + kb * 64), vz); }
      }
      continue;
    }
    int cnt = M - tm0; if (cnt > 8) cnt = 8;
    int pair = r_idx >> 1, rip = r_idx & 1;
    size_t pr_off = (size_t)pair * pair_stride + (size_t)rip * r_stride + (size_t)mb * 512;
    int8_t xq8[8][INK_I_MOE_PAD] __attribute__((aligned(64)));

    for (int dm = 0; dm < cnt; ++dm) {
      int m = tm0 + dm;
      float gu1[2048] __attribute__((aligned(64)));
      __m512 vsc = _mm512_set1_ps(sx1[m] * shift_scale);
      for (int b128 = 0; b128 < 16; ++b128) {
        int n_base = b128 * 128, np_i = b128 >> 2, cpair = b128 & 3;
        const int16_t* ps[2] = {
          y_raw + (size_t)(cpair * 2 + 0) * col_stride + (size_t)np_i * pass_stride + pr_off,
          y_raw + (size_t)(cpair * 2 + 1) * col_stride + (size_t)np_i * pass_stride + pr_off
        };
        const float* rs_p = rs13 + n_base;
        const float* sv_p = sv13 + n_base;
        __m512 v[8];
        for (int dc = 0; dc < 2; ++dc) {
          const int16_t* p = ps[dc];
          for (int nh = 0; nh < 2; ++nh) {
            for (int g = 0; g < 2; ++g) {
              int off0 = (nh * 2 + g) * 128 + dm * 8;
              __m128i s0 = _mm_loadu_si128((const __m128i*)(p + off0));
              __m128i s1 = _mm_loadu_si128((const __m128i*)(p + off0 + 64));
              __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
              int vi = dc * 4 + nh * 2 + g;
              __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
              v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), vrs);
            }
          }
        }
        ink_fwht128_unscaled_regs(v);
        for (int i = 0; i < 8; ++i)
          _mm512_store_ps(gu1 + n_base + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
      }

      // Fused Softcapped SwiGLU + su2 + unscaled FWHT-128 directly in L1D!
      float xrot[INK_I_MOE_PAD] __attribute__((aligned(64)));
      const float* up_tail = gu_tail_buf + (size_t)m * INK_H + 2048;
      __m512 vmax = _mm512_setzero_ps();
      for (int b = 0; b < INK_I_MOE; b += 128) {
        __m512 v[8];
        for (int i = 0; i < 8; ++i) {
          int j = b + i * 16;
          __m512 g = _mm512_load_ps(gu1 + j);
          __m512 u = (j < 896) ? _mm512_load_ps(gu1 + INK_I_MOE + j) : _mm512_loadu_ps(up_tail + (j - 896));
          __m512 gc = _mm512_mul_ps(ink_fast_tanh_avx512(_mm512_mul_ps(g, inv_g)), cap_g);
          __m512 sig = ink_fast_sigmoid_avx512(g);
          __m512 uc = _mm512_mul_ps(ink_fast_tanh_avx512(_mm512_mul_ps(u, inv_u)), cap_u);
          __m512 act = _mm512_mul_ps(_mm512_mul_ps(gc, sig), uc);
          v[i] = _mm512_mul_ps(act, _mm512_loadu_ps(su2 + j));
        }
        ink_fwht128_unscaled_regs(v);
        for (int i = 0; i < 8; ++i) {
          _mm512_store_ps(xrot + b + i * 16, v[i]);
          vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
        }
      }
      // Last 128 padded channels [1152..1279] are identically 0 -> FWHT(0) = 0!
      memset(xrot + INK_I_MOE, 0, (INK_I_MOE_PAD - INK_I_MOE) * sizeof(float));

      float amax = _mm512_reduce_max_ps(vmax);
      float sx_u = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      sx2_out[m] = sx_u * 0.08838834764831845f;
      __m512 vinv = _mm512_set1_ps(1.0f / sx_u);
      for (int k = 0; k < INK_I_MOE; k += 16) {
        __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
        _mm_storeu_si128((__m128i*)(xq8[dm] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
      }
      memset(xq8[dm] + INK_I_MOE, 0, INK_I_MOE_PAD - INK_I_MOE);
      if (x2_slab_out) {
        uint8_t* dst_s = x2_slab_out + (size_t)m * INK_I_MOE_PAD;
        for (int io = 0; io < k2_tiles; ++io)
          _mm512_store_si512((void*)(dst_s + io * 64), _mm512_add_epi8(_mm512_load_si512((const void*)(xq8[dm] + kt_map2[io] * 64)), v128));
      }
    }
    for (int dm = cnt; dm < 8; ++dm) memset(xq8[dm], 0, (size_t)K2);
    for (int io = 0; io < k2_tiles; ++io) {
      int kt = kt_map2[io];
      int8_t* d = row_dst + (size_t)io * rec2_bytes + (size_t)mb * 512;
      __m512i rr[8];
      for (int dm = 0; dm < 8; ++dm) rr[dm] = _mm512_load_si512((const void*)(xq8[dm] + kt * 64));
      __m512i t0 = _mm512_unpacklo_epi64(rr[0], rr[1]), t1 = _mm512_unpackhi_epi64(rr[0], rr[1]);
      __m512i t2 = _mm512_unpacklo_epi64(rr[2], rr[3]), t3 = _mm512_unpackhi_epi64(rr[2], rr[3]);
      __m512i t4 = _mm512_unpacklo_epi64(rr[4], rr[5]), t5 = _mm512_unpackhi_epi64(rr[4], rr[5]);
      __m512i t6 = _mm512_unpacklo_epi64(rr[6], rr[7]), t7 = _mm512_unpackhi_epi64(rr[6], rr[7]);
      __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
      __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
      __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
      __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
      if (use_nt) {
        _mm512_stream_si512((__m512i*)(d + 0 * 64), _mm512_shuffle_i64x2(u0, u4, 0x88));
        _mm512_stream_si512((__m512i*)(d + 1 * 64), _mm512_shuffle_i64x2(u1, u5, 0x88));
        _mm512_stream_si512((__m512i*)(d + 2 * 64), _mm512_shuffle_i64x2(u2, u6, 0x88));
        _mm512_stream_si512((__m512i*)(d + 3 * 64), _mm512_shuffle_i64x2(u3, u7, 0x88));
        _mm512_stream_si512((__m512i*)(d + 4 * 64), _mm512_shuffle_i64x2(u0, u4, 0xDD));
        _mm512_stream_si512((__m512i*)(d + 5 * 64), _mm512_shuffle_i64x2(u1, u5, 0xDD));
        _mm512_stream_si512((__m512i*)(d + 6 * 64), _mm512_shuffle_i64x2(u2, u6, 0xDD));
        _mm512_stream_si512((__m512i*)(d + 7 * 64), _mm512_shuffle_i64x2(u3, u7, 0xDD));
      } else {
        _mm512_storeu_si512((void*)(d + 0 * 64), _mm512_shuffle_i64x2(u0, u4, 0x88));
        _mm512_storeu_si512((void*)(d + 1 * 64), _mm512_shuffle_i64x2(u1, u5, 0x88));
        _mm512_storeu_si512((void*)(d + 2 * 64), _mm512_shuffle_i64x2(u2, u6, 0x88));
        _mm512_storeu_si512((void*)(d + 3 * 64), _mm512_shuffle_i64x2(u3, u7, 0x88));
        _mm512_storeu_si512((void*)(d + 4 * 64), _mm512_shuffle_i64x2(u0, u4, 0xDD));
        _mm512_storeu_si512((void*)(d + 5 * 64), _mm512_shuffle_i64x2(u1, u5, 0xDD));
        _mm512_storeu_si512((void*)(d + 6 * 64), _mm512_shuffle_i64x2(u2, u6, 0xDD));
        _mm512_storeu_si512((void*)(d + 7 * 64), _mm512_shuffle_i64x2(u3, u7, 0xDD));
      }
    }
  }
  _mm_sfence();
  ink_mini_barrier_wait(bar, lsense);
  size_t x_lines_per_row = (lx2_row_b - INK_LUT_BYTES) >> 6;
  size_t total_lines = (size_t)active_rows * x_lines_per_row;
  size_t l_start = (total_lines * (size_t)f_id) / (size_t)K_f;
  size_t l_end   = (total_lines * (size_t)(f_id + 1)) / (size_t)K_f;
  for (size_t li = l_start; li < l_end; ++li) {
    size_t r = li / x_lines_per_row;
    size_t l = li - r * x_lines_per_row;
    _mm_clflushopt((void*)(lx2_ptr + r * lx2_row_b + INK_LUT_BYTES + (l << 6)));
  }
  _mm_sfence();
}

static void ink_pf_unpack_so4_y_kt(
    void* y_dma_buf, const float* rs, const float* sv, const float* sx,
    int M, int m_per_row, int N, int out_stride, float* y_out,
    int f_id, int K_f, ink_mini_barrier_t* bar, int* lsense
) {
  int n_passes = N / 512;
  int m_blks = m_per_row / 8;
  size_t y_lines = ((size_t)4 * (size_t)m_per_row * (size_t)N * 2) >> 6;
  const uint8_t* p_raw = (const uint8_t*)xdna_buf_ptr(y_dma_buf);
  size_t l_start = (y_lines * (size_t)f_id) / (size_t)K_f;
  size_t l_end   = (y_lines * (size_t)(f_id + 1)) / (size_t)K_f;
  for (size_t i = l_start; i < l_end; ++i) _mm_clflushopt((void*)(p_raw + (i << 6)));
  _mm_sfence();
  ink_mini_barrier_wait(bar, lsense);

  const int16_t* y_raw = (const int16_t*)p_raw;
  size_t r_stride    = (size_t)m_per_row * 64;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = ((float)(1 << INK_SO4_PF_SH_OUT) / 32.0f) * 0.08838834764831845f;
  int nb128 = N / 128;
  int active_rows = (M + m_per_row - 1) / m_per_row;
  if (active_rows > 4) active_rows = 4;
  int total_mb = active_rows * m_blks;

  for (int idx = f_id; idx < total_mb; idx += K_f) {
    int r_idx = idx / m_blks, mb = idx % m_blks;
    int tm0 = r_idx * m_per_row + mb * 8;
    if (tm0 >= M) continue;
    int cnt = M - tm0; if (cnt > 8) cnt = 8;
    int pair = r_idx >> 1, rip = r_idx & 1;
    size_t pr_off = (size_t)pair * pair_stride + (size_t)rip * r_stride + (size_t)mb * 512;
    for (int b128 = 0; b128 < nb128; ++b128) {
      int n_base = b128 * 128, np_i = b128 >> 2, cpair = b128 & 3;
      const int16_t* ps[2] = {
        y_raw + (size_t)(cpair * 2 + 0) * col_stride + (size_t)np_i * pass_stride + pr_off,
        y_raw + (size_t)(cpair * 2 + 1) * col_stride + (size_t)np_i * pass_stride + pr_off
      };
      const float* rs_p = rs + n_base;
      const float* sv_p = sv + n_base;
      for (int dm = 0; dm < cnt; ++dm) {
        int m = tm0 + dm;
        __m512 vsc = _mm512_set1_ps(sx[m] * shift_scale);
        __m512 v[8];
        for (int dc = 0; dc < 2; ++dc) {
          const int16_t* p = ps[dc];
          for (int nh = 0; nh < 2; ++nh) {
            for (int g = 0; g < 2; ++g) {
              int off0 = (nh * 2 + g) * 128 + dm * 8;
              __m128i s0 = _mm_loadu_si128((const __m128i*)(p + off0));
              __m128i s1 = _mm_loadu_si128((const __m128i*)(p + off0 + 64));
              __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
              int vi = dc * 4 + nh * 2 + g;
              __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
              v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), vrs);
            }
          }
        }
        ink_fwht128_unscaled_regs(v);
        float* dst = y_out + (size_t)m * out_stride + n_base;
        for (int i = 0; i < 8; ++i)
          _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
      }
    }
  }
}

// Wave 6A Zero-Copy On-NPU SO4 MoE Runner (overlaps next expert's pack_x1 inside NPU w2 flight!)
static void ink_moe_expert_npu_so4_kcore(
    ink_engine_t* e, const ink_layer_t* L,
    int ex, const int* toks, int cnt,
    int next_ex, const int* next_toks, int next_cnt, int x1_prepacked,
    float* out_dst, float* gu_buf, uint8_t* x_slab_buf,
    float* sx1, float* sx2, float* next_sx1, uint64_t* sig_p,
    int8_t* w_loc, int32_t* y_loc,
    int f_id, int K_f, ink_mini_barrier_t* bar, int* lsense
) {
  const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
  const int32_t* ws13 = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS;
  const int32_t* ws2  = ws13 + 2304;
  const uint8_t* w13_top  = L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE;
  const uint8_t* w2_top   = w13_top + INK_MOE_W13_TOP_B;
  const uint8_t* w13_tail = L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE;
  const uint8_t* w2_tail  = w13_tail + INK_MOE_W13_TAIL_B;
  const size_t w13_off = (size_t)ex * INK_MOE_TOP_STRIDE;
  const size_t w2_off  = w13_off + INK_MOE_W13_TOP_B;

  for (int m_off = 0; m_off < cnt; m_off += 512) {
    int mc = cnt - m_off; if (mc > 512) mc = 512;
    int is_last_sc = (m_off + mc >= cnt);
    int use_256 = (mc <= 256) ? 1 : 0;
    int m_per_row = use_256 ? 64 : 128;
    void* lx1 = use_256 ? e->lx_pf256_2304[0] : e->lx_pf512_2304[0];
    size_t rb1 = use_256 ? e->lx_pf256_2304_row_b : e->lx_pf512_2304_row_b;
    void* lx2 = use_256 ? e->lx_pf256_1280[0] : e->lx_pf512_1280[0];
    size_t rb2 = use_256 ? e->lx_pf256_1280_row_b : e->lx_pf512_1280_row_b;
    void* ex13 = use_256 ? e->pf256_2048x2304 : e->pf512_2048x2304;
    void* ex2  = use_256 ? e->pf256_2048x1280 : e->pf512_2048x1280;
    size_t y_len = (size_t)(use_256 ? 256 : 512) * 2048 * 2;

    if (!(m_off == 0 && x1_prepacked)) {
      ink_pf_pack_x_so4_kt(e, e->sc_min, toks + m_off, sc, mc, m_per_row, INK_H, INK_H,
                           lx1, rb1, sx1 + m_off, x_slab_buf, f_id, K_f, bar, lsense);
      ink_mini_barrier_wait(bar, lsense);
    }
    if (f_id == 0) {
      void* b13[3]  = {lx1, L->bo_moe, e->y_pf_buf[0]};
      size_t o13[3] = {0, w13_off, 0};
      size_t l13[3] = {4 * rb1, INK_MOE_W13_TOP_B, y_len};
      *sig_p = xdna_dispatch_async(e->ctx, ex13, b13, o13, l13, 3, 0);
      e->npu_dispatches++;
    }
    // Overlap w13_tail (b128=16, 17) with NPU w13!
    for (int b = 16 + f_id; b < 18; b += K_f)
      ink_l2_fused_b128(e, w13_top, w13_tail, 2048, INK_H, ws13, sc + 4608, sc + 2304, b,
                        x_slab_buf, sx1 + m_off, mc, INK_H, gu_buf, w_loc, y_loc);
    ink_mini_barrier_wait(bar, lsense);
    if (f_id == 0) xdna_wait(e->ctx, *sig_p);
    ink_mini_barrier_wait(bar, lsense);

    // L1D MEGA-FUSION: unpack w13_top + tail -> SwiGLU -> pack lx2 & x2_slab!
    ink_pf_unpack_swiglu_pack_x2_so4_kt(
        e, e->y_pf_buf[0], sc + 4608, sc + 2304, sx1 + m_off, gu_buf, sc + 6912,
        mc, m_per_row, lx2, rb2, sx2 + m_off, x_slab_buf, f_id, K_f, bar, lsense);
    ink_mini_barrier_wait(bar, lsense);

    if (f_id == 0) {
      void* b2[3]  = {lx2, L->bo_moe, e->y_pf_buf[0]};
      size_t o2[3] = {0, w2_off, 0};
      size_t l2[3] = {4 * rb2, INK_MOE_W2_TOP_B, y_len};
      *sig_p = xdna_dispatch_async(e->ctx, ex2, b2, o2, l2, 3, 0);
      e->npu_dispatches++;
    }
    // Overlap w2_tail (b128=16, 17) with NPU w2!
    for (int b = 16 + f_id; b < 18; b += K_f)
      ink_l2_fused_b128(e, w2_top, w2_tail, 2048, INK_I_MOE_PAD, ws2, sc + 10496, sc + 8192, b,
                        x_slab_buf, sx2 + m_off, mc, INK_H, out_dst + (size_t)m_off * INK_H, w_loc, y_loc);
    // Once w2_tail finishes, x_slab_buf AND lx1_2304 are 100% FREE while NPU w2 is still flying!
    // Pre-pack NEXT expert's x1 (or next subchunk!) right inside the remaining NPU w2 window!
    if (is_last_sc && next_ex >= 0 && next_cnt > 0) {
      ink_mini_barrier_wait(bar, lsense);
      int nmc = (next_cnt > 512) ? 512 : next_cnt;
      int n_use256 = (nmc <= 256) ? 1 : 0;
      const float* nsc = L->moe_scales + (size_t)next_ex * INK_MOE_SC_FLOATS;
      ink_pf_pack_x_so4_kt(e, e->sc_min, next_toks, nsc, nmc, n_use256 ? 64 : 128, INK_H, INK_H,
                           n_use256 ? e->lx_pf256_2304[0] : e->lx_pf512_2304[0],
                           n_use256 ? e->lx_pf256_2304_row_b : e->lx_pf512_2304_row_b,
                           next_sx1, x_slab_buf, f_id, K_f, bar, lsense);
    }
    ink_mini_barrier_wait(bar, lsense);
    if (f_id == 0) xdna_wait(e->ctx, *sig_p);
    ink_mini_barrier_wait(bar, lsense);

    ink_pf_unpack_so4_y_kt(e->y_pf_buf[0], sc + 10496, sc + 8192, sx2 + m_off,
                           mc, m_per_row, 2048, INK_H, out_dst + (size_t)m_off * INK_H,
                           f_id, K_f, bar, lsense);
    ink_mini_barrier_wait(bar, lsense);
  }
}

static void ink_pf_unpack_i8_y(
    void* y_dma_buf, const float* rs, const float* sv, const float* sx,
    int M, int N, int out_stride, float* y_out
) {
  int n_passes = N / 1024;
  size_t y_bytes = (size_t)512 * (size_t)N * 2;
  ink_clflush_range(xdna_buf_ptr(y_dma_buf), y_bytes);
  const int16_t* y_raw = (const int16_t*)xdna_buf_ptr(y_dma_buf);
  size_t half_stride = (size_t)128 * 64;
  size_t r_stride    = (size_t)2 * half_stride;
  size_t pass_stride = (size_t)2 * r_stride;
  size_t pair_stride = (size_t)n_passes * pass_stride;
  size_t col_stride  = (size_t)2 * pair_stride;
  float shift_scale  = ((float)(1 << INK_PF_SH_OUT) / 32.0f) * 0.08838834764831845f;
  int nb128 = N / 128;
  int active_rows = (M + 127) / 128; if (active_rows > 4) active_rows = 4;

  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int r_idx = 0; r_idx < active_rows; ++r_idx) {
    for (int mb = 0; mb < 16; ++mb) {
      int tm0 = r_idx * 128 + mb * 8;
      if (tm0 >= M) continue;
      int cnt = M - tm0; if (cnt > 8) cnt = 8;
      int pair = r_idx >> 1, rip = r_idx & 1;
      size_t pr_off = (size_t)pair * pair_stride + (size_t)rip * r_stride
                    + (size_t)(mb >> 1) * 1024 + (size_t)(mb & 1) * 128;
      for (int b128 = 0; b128 < nb128; ++b128) {
        int n_base = b128 * 128;
        int np_i = b128 >> 3;
        size_t h_off = (size_t)((b128 >> 2) & 1) * half_stride;
        int cpair = b128 & 3;
        const int16_t* ps[2] = {
          y_raw + (size_t)(cpair * 2 + 0) * col_stride + (size_t)np_i * pass_stride + pr_off + h_off,
          y_raw + (size_t)(cpair * 2 + 1) * col_stride + (size_t)np_i * pass_stride + pr_off + h_off
        };
        const float* rs_p = rs + n_base;
        const float* sv_p = sv + n_base;
        for (int dm = 0; dm < cnt; ++dm) {
          int m = tm0 + dm;
          __m512 vsc = _mm512_set1_ps(sx[m] * shift_scale);
          __m512 v[8];
          for (int dc = 0; dc < 2; ++dc) {
            const int16_t* p = ps[dc];
            for (int nh = 0; nh < 2; ++nh) {
              for (int g = 0; g < 2; ++g) {
                int off0 = (nh * 2 + g) * 256 + dm * 8;
                int off1 = off0 + 64;
                __m128i s0 = _mm_loadu_si128((const __m128i*)(p + off0));
                __m128i s1 = _mm_loadu_si128((const __m128i*)(p + off1));
                __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
                int vi = dc * 4 + nh * 2 + g;
                __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
                v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(s16)), vrs);
              }
            }
          }
          ink_fwht128_unscaled_regs(v);
          float* dst = y_out + (size_t)m * out_stride + n_base;
          for (int i = 0; i < 8; ++i)
            _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
        }
      }
    }
  }
}

// =========================================================================
// Lifecycle & Slot/KV Block Management API
// =========================================================================
static void init_lx_pf_buf(ink_engine_t* e, int K, int m_per_row, const uint8_t* lut, void** out_buf, size_t* out_row_b) {
  size_t row_b = (size_t)INK_LUT_BYTES + (size_t)(K / 64) * (size_t)m_per_row * 64;
  void* b = xdna_alloc(e->ctx, 4 * row_b);
  uint8_t* p = (uint8_t*)xdna_buf_ptr(b);
  memset(p, 0, 4 * row_b);
  for (int r = 0; r < 4; ++r) memcpy(p + (size_t)r * row_b, lut, INK_LUT_BYTES);
  ink_clflush_range(p, 4 * row_b);
  *out_buf = b;
  *out_row_b = row_b;
}

static void init_lx_buf(ink_engine_t* e, int K, const uint8_t* lut, void** out_buf, size_t* out_row_b) {
  int q = (K / 64) / 4;
  size_t x_chunks = (size_t)((q * 512 + 4095) / 4096);
  size_t row_b = INK_LUT_BYTES + x_chunks * 4096;
  void* b = xdna_alloc(e->ctx, 4 * row_b);
  uint8_t* p = (uint8_t*)xdna_buf_ptr(b);
  memset(p, 0, 4 * row_b);
  for (int r = 0; r < 4; ++r) memcpy(p + (size_t)r * row_b, lut, INK_LUT_BYTES);
  ink_clflush_range(p, 4 * row_b);
  *out_buf = b;
  *out_row_b = row_b;
}

static float* alloc64_f(size_t n) {
  size_t bytes = ((n * sizeof(float) + 63u) & ~(size_t)63u);
  if (bytes >= 2u * 1024u * 1024u) return (float*)ink_alloc_huge(bytes);
  return (float*)aligned_alloc(64, bytes);
}

void* ink_engine_create_paged(
    void* ctx,
    const char* kernel_dir,
    const uint8_t* lut_16k,
    const int8_t* cb_i8_ptr,
    void* bo_dense,
    size_t dense_bytes,
    const uint16_t* embed_bf16,
    int max_seq,
    int num_kv_blocks
) {
  size_t e_sz = (sizeof(ink_engine_t) + 63u) & ~(size_t)63u;
  ink_engine_t* e = (ink_engine_t*)aligned_alloc(64, e_sz);
  if (!e) return NULL;
  memset(e, 0, e_sz);
  e->ctx = ctx;
  e->max_seq = max_seq;
  if (num_kv_blocks <= 0) num_kv_blocks = (max_seq + INK_KV_BLK - 1) / INK_KV_BLK;
  e->num_kv_blocks = num_kv_blocks;
  e->bo_dense = bo_dense;
  e->embed_bf16 = embed_bf16;
  memcpy(e->cb_u32, cb_i8_ptr, 2048 * 4);

  e->dense_ram = (uint8_t*)ink_alloc_huge(dense_bytes);
  if (e->dense_ram) memcpy(e->dense_ram, xdna_buf_ptr(bo_dense), dense_bytes);

  e->dense_vnni_max_m = 4;
  e->moe_vnni_max_m = 4;
  e->pf_npu_min_m = 512;
  e->npu_moe_min_cnt = -1;  // auto: 96 for M<512, 144 for M>=512
  e->npu_moe_max_ex = 12;
  e->npu_moe_feeders = 0;   // auto: 1 for M<512, 2 for M>=512
  e->lm_mode = 4;
  e->n_snaps_cur = 0;
  for (int i = 0; i < INK_MAX_SNAPS; ++i) { e->snap_m_cur[i] = -1; e->snap_conv_dst[i] = NULL; }

  ink_build_kt_map(2304, e->kt_map_2304);
  ink_build_kt_map(3072, e->kt_map_3072);
  ink_build_kt_map(1280, e->kt_map_1280);

  char path[512];
  snprintf(path, sizeof(path), "%s/so4_dec32_3072x2304.xdna", kernel_dir);
  e->ex_3072x2304 = xdna_load_elf(ctx, path, "so4_dec32_3072x2304");
  snprintf(path, sizeof(path), "%s/so4_dec32_1024x2304.xdna", kernel_dir);
  e->ex_1024x2304 = xdna_load_elf(ctx, path, "so4_dec32_1024x2304");
  snprintf(path, sizeof(path), "%s/so4_dec32_2048x3072.xdna", kernel_dir);
  e->ex_2048x3072 = xdna_load_elf(ctx, path, "so4_dec32_2048x3072");
  snprintf(path, sizeof(path), "%s/so4_dec32_2048x2304.xdna", kernel_dir);
  e->ex_2048x2304 = xdna_load_elf(ctx, path, "so4_dec32_2048x2304");
  snprintf(path, sizeof(path), "%s/so4_dec32_2048x1280.xdna", kernel_dir);
  e->ex_2048x1280 = xdna_load_elf(ctx, path, "so4_dec32_2048x1280");
  snprintf(path, sizeof(path), "%s/so4_dec32_100352x2304.xdna", kernel_dir);
  e->ex_100352x2304 = xdna_load_elf(ctx, path, "so4_dec32_100352x2304");
  if (!e->ex_3072x2304 || !e->ex_1024x2304 || !e->ex_2048x3072 ||
      !e->ex_2048x2304 || !e->ex_2048x1280 || !e->ex_100352x2304) {
    free(e->dense_ram); free(e); return NULL;
  }

  snprintf(path, sizeof(path), "%s/i8_pf512_128_3072x2304.xdna", kernel_dir);
  e->pf_3072x2304 = xdna_load_elf(ctx, path, "i8_pf512_128_3072x2304");
  snprintf(path, sizeof(path), "%s/i8_pf512_128_1024x2304.xdna", kernel_dir);
  e->pf_1024x2304 = xdna_load_elf(ctx, path, "i8_pf512_128_1024x2304");
  snprintf(path, sizeof(path), "%s/i8_pf512_128_2048x3072.xdna", kernel_dir);
  e->pf_2048x3072 = xdna_load_elf(ctx, path, "i8_pf512_128_2048x3072");
  snprintf(path, sizeof(path), "%s/i8_pf512_128_2048x2304.xdna", kernel_dir);
  e->pf_2048x2304 = xdna_load_elf(ctx, path, "i8_pf512_128_2048x2304");
  snprintf(path, sizeof(path), "%s/i8_pf512_128_2048x1280.xdna", kernel_dir);
  e->pf_2048x1280 = xdna_load_elf(ctx, path, "i8_pf512_128_2048x1280");
  e->has_i8_pf = (e->pf_3072x2304 && e->pf_1024x2304 && e->pf_2048x3072 && e->pf_2048x2304 && e->pf_2048x1280) ? 1 : 0;

  snprintf(path, sizeof(path), "%s/so4_pf256_2048x2304.xdna", kernel_dir);
  e->pf256_2048x2304 = xdna_load_elf(ctx, path, "so4_pf256_2048x2304");
  snprintf(path, sizeof(path), "%s/so4_pf256_2048x1280.xdna", kernel_dir);
  e->pf256_2048x1280 = xdna_load_elf(ctx, path, "so4_pf256_2048x1280");
  snprintf(path, sizeof(path), "%s/so4_pf512_2048x2304.xdna", kernel_dir);
  e->pf512_2048x2304 = xdna_load_elf(ctx, path, "so4_pf512_2048x2304");
  snprintf(path, sizeof(path), "%s/so4_pf512_2048x1280.xdna", kernel_dir);
  e->pf512_2048x1280 = xdna_load_elf(ctx, path, "so4_pf512_2048x1280");
  e->has_so4_pf = (e->pf256_2048x2304 && e->pf256_2048x1280 && e->pf512_2048x2304 && e->pf512_2048x1280) ? 1 : 0;
  e->npu_moe_mode = e->has_so4_pf ? 1 : 0;

  init_lx_buf(e, 2304, lut_16k, &e->lx_2304, &e->lx_2304_row_b);
  init_lx_buf(e, 3072, lut_16k, &e->lx_3072, &e->lx_3072_row_b);
  init_lx_buf(e, 1280, lut_16k, &e->lx_1280, &e->lx_1280_row_b);
  if (e->has_so4_pf) {
    for (int s = 0; s < 2; ++s) {
      init_lx_pf_buf(e, 2304,  64, lut_16k, &e->lx_pf256_2304[s], &e->lx_pf256_2304_row_b);
      init_lx_pf_buf(e, 1280,  64, lut_16k, &e->lx_pf256_1280[s], &e->lx_pf256_1280_row_b);
      init_lx_pf_buf(e, 2304, 128, lut_16k, &e->lx_pf512_2304[s], &e->lx_pf512_2304_row_b);
      init_lx_pf_buf(e, 1280, 128, lut_16k, &e->lx_pf512_1280[s], &e->lx_pf512_1280_row_b);
    }
  }
  e->y_dec_bytes = (size_t)(INK_LM_HALF_N / 512) * 32768;
  e->y_dec = xdna_alloc(ctx, e->y_dec_bytes);

  if (e->has_i8_pf) {
    size_t x2304_b = (size_t)4 * 3 * (2304 / 64) * 8192;
    size_t x3072_b = (size_t)4 * 2 * (3072 / 64) * 8192;
    for (int s = 0; s < 2; ++s) {
      e->w_i8_buf[s]  = xdna_alloc(ctx, (size_t)3072 * 2304);
      e->y_pf_buf[s]  = xdna_alloc(ctx, (size_t)512 * 3072 * 2);
      e->x_i8_2304[s] = xdna_alloc(ctx, x2304_b);
      e->x_i8_3072[s] = xdna_alloc(ctx, x3072_b);
      memset(xdna_buf_ptr(e->w_i8_buf[s]),  0, (size_t)3072 * 2304);
      memset(xdna_buf_ptr(e->y_pf_buf[s]),  0, (size_t)512 * 3072 * 2);
      memset(xdna_buf_ptr(e->x_i8_2304[s]), 0, x2304_b);
      memset(xdna_buf_ptr(e->x_i8_3072[s]), 0, x3072_b);
      ink_clflush_range(xdna_buf_ptr(e->w_i8_buf[s]),  (size_t)3072 * 2304);
      ink_clflush_range(xdna_buf_ptr(e->y_pf_buf[s]),  (size_t)512 * 3072 * 2);
      ink_clflush_range(xdna_buf_ptr(e->x_i8_2304[s]), x2304_b);
      ink_clflush_range(xdna_buf_ptr(e->x_i8_3072[s]), x3072_b);
    }
  }

  int max_thr = omp_get_max_threads();
  if (max_thr < 1) max_thr = 1;
  if (max_thr > 32) max_thr = 32;
  e->max_thr = max_thr;

  e->w_vnni_buf  = (int8_t*)ink_alloc_huge((size_t)max_thr * 196608);
  e->x_u8_pf     = (uint8_t*)ink_alloc_huge((size_t)INK_MAX_CHUNK * INK_Q_DIM);
  e->x_u8_pf_qkv = (uint8_t*)ink_alloc_huge((size_t)4 * INK_MAX_CHUNK * INK_H);
  size_t y_i32_bytes = (size_t)max_thr * (size_t)INK_MAX_CHUNK * 128 * sizeof(int32_t);
  size_t min_xb_bytes = (size_t)INK_MAX_CHUNK * INK_Q_DIM * sizeof(uint16_t);
  if (y_i32_bytes < min_xb_bytes) y_i32_bytes = min_xb_bytes;
  e->y_i32_pf   = (int32_t*)aligned_alloc(64, (y_i32_bytes + 63u) & ~(size_t)63u);
  e->thr_scores = alloc64_f((size_t)max_thr * 12 * (size_t)max_seq);
  e->sconv_dyn  = alloc64_f((size_t)INK_MAX_CHUNK * 32);

  e->moe_thr_gu       = alloc64_f((size_t)max_thr * INK_MOE_L2_MAX * INK_H);
  e->moe_thr_x1       = (uint8_t*)aligned_alloc(64, (size_t)max_thr * INK_MOE_L2_MAX * INK_H);
  e->moe_thr_x1_lin   = (uint8_t*)aligned_alloc(64, (size_t)max_thr * 8 * INK_H);
  e->moe_thr_x2       = (uint8_t*)aligned_alloc(64, (size_t)max_thr * INK_MOE_L2_MAX * INK_I_MOE_PAD);
  e->moe_thr_x2_lin   = (uint8_t*)aligned_alloc(64, (size_t)max_thr * 8 * INK_I_MOE_PAD);
  e->moe_exp_toks     = (int*)aligned_alloc(64, ((size_t)INK_N_EXPERTS * INK_MAX_CHUNK * sizeof(int) + 63u) & ~(size_t)63u);
  e->moe_exp_ks       = (int*)aligned_alloc(64, ((size_t)INK_N_EXPERTS * INK_MAX_CHUNK * sizeof(int) + 63u) & ~(size_t)63u);
  e->moe_top_idx      = (int*)aligned_alloc(64, ((size_t)INK_MAX_CHUNK * INK_TOP_K * sizeof(int) + 63u) & ~(size_t)63u);
  e->moe_top_w        = alloc64_f((size_t)INK_MAX_CHUNK * INK_TOP_K);
  e->moe_tok_out_slot = (int*)aligned_alloc(64, ((size_t)INK_MAX_CHUNK * INK_TOP_K * sizeof(int) + 63u) & ~(size_t)63u);

  // Allocate Global Paged Symmetric INT8 KV Pool in 2MB HugePages (3.14 GiB vs 6.00 GiB BF16!)
  size_t kv_slots = (size_t)INK_CACHE_LAYERS * (size_t)num_kv_blocks * INK_N_KV;
  e->kv_k_i8_pool    = (uint32_t*)ink_alloc_huge(kv_slots * 512 * sizeof(uint32_t));
  e->kv_k_scale_pool = (float*)   ink_alloc_huge(kv_slots *  16 * sizeof(float));
  e->kv_k_bias_pool  = (int32_t*) ink_alloc_huge(kv_slots *  16 * sizeof(int32_t));
  e->kv_v_i8_pool    = (uint32_t*)ink_alloc_huge(kv_slots * 512 * sizeof(uint32_t));
  e->kv_v_scale_pool = (float*)   ink_alloc_huge(kv_slots *  16 * sizeof(float));
  if (!e->kv_k_i8_pool || !e->kv_k_scale_pool || !e->kv_k_bias_pool || !e->kv_v_i8_pool || !e->kv_v_scale_pool) {
    free(e); return NULL;
  }
  memset(e->kv_k_scale_pool, 0, kv_slots * 16 * sizeof(float));
  memset(e->kv_k_bias_pool,  0, kv_slots * 16 * sizeof(int32_t));
  memset(e->kv_v_scale_pool, 0, kv_slots * 16 * sizeof(float));

  // Initialize 8 concurrent slots + default identity block table on slot 0 for legacy single-seq API
  for (int s = 0; s < INK_MAX_SLOTS; ++s) {
    e->slots[s].pos = 0;
    e->slots[s].n_blocks = 0;
    e->slots[s].conv_state = (float*)calloc(INK_CONV_STATE_FLOATS, sizeof(float));
  }
  int def_blks = (max_seq + INK_KV_BLK - 1) / INK_KV_BLK;
  if (def_blks > num_kv_blocks) def_blks = num_kv_blocks;
  if (def_blks > INK_MAX_BLOCKS) def_blks = INK_MAX_BLOCKS;
  e->slots[0].n_blocks = def_blks;
  for (int b = 0; b < def_blks; ++b) e->slots[0].block_table[b] = b;

  for (int k = 0; k < 8; ++k)
    e->spec_conv_hist[k] = (float*)aligned_alloc(64, (INK_CONV_STATE_BYTES + 63u) & ~(size_t)63u);

  e->h_cur         = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->h_nxt         = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->pre_loop_h    = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->prev_pass_h   = (uint16_t*)ink_alloc_huge((size_t)INK_MAX_CHUNK * INK_H * sizeof(uint16_t));
  e->prev_pass_blk = (uint16_t*)ink_alloc_huge((size_t)INK_MAX_CHUNK * INK_H * sizeof(uint16_t));
  for (int b = 0; b < 8; ++b) e->blk_pool[b] = (uint16_t*)ink_alloc_huge((size_t)INK_MAX_CHUNK * INK_H * sizeof(uint16_t));
  e->msg_buf       = alloc64_f((size_t)4 * INK_MAX_CHUNK * INK_H);
  e->sc_q_in       = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->sc_k_in       = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->sc_v_in       = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->sc_Q          = alloc64_f((size_t)INK_MAX_CHUNK * INK_Q_DIM);
  e->sc_K          = alloc64_f((size_t)INK_MAX_CHUNK * INK_KV_DIM);
  e->sc_V          = alloc64_f((size_t)INK_MAX_CHUNK * INK_KV_DIM);
  e->sc_gate       = alloc64_f((size_t)INK_MAX_CHUNK * INK_Q_DIM);
  e->sc_aout       = alloc64_f((size_t)INK_MAX_CHUNK * INK_Q_DIM);
  e->sc_min        = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->sc_mout       = alloc64_f((size_t)INK_MAX_CHUNK * INK_H);
  e->ex_gu         = alloc64_f((size_t)INK_MAX_CHUNK * (INK_N_HEADS * INK_D_REL));
  e->ex_out        = alloc64_f((size_t)INK_MAX_CHUNK * INK_N_HEADS);
  e->all_logits    = alloc64_f((size_t)8 * 2 * INK_LM_HALF_N);
  e->q_in_bf16     = (uint16_t*)aligned_alloc(64, (size_t)INK_MAX_CHUNK * INK_H * sizeof(uint16_t));

  size_t max_assign = (size_t)INK_MAX_CHUNK * INK_TOP_K;
  e->moe_fused_gu  = alloc64_f((size_t)INK_HUGE_BATCH * INK_H);
  e->moe_fused_act = alloc64_f((size_t)256 * INK_I_MOE_PAD);
  e->moe_fused_out = alloc64_f(max_assign * INK_H);
  e->moe_x_slab    = (uint8_t*)ink_alloc_huge((size_t)INK_HUGE_BATCH * INK_H);
  e->moe_x_lin     = (uint8_t*)aligned_alloc(64, (size_t)1024 * INK_H);
  return e;
}

// Backwards-compatible wrapper
void* ink_engine_create(
    void* ctx, const char* kernel_dir, const uint8_t* lut_16k, const int8_t* cb_i8_ptr,
    void* bo_dense, size_t dense_bytes, const uint16_t* embed_bf16, int max_seq
) {
  int blks = (max_seq + INK_KV_BLK - 1) / INK_KV_BLK;
  if (blks < 1024) blks = 1024;
  return ink_engine_create_paged(ctx, kernel_dir, lut_16k, cb_i8_ptr, bo_dense, dense_bytes, embed_bf16, max_seq, blks);
}

void ink_engine_set_policy(void* handle, int dense_vnni_max_m, int moe_vnni_max_m, int pf_npu_min_m, int lm_mode) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (dense_vnni_max_m > 8) dense_vnni_max_m = 8;
  if (moe_vnni_max_m > 8) moe_vnni_max_m = 8;
  e->dense_vnni_max_m = dense_vnni_max_m;
  e->moe_vnni_max_m = moe_vnni_max_m;
  e->pf_npu_min_m = pf_npu_min_m;
  e->lm_mode = lm_mode;
}

void ink_engine_set_npu_moe(void* handle, int min_cnt, int max_ex) {
  ink_engine_t* e = (ink_engine_t*)handle;
  e->npu_moe_min_cnt = min_cnt;
  e->npu_moe_max_ex = max_ex;
}

void ink_engine_set_npu_moe_ex(void* handle, int min_cnt, int max_ex, int n_feeders) {
  ink_engine_t* e = (ink_engine_t*)handle;
  e->npu_moe_min_cnt = min_cnt;
  e->npu_moe_max_ex = max_ex;
  if (n_feeders < 0) n_feeders = 0;
  if (n_feeders > 4) n_feeders = 4;
  e->npu_moe_feeders = n_feeders;
}

void ink_engine_set_npu_moe_mode(void* handle, int mode) {
  ink_engine_t* e = (ink_engine_t*)handle;
  e->npu_moe_mode = (mode && e->has_so4_pf) ? 1 : 0;
}

void ink_engine_set_layer_moe_bo(void* handle, int l, void* bo_moe, size_t nbytes) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (!e || l < 0 || l >= INK_N_LAYERS) return;
  e->layers[l].bo_moe = bo_moe;
  if (bo_moe && nbytes > 0) ink_clflush_range(xdna_buf_ptr(bo_moe), nbytes);
}

void ink_engine_reset_stats(void* handle) {
  ink_engine_t* e = (ink_engine_t*)handle;
  e->t_dense = e->t_attn = e->t_moe = e->t_lm = e->t_misc = e->t_npu = 0.0;
  e->npu_dispatches = 0;
}

void ink_engine_slot_reset(void* handle, int slot) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (slot < 0 || slot >= INK_MAX_SLOTS) return;
  e->slots[slot].pos = 0;
  memset(e->slots[slot].conv_state, 0, INK_CONV_STATE_BYTES);
}

void ink_engine_slot_set_pos(void* handle, int slot, int pos) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (slot < 0 || slot >= INK_MAX_SLOTS) return;
  e->slots[slot].pos = pos;
}

int ink_engine_slot_get_pos(void* handle, int slot) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (slot < 0 || slot >= INK_MAX_SLOTS) return -1;
  return e->slots[slot].pos;
}

void ink_engine_slot_set_blocks(void* handle, int slot, const int32_t* block_ids, int n_blocks) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (slot < 0 || slot >= INK_MAX_SLOTS) return;
  if (n_blocks > INK_MAX_BLOCKS) n_blocks = INK_MAX_BLOCKS;
  e->slots[slot].n_blocks = n_blocks;
  if (n_blocks > 0 && block_ids) memcpy(e->slots[slot].block_table, block_ids, (size_t)n_blocks * sizeof(int32_t));
}

void ink_engine_slot_save_conv(void* handle, int slot, void* dst) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (slot < 0 || slot >= INK_MAX_SLOTS || !dst) return;
  memcpy(dst, e->slots[slot].conv_state, INK_CONV_STATE_BYTES);
}

void ink_engine_slot_load_conv(void* handle, int slot, const void* src) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (slot < 0 || slot >= INK_MAX_SLOTS || !src) return;
  memcpy(e->slots[slot].conv_state, src, INK_CONV_STATE_BYTES);
}

void ink_engine_copy_kv_block(void* handle, int dst_blk, int src_blk) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (dst_blk < 0 || dst_blk >= e->num_kv_blocks || src_blk < 0 || src_blk >= e->num_kv_blocks) return;
  #pragma omp parallel for schedule(static)
  for (int c = 0; c < INK_CACHE_LAYERS; ++c) {
    size_t di = ((size_t)c * (size_t)e->num_kv_blocks + (size_t)dst_blk) * INK_N_KV;
    size_t si = ((size_t)c * (size_t)e->num_kv_blocks + (size_t)src_blk) * INK_N_KV;
    memcpy(e->kv_k_i8_pool    + di * 512, e->kv_k_i8_pool    + si * 512, INK_N_KV * 512 * sizeof(uint32_t));
    memcpy(e->kv_k_scale_pool + di *  16, e->kv_k_scale_pool + si *  16, INK_N_KV *  16 * sizeof(float));
    memcpy(e->kv_k_bias_pool  + di *  16, e->kv_k_bias_pool  + si *  16, INK_N_KV *  16 * sizeof(int32_t));
    memcpy(e->kv_v_i8_pool    + di * 512, e->kv_v_i8_pool    + si * 512, INK_N_KV * 512 * sizeof(uint32_t));
    memcpy(e->kv_v_scale_pool + di *  16, e->kv_v_scale_pool + si *  16, INK_N_KV *  16 * sizeof(float));
  }
}

void ink_engine_spec_commit(void* handle, int slot, int n_accept) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (slot < 0 || slot >= INK_MAX_SLOTS || n_accept < 1 || n_accept > 8) return;
  e->slots[slot].pos = e->spec_old_pos + n_accept;
  memcpy(e->slots[slot].conv_state, e->spec_conv_hist[n_accept - 1], INK_CONV_STATE_BYTES);
}

void ink_engine_reset(void* handle) {
  ink_engine_slot_reset(handle, 0);
}

void ink_engine_destroy(void* handle) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (!e) return;
  for (int l = 0; l < INK_N_LAYERS; ++l) {
    ink_layer_t* L = &e->layers[l];
    free(L->attn_res_q_bf16); free(L->mlp_res_q_bf16);
    free(L->wo_ud_tail_bf16); free(L->wr_du_bf16); free(L->rel_proj_pack); free(L->sink_proj_bf16);
    free(L->router_w_bf16); free(L->moe_tail_tr);
    free(L->k_sconv_w_t); free(L->v_sconv_w_t); free(L->attn_sconv_w_t); free(L->mlp_sconv_w_t);
    if (L->has_ctrl) {
      free(L->ctrl_q.down_bf16);   free(L->ctrl_q.forget_bf16);   free(L->ctrl_q.gain_bf16);
      free(L->ctrl_k.down_bf16);   free(L->ctrl_k.forget_bf16);   free(L->ctrl_k.gain_bf16);
      free(L->ctrl_v.down_bf16);   free(L->ctrl_v.forget_bf16);   free(L->ctrl_v.gain_bf16);
      free(L->ctrl_mlp.down_bf16); free(L->ctrl_mlp.forget_bf16); free(L->ctrl_mlp.gain_bf16);
    }
  }
  for (int s = 0; s < INK_MAX_SLOTS; ++s) free(e->slots[s].conv_state);
  for (int k = 0; k < 8; ++k) free(e->spec_conv_hist[k]);
  free(e->kv_k_i8_pool); free(e->kv_k_scale_pool); free(e->kv_k_bias_pool);
  free(e->kv_v_i8_pool); free(e->kv_v_scale_pool);
  free(e->dense_ram); free(e->w_vnni_buf); free(e->x_u8_pf); free(e->x_u8_pf_qkv); free(e->y_i32_pf);
  free(e->thr_scores); free(e->sconv_dyn);
  free(e->moe_thr_gu); free(e->moe_thr_x1); free(e->moe_thr_x1_lin);
  free(e->moe_thr_x2); free(e->moe_thr_x2_lin);
  free(e->moe_exp_toks); free(e->moe_exp_ks); free(e->moe_top_idx);
  free(e->moe_top_w); free(e->moe_tok_out_slot);
  free(e->output_query_bf16); free(e->msg_queries_bf16);
  free(e->h_cur); free(e->h_nxt); free(e->pre_loop_h); free(e->prev_pass_h); free(e->prev_pass_blk);
  for (int b = 0; b < 8; ++b) free(e->blk_pool[b]);
  free(e->msg_buf); free(e->sc_q_in); free(e->sc_k_in); free(e->sc_v_in);
  free(e->sc_Q); free(e->sc_K); free(e->sc_V); free(e->sc_gate); free(e->sc_aout);
  free(e->sc_min); free(e->sc_mout);
  free(e->ex_gu); free(e->ex_out); free(e->all_logits);
  free(e->q_in_bf16);
  free(e->moe_fused_gu); free(e->moe_fused_act); free(e->moe_fused_out);
  free(e->moe_x_slab); free(e->moe_x_lin);

  for (int s = 0; s < 2; ++s) {
    if (e->w_i8_buf[s])  xdna_free(e->w_i8_buf[s]);
    if (e->y_pf_buf[s])  xdna_free(e->y_pf_buf[s]);
    if (e->x_i8_2304[s]) xdna_free(e->x_i8_2304[s]);
    if (e->x_i8_3072[s]) xdna_free(e->x_i8_3072[s]);
    if (e->lx_pf256_2304[s]) xdna_free(e->lx_pf256_2304[s]);
    if (e->lx_pf256_1280[s]) xdna_free(e->lx_pf256_1280[s]);
    if (e->lx_pf512_2304[s]) xdna_free(e->lx_pf512_2304[s]);
    if (e->lx_pf512_1280[s]) xdna_free(e->lx_pf512_1280[s]);
  }
  if (e->lx_2304) xdna_free(e->lx_2304);
  if (e->lx_3072) xdna_free(e->lx_3072);
  if (e->lx_1280) xdna_free(e->lx_1280);
  if (e->y_dec)   xdna_free(e->y_dec);
  if (e->ex_3072x2304) xdna_free_elf(e->ex_3072x2304);
  if (e->ex_1024x2304) xdna_free_elf(e->ex_1024x2304);
  if (e->ex_2048x3072) xdna_free_elf(e->ex_2048x3072);
  if (e->ex_2048x2304) xdna_free_elf(e->ex_2048x2304);
  if (e->ex_2048x1280) xdna_free_elf(e->ex_2048x1280);
  if (e->ex_100352x2304) xdna_free_elf(e->ex_100352x2304);
  if (e->pf_3072x2304) xdna_free_elf(e->pf_3072x2304);
  if (e->pf_1024x2304) xdna_free_elf(e->pf_1024x2304);
  if (e->pf_2048x3072) xdna_free_elf(e->pf_2048x3072);
  if (e->pf_2048x2304) xdna_free_elf(e->pf_2048x2304);
  if (e->pf_2048x1280) xdna_free_elf(e->pf_2048x1280);
  if (e->pf256_2048x2304) xdna_free_elf(e->pf256_2048x2304);
  if (e->pf256_2048x1280) xdna_free_elf(e->pf256_2048x1280);
  if (e->pf512_2048x2304) xdna_free_elf(e->pf512_2048x2304);
  if (e->pf512_2048x1280) xdna_free_elf(e->pf512_2048x1280);
  free(e);
}

void ink_engine_set_globals(
    void* handle,
    const float* embed_norm, const float* final_norm,
    const float* output_query, const float* msg_queries,
    size_t lm0_off, size_t lm0_len, const float* lm0_su, const float* lm0_sv, const float* lm0_rs, const int32_t* lm0_ws,
    size_t lm1_off, size_t lm1_len, const float* lm1_su, const float* lm1_sv, const float* lm1_rs, const int32_t* lm1_ws
) {
  ink_engine_t* e = (ink_engine_t*)handle;
  e->embed_norm = embed_norm; e->final_norm = final_norm;
  e->output_query = output_query; e->msg_queries = msg_queries;
  e->output_query_bf16 = alloc_convert_bf16(output_query, INK_H);
  e->msg_queries_bf16  = alloc_convert_bf16(msg_queries, (size_t)(INK_LOOP_END - INK_LOOP_START) * 4 * INK_H);
  e->lm_head_0 = (ink_lin_t){lm0_off, lm0_len, INK_LM_HALF_N, INK_H, lm0_su, lm0_sv, lm0_rs, lm0_ws};
  e->lm_head_1 = (ink_lin_t){lm1_off, lm1_len, INK_LM_HALF_N, INK_H, lm1_su, lm1_sv, lm1_rs, lm1_ws};
}

void ink_engine_set_layer_dense(
    void* handle, int l, int is_local,
    const float* attn_res_q, const float* mlp_res_q,
    const float* attn_norm, const float* q_norm, const float* k_norm, const float* v_norm, const float* mlp_norm,
    size_t wq_off, size_t wq_len, const float* wq_su, const float* wq_sv, const float* wq_rs, const int32_t* wq_ws,
    size_t wg_off, size_t wg_len, const float* wg_su, const float* wg_sv, const float* wg_rs, const int32_t* wg_ws,
    size_t wk_off, size_t wk_len, const float* wk_su, const float* wk_sv, const float* wk_rs, const int32_t* wk_ws,
    size_t wv_off, size_t wv_len, const float* wv_su, const float* wv_sv, const float* wv_rs, const int32_t* wv_ws,
    size_t wo_off, size_t wo_len, const float* wo_su, const float* wo_sv, const float* wo_rs, const int32_t* wo_ws,
    const float* wo_tail
) {
  ink_layer_t* L = &((ink_engine_t*)handle)->layers[l];
  L->is_local = is_local;
  L->attn_res_q = attn_res_q; L->mlp_res_q = mlp_res_q;
  L->attn_res_q_bf16 = attn_res_q ? alloc_convert_bf16(attn_res_q, (size_t)(is_local ? 1 : 3) * INK_H) : NULL;
  L->mlp_res_q_bf16  = mlp_res_q  ? alloc_convert_bf16(mlp_res_q, INK_H) : NULL;
  L->attn_norm = attn_norm; L->q_input_norm = q_norm; L->k_input_norm = k_norm; L->v_input_norm = v_norm; L->mlp_norm = mlp_norm;
  L->wq_du     = (ink_lin_t){wq_off, wq_len, INK_Q_DIM,  INK_H,     wq_su, wq_sv, wq_rs, wq_ws};
  L->gate_attn = (ink_lin_t){wg_off, wg_len, INK_Q_DIM,  INK_H,     wg_su, wg_sv, wg_rs, wg_ws};
  L->wk_dv     = (ink_lin_t){wk_off, wk_len, INK_KV_DIM, INK_H,     wk_su, wk_sv, wk_rs, wk_ws};
  L->wv_dv     = (ink_lin_t){wv_off, wv_len, INK_KV_DIM, INK_H,     wv_su, wv_sv, wv_rs, wv_ws};
  L->wo_ud_top = (ink_lin_t){wo_off, wo_len, 2048,       INK_Q_DIM, wo_su, wo_sv, wo_rs, wo_ws};
  L->wo_ud_tail_bf16 = alloc_convert_bf16(wo_tail, (size_t)256 * INK_Q_DIM);
}

static float* alloc_transpose_sconv_w(const float* src, int C) {
  if (!src) return NULL;
  size_t bytes = ((size_t)4 * (size_t)C * sizeof(float) + 63u) & ~(size_t)63u;
  float* dst = (float*)aligned_alloc(64, bytes);
  if (!dst) return NULL;
  for (int c = 0; c < C; ++c) {
    dst[0 * C + c] = src[c * 4 + 0];
    dst[1 * C + c] = src[c * 4 + 1];
    dst[2 * C + c] = src[c * 4 + 2];
    dst[3 * C + c] = src[c * 4 + 3];
  }
  return dst;
}

static void transpose_tail_mat(const uint8_t* src, uint8_t* dst, int K) {
  int nb8 = K / 8;
  for (int tb = 0; tb < 2; ++tb) {
    uint8_t* d_tb = dst + (size_t)tb * (size_t)nb8 * 384;
    for (int kb = 0; kb < nb8; ++kb) {
      const uint8_t* s = src + ((size_t)kb * 8 + (size_t)tb * 4) * 96;
      memcpy(d_tb + (size_t)kb * 384, s, 384);
    }
  }
}

void ink_engine_set_layer_aux(
    void* handle, int l,
    const float* q_l2_scale, const float* rel_l2_scale,
    const float* wr_du, const float* rel_proj, const float* sink_proj,
    const float* k_sconv_w, const float* v_sconv_w,
    const float* k_sconv_static, const float* k_sconv_proj,
    const float* v_sconv_static, const float* v_sconv_proj,
    const float* attn_sconv_w, const float* mlp_sconv_w,
    const float* router_w, const float* router_b,
    const uint8_t* moe_top_ptr, const uint8_t* moe_tail_raw, const float* moe_scales, const int32_t* moe_wsum
) {
  ink_layer_t* L = &((ink_engine_t*)handle)->layers[l];
  L->q_l2_scale = q_l2_scale; L->rel_l2_scale = rel_l2_scale;
  L->wr_du_bf16 = alloc_convert_bf16(wr_du, (size_t)INK_N_HEADS * INK_D_REL * INK_H);
  L->rel_proj_pack = (float*)aligned_alloc(64, (size_t)INK_D_REL * INK_REL_EXTENT * sizeof(float));
  for (int db = 0; db < INK_REL_EXTENT / 16; ++db) {
    for (int r = 0; r < INK_D_REL; ++r) {
      memcpy(L->rel_proj_pack + (size_t)db * (INK_D_REL * 16) + r * 16,
             rel_proj + (size_t)r * INK_REL_EXTENT + db * 16, 16 * sizeof(float));
    }
  }
  L->sink_proj_bf16 = alloc_convert_bf16(sink_proj, (size_t)INK_N_HEADS * INK_H);
  L->k_sconv_w = k_sconv_w; L->v_sconv_w = v_sconv_w;
  L->k_sconv_static = k_sconv_static; L->k_sconv_proj = k_sconv_proj;
  L->v_sconv_static = v_sconv_static; L->v_sconv_proj = v_sconv_proj;
  L->attn_sconv_w = attn_sconv_w; L->mlp_sconv_w = mlp_sconv_w;
  L->k_sconv_w_t = alloc_transpose_sconv_w(k_sconv_w, INK_KV_DIM);
  L->v_sconv_w_t = alloc_transpose_sconv_w(v_sconv_w, INK_KV_DIM);
  L->attn_sconv_w_t = alloc_transpose_sconv_w(attn_sconv_w, INK_H);
  L->mlp_sconv_w_t  = alloc_transpose_sconv_w(mlp_sconv_w,  INK_H);
  L->router_w_bf16 = alloc_convert_bf16(router_w, (size_t)INK_N_EXPERTS * INK_H);
  L->router_b = router_b;
  L->moe_top_ptr = moe_top_ptr;
  L->moe_scales = moe_scales;
  L->moe_wsum = moe_wsum;

  size_t tail_bytes = (size_t)INK_N_EXPERTS * INK_MOE_TAIL_STRIDE;
  L->moe_tail_tr = (uint8_t*)ink_alloc_huge(tail_bytes);
  #pragma omp parallel for schedule(static)
  for (int ex = 0; ex < INK_N_EXPERTS; ++ex) {
    const uint8_t* s = moe_tail_raw + (size_t)ex * INK_MOE_TAIL_STRIDE;
    uint8_t* d = L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE;
    transpose_tail_mat(s, d, INK_H);
    transpose_tail_mat(s + INK_MOE_W13_TAIL_B, d + INK_MOE_W13_TAIL_B, INK_I_MOE_PAD);
  }
}

void ink_engine_set_layer_ctrls(
    void* handle, int l,
    const float* q_d, const float* q_f, const float* q_g,
    const float* k_d, const float* k_f, const float* k_g,
    const float* v_d, const float* v_f, const float* v_g,
    const float* m_d, const float* m_f, const float* m_g
) {
  ink_layer_t* L = &((ink_engine_t*)handle)->layers[l];
  L->has_ctrl = 1;
  L->ctrl_q   = (ink_ctrl_t){alloc_pack_bf16_nb16(q_d, INK_GATE_RANK, 2*INK_H), alloc_pack_bf16_nb16(q_f, INK_H, INK_GATE_RANK), alloc_pack_bf16_nb16(q_g, INK_H, INK_GATE_RANK)};
  L->ctrl_k   = (ink_ctrl_t){alloc_pack_bf16_nb16(k_d, INK_GATE_RANK, 2*INK_H), alloc_pack_bf16_nb16(k_f, INK_H, INK_GATE_RANK), alloc_pack_bf16_nb16(k_g, INK_H, INK_GATE_RANK)};
  L->ctrl_v   = (ink_ctrl_t){alloc_pack_bf16_nb16(v_d, INK_GATE_RANK, 2*INK_H), alloc_pack_bf16_nb16(v_f, INK_H, INK_GATE_RANK), alloc_pack_bf16_nb16(v_g, INK_H, INK_GATE_RANK)};
  L->ctrl_mlp = (ink_ctrl_t){alloc_pack_bf16_nb16(m_d, INK_GATE_RANK, 2*INK_H), alloc_pack_bf16_nb16(m_f, INK_H, INK_GATE_RANK), alloc_pack_bf16_nb16(m_g, INK_H, INK_GATE_RANK)};
}

// =========================================================================
// Activation RHT128 Quantizer & V8b_reg Kernels (MM=1,2,3,4)
// =========================================================================
static inline const int* ink_kt_map(const ink_engine_t* e, int K) {
  if (K == 2304) return e->kt_map_2304;
  if (K == 3072) return e->kt_map_3072;
  return e->kt_map_1280;
}

static inline void ink_quant_x_vnni_1(
    const ink_engine_t* e, const float* xm, const float* su, int K,
    float* sx_out, uint8_t* x_u8_slab, uint8_t* x_u8_lin
) {
  const int* kt_map = ink_kt_map(e, K);
  int k_tiles = K / 64;
  const __m512i v128 = _mm512_set1_epi8((char)128);
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);

  float xrot[3072] __attribute__((aligned(64)));
  int8_t xq[3072] __attribute__((aligned(64)));
  __m512 vmax = _mm512_setzero_ps();
  for (int b = 0; b < K; b += 128) {
    __m512 v[8];
    for (int i = 0; i < 8; ++i)
      v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i*16), _mm512_loadu_ps(su + b + i*16));
    ink_fwht128_regs(v);
    for (int i = 0; i < 8; ++i) {
      _mm512_store_ps(xrot + b + i*16, v[i]);
      vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
    }
  }
  float amax = _mm512_reduce_max_ps(vmax);
  float sx = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
  *sx_out = sx;
  __m512 vinv = _mm512_set1_ps(1.0f / sx);
  for (int k = 0; k < K; k += 16) {
    __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
    _mm_storeu_si128((__m128i*)(xq + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
  }
  if (x_u8_lin) {
    for (int k = 0; k < K; k += 64)
      _mm512_store_si512((void*)(x_u8_lin + k), _mm512_add_epi8(_mm512_load_si512((const void*)(xq + k)), v128));
  }
  if (x_u8_slab) {
    for (int io = 0; io < k_tiles; ++io)
      _mm512_store_si512((void*)(x_u8_slab + io * 64), _mm512_add_epi8(_mm512_load_si512((const void*)(xq + kt_map[io] * 64)), v128));
  }
}

static const int8_t INK_TR8X8[64] __attribute__((aligned(64))) = {
   0, 8,16,24,32,40,48,56,  1, 9,17,25,33,41,49,57,
   2,10,18,26,34,42,50,58,  3,11,19,27,35,43,51,59,
   4,12,20,28,36,44,52,60,  5,13,21,29,37,45,53,61,
   6,14,22,30,38,46,54,62,  7,15,23,31,39,47,55,63
};

static const int32_t INK_EVEN16[16] __attribute__((aligned(64))) = {
  0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30
};
static const int32_t INK_ODD16[16] __attribute__((aligned(64))) = {
  1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31
};

static inline void ink_vnni_unified_b128_m1(
    const uint32_t* cb, const uint8_t* slab, const int32_t* wsum,
    const float* rs, const float* sv, int N, int K, int b128,
    const uint8_t* x0, float sx0, float* y_out,
    int vocab_lim, int row_offset, float* best_v, int* best_i
) {
  int n_passes = N / 512, k_tiles = K / 64;
  int np_i = b128 >> 2, cpair = b128 & 3, n_base = b128 * 128;
  const __m512i tr8x8 = _mm512_load_si512((const void*)INK_TR8X8);
  const __m512i rot1  = _mm512_load_si512((const void*)INK_ROT1_EARLY);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i v7_64 = _mm512_set1_epi8(7);
  const float inv32 = 1.0f / 32.0f;
  const float* rs_p = rs + n_base;
  const float* sv_p = sv + n_base;
  const __m512 vscm = _mm512_set1_ps(sx0 * inv32);
  __m512 v[8];

  for (int dc = 0; dc < 2; ++dc) {
    int col = cpair * 2 + dc;
    const uint8_t* p_cur = slab + (size_t)(col * n_passes + np_i) * (size_t)k_tiles * 1536;
    __m512i acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = _mm512_setzero_si512();
    for (int io = 0; io < k_tiles; ++io) {
      _mm_prefetch((const char*)(p_cur + 1536), _MM_HINT_T0);
      _mm_prefetch((const char*)(p_cur + 3072), _MM_HINT_T0);
      __m512i xvs[8];
      for (int kb = 0; kb < 8; ++kb) { uint64_t x8; memcpy(&x8, x0 + (io * 8 + kb) * 8, 8); xvs[kb] = _mm512_set1_epi64((long long)x8); }
      for (int nh = 0; nh < 2; ++nh) {
        __m512i a0 = acc[nh * 4 + 0], a1 = acc[nh * 4 + 1], a2 = acc[nh * 4 + 2], a3 = acc[nh * 4 + 3];
        for (int kp = 0; kp < 4; ++kp) {
          const uint8_t* p = p_cur; p_cur += 192;
          for (int hi = 0; hi < 2; ++hi) {
            __m512i xv = xvs[kp * 2 + hi];
            __m512i w0, w1, w2, w3;
            INK_DEQ_B64_REG(p + hi * 64, p + 128 + hi * 32, cb, rot1, v7_64, vzero, w0, w1, w2, w3);
            a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_permutexvar_epi8(tr8x8, w0));
            a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_permutexvar_epi8(tr8x8, w1));
            a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_permutexvar_epi8(tr8x8, w2));
            a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_permutexvar_epi8(tr8x8, w3));
          }
        }
        acc[nh * 4 + 0] = a0; acc[nh * 4 + 1] = a1; acc[nh * 4 + 2] = a2; acc[nh * 4 + 3] = a3;
      }
    }
    const __m512i veven = _mm512_load_si512((const void*)INK_EVEN16);
    const __m512i vodd  = _mm512_load_si512((const void*)INK_ODD16);
    for (int g = 0; g < 4; ++g) {
      int vi = dc * 4 + g;
      int noff = vi * 16;
      __m512i s = _mm512_add_epi32(_mm512_permutex2var_epi32(acc[2 * g], veven, acc[2 * g + 1]),
                                   _mm512_permutex2var_epi32(acc[2 * g], vodd,  acc[2 * g + 1]));
      __m512i ai = _mm512_sub_epi32(s, _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum + n_base + noff)), 7));
      __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + noff), vscm);
      v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(ai), vrs);
    }
  }

  ink_fwht128_regs(v);
  if (y_out) {
    float* dst = y_out + n_base;
    for (int i = 0; i < 8; ++i)
      _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
  } else if (best_v && best_i) {
    float tmp[128] __attribute__((aligned(64)));
    __m512 vmax = _mm512_set1_ps(-1e30f);
    for (int i = 0; i < 8; ++i) {
      __m512 yv = _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16));
      _mm512_store_ps(tmp + i * 16, yv);
      vmax = _mm512_max_ps(vmax, yv);
    }
    int base_g = row_offset + n_base;
    if (base_g < vocab_lim && _mm512_reduce_max_ps(vmax) > *best_v) {
      int lim = vocab_lim - base_g; if (lim > 128) lim = 128;
      float bv = *best_v; int bi = *best_i;
      for (int i = 0; i < lim; ++i) { if (tmp[i] > bv) { bv = tmp[i]; bi = base_g + i; } }
      *best_v = bv; *best_i = bi;
    }
  }
}

// Wave 5A2: 100% Sequential 1.0x DRAM Stream (io outer!) + Zero-Inner-Spill L1D nh-half accumulator reload!
#define DEFINE_UNIFIED_B128_MM(MM) \
static __attribute__((noinline)) void ink_vnni_unified_b128_m##MM( \
    const uint32_t* cb, const uint8_t* slab, const int32_t* wsum, \
    const float* rs, const float* sv, int N, int K, int b128, \
    const uint8_t* x_base, int x_stride, const float* sx, \
    int out_stride, float* y_out \
) { \
  int n_passes = N / 512, k_tiles = K / 64; \
  int np_i = b128 >> 2, cpair = b128 & 3, n_base = b128 * 128; \
  const __m512i tr8x8 = _mm512_load_si512((const void*)INK_TR8X8); \
  const __m512i rot1  = _mm512_load_si512((const void*)INK_ROT1_EARLY); \
  const __m512i vzero = _mm512_setzero_si512(); \
  const __m512i v7_64 = _mm512_set1_epi8(7); \
  const float inv32 = 1.0f / 32.0f; \
  int32_t dots[MM][128] __attribute__((aligned(64))); \
  for (int dc = 0; dc < 2; ++dc) { \
    int col = cpair * 2 + dc; \
    const uint8_t* p_cur = slab + (size_t)(col * n_passes + np_i) * (size_t)k_tiles * 1536; \
    __m512i acc_mem[2][MM][4] __attribute__((aligned(64))); \
    memset(acc_mem, 0, sizeof(acc_mem)); \
    for (int io = 0; io < k_tiles; ++io) { \
      _mm_prefetch((const char*)(p_cur + 1536), _MM_HINT_T0); \
      _mm_prefetch((const char*)(p_cur + 3072), _MM_HINT_T0); \
      for (int nh = 0; nh < 2; ++nh) { \
        __m512i a[MM][4]; \
        for (int m = 0; m < MM; ++m) { a[m][0] = acc_mem[nh][m][0]; a[m][1] = acc_mem[nh][m][1]; a[m][2] = acc_mem[nh][m][2]; a[m][3] = acc_mem[nh][m][3]; } \
        for (int kp = 0; kp < 4; ++kp) { \
          const uint8_t* p = p_cur; p_cur += 192; \
          for (int hi = 0; hi < 2; ++hi) { \
            int kb_off = (io * 8 + kp * 2 + hi) * 8; \
            __m512i w0, w1, w2, w3; \
            INK_DEQ_B64_REG(p + hi * 64, p + 128 + hi * 32, cb, rot1, v7_64, vzero, w0, w1, w2, w3); \
            __m512i wt0 = _mm512_permutexvar_epi8(tr8x8, w0); \
            __m512i wt1 = _mm512_permutexvar_epi8(tr8x8, w1); \
            __m512i wt2 = _mm512_permutexvar_epi8(tr8x8, w2); \
            __m512i wt3 = _mm512_permutexvar_epi8(tr8x8, w3); \
            for (int m = 0; m < MM; ++m) { \
              uint64_t x8; memcpy(&x8, x_base + (size_t)m * x_stride + kb_off, 8); \
              __m512i xv = _mm512_set1_epi64((long long)x8); \
              a[m][0] = _mm512_dpbusd_epi32(a[m][0], xv, wt0); \
              a[m][1] = _mm512_dpbusd_epi32(a[m][1], xv, wt1); \
              a[m][2] = _mm512_dpbusd_epi32(a[m][2], xv, wt2); \
              a[m][3] = _mm512_dpbusd_epi32(a[m][3], xv, wt3); \
            } \
          } \
        } \
        for (int m = 0; m < MM; ++m) { acc_mem[nh][m][0] = a[m][0]; acc_mem[nh][m][1] = a[m][1]; acc_mem[nh][m][2] = a[m][2]; acc_mem[nh][m][3] = a[m][3]; } \
      } \
    } \
    const __m512i veven = _mm512_load_si512((const void*)INK_EVEN16); \
    const __m512i vodd  = _mm512_load_si512((const void*)INK_ODD16); \
    for (int nh = 0; nh < 2; ++nh) { \
      int noff = dc * 64 + nh * 32; \
      __m512i ws0 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum + n_base + noff)), 7); \
      __m512i ws1 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum + n_base + noff + 16)), 7); \
      for (int m = 0; m < MM; ++m) { \
        __m512i s0 = _mm512_add_epi32(_mm512_permutex2var_epi32(acc_mem[nh][m][0], veven, acc_mem[nh][m][1]), \
                                      _mm512_permutex2var_epi32(acc_mem[nh][m][0], vodd,  acc_mem[nh][m][1])); \
        __m512i s1 = _mm512_add_epi32(_mm512_permutex2var_epi32(acc_mem[nh][m][2], veven, acc_mem[nh][m][3]), \
                                      _mm512_permutex2var_epi32(acc_mem[nh][m][2], vodd,  acc_mem[nh][m][3])); \
        _mm512_store_si512((void*)(dots[m] + noff),      _mm512_sub_epi32(s0, ws0)); \
        _mm512_store_si512((void*)(dots[m] + noff + 16), _mm512_sub_epi32(s1, ws1)); \
      } \
    } \
  } \
  const float* rs_p = rs + n_base; \
  const float* sv_p = sv + n_base; \
  for (int m = 0; m < MM; ++m) { \
    __m512 vscm = _mm512_set1_ps(sx[m] * inv32); \
    __m512 v[8]; \
    for (int i = 0; i < 8; ++i) { \
      __m512i ai = _mm512_load_si512((const void*)(dots[m] + i * 16)); \
      __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + i * 16), vscm); \
      v[i] = _mm512_mul_ps(_mm512_cvtepi32_ps(ai), vrs); \
    } \
    ink_fwht128_regs(v); \
    float* dst = y_out + (size_t)m * out_stride + n_base; \
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16))); \
  } \
}

DEFINE_UNIFIED_B128_MM(2)
DEFINE_UNIFIED_B128_MM(3)
DEFINE_UNIFIED_B128_MM(4)

static inline void ink_vnni_unified_b128_dispatch(
    const uint32_t* cb, const uint8_t* slab, const int32_t* wsum,
    const float* rs, const float* sv, int N, int K, int b128,
    const uint8_t* x_base, int x_stride, const float* sx, int M,
    int out_stride, float* y_out
) {
  int m0 = 0;
  while (m0 < M) {
    int rem = M - m0;
    const uint8_t* xb = x_base + (size_t)m0 * x_stride;
    const float* sxb = sx + m0;
    float* yb = y_out + (size_t)m0 * out_stride;
    if (rem >= 4) { ink_vnni_unified_b128_m4(cb, slab, wsum, rs, sv, N, K, b128, xb, x_stride, sxb, out_stride, yb); m0 += 4; }
    else if (rem == 3) { ink_vnni_unified_b128_m3(cb, slab, wsum, rs, sv, N, K, b128, xb, x_stride, sxb, out_stride, yb); m0 += 3; }
    else if (rem == 2) { ink_vnni_unified_b128_m2(cb, slab, wsum, rs, sv, N, K, b128, xb, x_stride, sxb, out_stride, yb); m0 += 2; }
    else { ink_vnni_unified_b128_m1(cb, slab, wsum, rs, sv, N, K, b128, xb, sxb[0], yb, 0, 0, NULL, NULL); m0 += 1; }
  }
}

static inline void ink_vnni_tail_tr_b128_m1(
    const uint32_t* cb, const uint8_t* tail_tr, const int32_t* wsum_tail,
    const float* rs_tail, const float* sv_tail, int K, int tb,
    const uint8_t* x0_lin, float sx0, float* y_out_tail
) {
  int nb8 = K / 8, n_base = tb * 128;
  const __m512i tr8x8 = _mm512_load_si512((const void*)INK_TR8X8);
  const __m512i rot1  = _mm512_load_si512((const void*)INK_ROT1_EARLY);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i v7_64 = _mm512_set1_epi8(7);
  const float inv32 = 1.0f / 32.0f;
  const uint8_t* p_cur = tail_tr + (size_t)tb * (size_t)nb8 * 384;

  __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
  __m512i a4=_mm512_setzero_si512(), a5=_mm512_setzero_si512(), a6=_mm512_setzero_si512(), a7=_mm512_setzero_si512();
  __m512i a8=_mm512_setzero_si512(), a9=_mm512_setzero_si512(), a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
  __m512i a12=_mm512_setzero_si512(), a13=_mm512_setzero_si512(), a14=_mm512_setzero_si512(), a15=_mm512_setzero_si512();

  for (int kb = 0; kb < nb8; ++kb) {
    _mm_prefetch((const char*)(p_cur + 768), _MM_HINT_T0);
    _mm_prefetch((const char*)(p_cur + 1536), _MM_HINT_T0);
    uint64_t x8; memcpy(&x8, x0_lin + kb * 8, 8);
    __m512i xv = _mm512_set1_epi64((long long)x8);
    __m512i w0, w1, w2, w3;
    INK_DEQ_B64_REG(p_cur +   0, p_cur +  64, cb, rot1, v7_64, vzero, w0, w1, w2, w3);
    a0=_mm512_dpbusd_epi32(a0,xv,_mm512_permutexvar_epi8(tr8x8,w0)); a1=_mm512_dpbusd_epi32(a1,xv,_mm512_permutexvar_epi8(tr8x8,w1));
    a2=_mm512_dpbusd_epi32(a2,xv,_mm512_permutexvar_epi8(tr8x8,w2)); a3=_mm512_dpbusd_epi32(a3,xv,_mm512_permutexvar_epi8(tr8x8,w3));
    INK_DEQ_B64_REG(p_cur +  96, p_cur + 160, cb, rot1, v7_64, vzero, w0, w1, w2, w3);
    a4=_mm512_dpbusd_epi32(a4,xv,_mm512_permutexvar_epi8(tr8x8,w0)); a5=_mm512_dpbusd_epi32(a5,xv,_mm512_permutexvar_epi8(tr8x8,w1));
    a6=_mm512_dpbusd_epi32(a6,xv,_mm512_permutexvar_epi8(tr8x8,w2)); a7=_mm512_dpbusd_epi32(a7,xv,_mm512_permutexvar_epi8(tr8x8,w3));
    INK_DEQ_B64_REG(p_cur + 192, p_cur + 256, cb, rot1, v7_64, vzero, w0, w1, w2, w3);
    a8=_mm512_dpbusd_epi32(a8,xv,_mm512_permutexvar_epi8(tr8x8,w0)); a9=_mm512_dpbusd_epi32(a9,xv,_mm512_permutexvar_epi8(tr8x8,w1));
    a10=_mm512_dpbusd_epi32(a10,xv,_mm512_permutexvar_epi8(tr8x8,w2)); a11=_mm512_dpbusd_epi32(a11,xv,_mm512_permutexvar_epi8(tr8x8,w3));
    INK_DEQ_B64_REG(p_cur + 288, p_cur + 352, cb, rot1, v7_64, vzero, w0, w1, w2, w3);
    a12=_mm512_dpbusd_epi32(a12,xv,_mm512_permutexvar_epi8(tr8x8,w0)); a13=_mm512_dpbusd_epi32(a13,xv,_mm512_permutexvar_epi8(tr8x8,w1));
    a14=_mm512_dpbusd_epi32(a14,xv,_mm512_permutexvar_epi8(tr8x8,w2)); a15=_mm512_dpbusd_epi32(a15,xv,_mm512_permutexvar_epi8(tr8x8,w3));
    p_cur += 384;
  }

  __m512i acc_arr[16] = {a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15};
  const __m512i veven = _mm512_load_si512((const void*)INK_EVEN16);
  const __m512i vodd  = _mm512_load_si512((const void*)INK_ODD16);
  const __m512 vscm = _mm512_set1_ps(sx0 * inv32);
  __m512 v[8];
  const float* rs_p = rs_tail + n_base;
  const float* sv_p = sv_tail + n_base;
  for (int i = 0; i < 8; ++i) {
    int noff = i * 16;
    __m512i s = _mm512_add_epi32(_mm512_permutex2var_epi32(acc_arr[2 * i], veven, acc_arr[2 * i + 1]),
                                 _mm512_permutex2var_epi32(acc_arr[2 * i], vodd,  acc_arr[2 * i + 1]));
    __m512i ai = _mm512_sub_epi32(s, _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_tail + n_base + noff)), 7));
    __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + noff), vscm);
    v[i] = _mm512_mul_ps(_mm512_cvtepi32_ps(ai), vrs);
  }
  ink_fwht128_regs(v);
  float* dst = y_out_tail + n_base;
  for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
}

// Wave 5A2: 100% Sequential 1.0x DRAM Stream (kb outer!) + L1D dd-chunk accumulators!
#define DEFINE_TAIL_TR_B128_MM(MM) \
static __attribute__((noinline)) void ink_vnni_tail_tr_b128_m##MM( \
    const uint32_t* cb, const uint8_t* tail_tr, const int32_t* wsum_tail, \
    const float* rs_tail, const float* sv_tail, int K, int tb, \
    const uint8_t* x_base, int x_stride, const float* sx, int out_stride, float* y_out_tail \
) { \
  int nb8 = K / 8, n_base = tb * 128; \
  const __m512i tr8x8 = _mm512_load_si512((const void*)INK_TR8X8); \
  const __m512i rot1  = _mm512_load_si512((const void*)INK_ROT1_EARLY); \
  const __m512i vzero = _mm512_setzero_si512(); \
  const __m512i v7_64 = _mm512_set1_epi8(7); \
  const float inv32 = 1.0f / 32.0f; \
  const uint8_t* p_cur = tail_tr + (size_t)tb * (size_t)nb8 * 384; \
  __m512i acc_mem[4][MM][4] __attribute__((aligned(64))); \
  memset(acc_mem, 0, sizeof(acc_mem)); \
  for (int kb = 0; kb < nb8; ++kb, p_cur += 384) { \
    _mm_prefetch((const char*)(p_cur + 768), _MM_HINT_T0); \
    _mm_prefetch((const char*)(p_cur + 1536), _MM_HINT_T0); \
    __m512i xvs[MM]; \
    for (int m = 0; m < MM; ++m) { uint64_t x8; memcpy(&x8, x_base + (size_t)m * x_stride + kb * 8, 8); xvs[m] = _mm512_set1_epi64((long long)x8); } \
    for (int dd = 0; dd < 4; ++dd) { \
      const uint8_t* blk = p_cur + dd * 96; \
      __m512i w0, w1, w2, w3; \
      INK_DEQ_B64_REG(blk, blk + 64, cb, rot1, v7_64, vzero, w0, w1, w2, w3); \
      __m512i wt0 = _mm512_permutexvar_epi8(tr8x8, w0); \
      __m512i wt1 = _mm512_permutexvar_epi8(tr8x8, w1); \
      __m512i wt2 = _mm512_permutexvar_epi8(tr8x8, w2); \
      __m512i wt3 = _mm512_permutexvar_epi8(tr8x8, w3); \
      for (int m = 0; m < MM; ++m) { \
        acc_mem[dd][m][0] = _mm512_dpbusd_epi32(acc_mem[dd][m][0], xvs[m], wt0); \
        acc_mem[dd][m][1] = _mm512_dpbusd_epi32(acc_mem[dd][m][1], xvs[m], wt1); \
        acc_mem[dd][m][2] = _mm512_dpbusd_epi32(acc_mem[dd][m][2], xvs[m], wt2); \
        acc_mem[dd][m][3] = _mm512_dpbusd_epi32(acc_mem[dd][m][3], xvs[m], wt3); \
      } \
    } \
  } \
  const __m512i veven = _mm512_load_si512((const void*)INK_EVEN16); \
  const __m512i vodd  = _mm512_load_si512((const void*)INK_ODD16); \
  const float* rs_p = rs_tail + n_base; \
  const float* sv_p = sv_tail + n_base; \
  for (int m = 0; m < MM; ++m) { \
    __m512 vscm = _mm512_set1_ps(sx[m] * inv32); \
    __m512 v[8]; \
    for (int dd = 0; dd < 4; ++dd) { \
      int noff = dd * 32; \
      __m512i ws0 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_tail + n_base + noff)), 7); \
      __m512i ws1 = _mm512_slli_epi32(_mm512_loadu_si512((const void*)(wsum_tail + n_base + noff + 16)), 7); \
      __m512i s0 = _mm512_add_epi32(_mm512_permutex2var_epi32(acc_mem[dd][m][0], veven, acc_mem[dd][m][1]), \
                                    _mm512_permutex2var_epi32(acc_mem[dd][m][0], vodd,  acc_mem[dd][m][1])); \
      __m512i s1 = _mm512_add_epi32(_mm512_permutex2var_epi32(acc_mem[dd][m][2], veven, acc_mem[dd][m][3]), \
                                    _mm512_permutex2var_epi32(acc_mem[dd][m][2], vodd,  acc_mem[dd][m][3])); \
      v[dd * 2 + 0] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s0, ws0)), _mm512_mul_ps(_mm512_loadu_ps(rs_p + noff),      vscm)); \
      v[dd * 2 + 1] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s1, ws1)), _mm512_mul_ps(_mm512_loadu_ps(rs_p + noff + 16), vscm)); \
    } \
    ink_fwht128_regs(v); \
    float* dst = y_out_tail + (size_t)m * out_stride + n_base; \
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16))); \
  } \
}

DEFINE_TAIL_TR_B128_MM(2)
DEFINE_TAIL_TR_B128_MM(3)
DEFINE_TAIL_TR_B128_MM(4)

static inline void ink_vnni_tail_tr_b128_dispatch(
    const uint32_t* cb, const uint8_t* tail_tr, const int32_t* wsum_tail,
    const float* rs_tail, const float* sv_tail, int K, int tb,
    const uint8_t* x_base, int x_stride, const float* sx, int M,
    int out_stride, float* y_out_tail
) {
  int m0 = 0;
  while (m0 < M) {
    int rem = M - m0;
    const uint8_t* xb = x_base + (size_t)m0 * x_stride;
    const float* sxb = sx + m0;
    float* yb = y_out_tail + (size_t)m0 * out_stride;
    if (rem >= 4)      { ink_vnni_tail_tr_b128_m4(cb, tail_tr, wsum_tail, rs_tail, sv_tail, K, tb, xb, x_stride, sxb, out_stride, yb); m0 += 4; }
    else if (rem == 3) { ink_vnni_tail_tr_b128_m3(cb, tail_tr, wsum_tail, rs_tail, sv_tail, K, tb, xb, x_stride, sxb, out_stride, yb); m0 += 3; }
    else if (rem == 2) { ink_vnni_tail_tr_b128_m2(cb, tail_tr, wsum_tail, rs_tail, sv_tail, K, tb, xb, x_stride, sxb, out_stride, yb); m0 += 2; }
    else               { ink_vnni_tail_tr_b128_m1(cb, tail_tr, wsum_tail, rs_tail, sv_tail, K, tb, xb, sxb[0], yb); m0 += 1; }
  }
}

// =========================================================================
// Dense Projection Dispatchers
// =========================================================================
static void ink_dense_z5_6x4(
    ink_engine_t* e, const ink_lin_t* lin, const float* x_in, int M, int out_stride, float* y_out
) {
  const uint8_t* base = e->dense_ram ? e->dense_ram : (const uint8_t*)xdna_buf_ptr(e->bo_dense);
  float sx[INK_MAX_CHUNK];
  int nb128 = lin->N / 128;
  #pragma omp parallel
  {
    int tid = omp_get_thread_num();
    int8_t* w_loc = e->w_vnni_buf + (size_t)tid * 196608;
    int32_t* y_loc = e->y_i32_pf + (size_t)tid * (INK_MAX_CHUNK * 128);
    #pragma omp for schedule(static)
    for (int m = 0; m < M; ++m)
      ink_quant_x_vnni_1(e, x_in + (size_t)m * lin->K, lin->su, lin->K, &sx[m], e->x_u8_pf + (size_t)m * lin->K, NULL);
    #pragma omp for schedule(dynamic, 1)
    for (int b128 = 0; b128 < nb128; ++b128)
      ink_l2_fused_b128(e, base + lin->w_off, NULL, lin->N, lin->K, lin->w_sum, lin->rs, lin->sv,
                        b128, e->x_u8_pf, sx, M, out_stride, y_out, w_loc, y_loc);
  }
}

static void ink_dense_kv_compute_z5(
    ink_engine_t* e, const ink_layer_t* L,
    const uint8_t* xk_u8, const float* sx_k,
    const uint8_t* xv_u8, const float* sx_v,
    int m_off, int mc, float* K_out, float* V_out
) {
  const uint8_t* base = e->dense_ram ? e->dense_ram : (const uint8_t*)xdna_buf_ptr(e->bo_dense);
  const uint8_t* k_slab = base + L->wk_dv.w_off;
  const uint8_t* v_slab = base + L->wv_dv.w_off;
  const uint8_t* xk_p = xk_u8 + (size_t)m_off * INK_H;
  const uint8_t* xv_p = xv_u8 + (size_t)m_off * INK_H;
  float* K_dst = K_out + (size_t)m_off * INK_KV_DIM;
  float* V_dst = V_out + (size_t)m_off * INK_KV_DIM;
  #pragma omp parallel
  {
    int tid = omp_get_thread_num();
    int8_t* w_loc = e->w_vnni_buf + (size_t)tid * 196608;
    int32_t* y_loc = e->y_i32_pf + (size_t)tid * ((size_t)INK_MAX_CHUNK * 128);
    // 8 blocks of K + 8 blocks of V = 16 tasks -> saturates ALL 16 Zen 5 cores simultaneously!
    #pragma omp for schedule(static)
    for (int t = 0; t < 16; ++t) {
      if (t < 8)
        ink_l2_fused_b128(e, k_slab, NULL, INK_KV_DIM, INK_H, L->wk_dv.w_sum, L->wk_dv.rs, L->wk_dv.sv,
                          t, xk_p, sx_k + m_off, mc, INK_KV_DIM, K_dst, w_loc, y_loc);
      else
        ink_l2_fused_b128(e, v_slab, NULL, INK_KV_DIM, INK_H, L->wv_dv.w_sum, L->wv_dv.rs, L->wv_dv.sv,
                          t - 8, xv_p, sx_v + m_off, mc, INK_KV_DIM, V_dst, w_loc, y_loc);
    }
  }
}

static void ink_dense_qkvg_fused(
    ink_engine_t* e, const ink_layer_t* L,
    const float* q_in, const float* k_in, const float* v_in, int M,
    float* Q_out, float* G_out, float* K_out, float* V_out
) {
  const uint8_t* base = e->dense_ram ? e->dense_ram : (const uint8_t*)xdna_buf_ptr(e->bo_dense);

  if (M <= e->dense_vnni_max_m && L->wq_du.w_sum) {
    float sx_q[8], sx_g[8], sx_k[8], sx_v[8];
    uint8_t xq[8 * INK_H] __attribute__((aligned(64)));
    uint8_t xg[8 * INK_H] __attribute__((aligned(64)));
    uint8_t xk[8 * INK_H] __attribute__((aligned(64)));
    uint8_t xv[8 * INK_H] __attribute__((aligned(64)));
    #pragma omp parallel
    {
      #pragma omp for schedule(static)
      for (int qm = 0; qm < 4 * M; ++qm) {
        int which = qm / M, m = qm % M;
        if (which == 0)      ink_quant_x_vnni_1(e, q_in + (size_t)m * INK_H, L->wq_du.su,     INK_H, &sx_q[m], xq + (size_t)m * INK_H, NULL);
        else if (which == 1) ink_quant_x_vnni_1(e, q_in + (size_t)m * INK_H, L->gate_attn.su, INK_H, &sx_g[m], xg + (size_t)m * INK_H, NULL);
        else if (which == 2) ink_quant_x_vnni_1(e, k_in + (size_t)m * INK_H, L->wk_dv.su,     INK_H, &sx_k[m], xk + (size_t)m * INK_H, NULL);
        else                 ink_quant_x_vnni_1(e, v_in + (size_t)m * INK_H, L->wv_dv.su,     INK_H, &sx_v[m], xv + (size_t)m * INK_H, NULL);
      }
      #pragma omp for schedule(static)
      for (int t = 0; t < 64; ++t) {
        if (t < 24)      ink_vnni_unified_b128_dispatch(e->cb_u32, base + L->wq_du.w_off, L->wq_du.w_sum, L->wq_du.rs, L->wq_du.sv, INK_Q_DIM, INK_H, t, xq, INK_H, sx_q, M, INK_Q_DIM, Q_out);
        else if (t < 48) ink_vnni_unified_b128_dispatch(e->cb_u32, base + L->gate_attn.w_off, L->gate_attn.w_sum, L->gate_attn.rs, L->gate_attn.sv, INK_Q_DIM, INK_H, t - 24, xg, INK_H, sx_g, M, INK_Q_DIM, G_out);
        else if (t < 56) ink_vnni_unified_b128_dispatch(e->cb_u32, base + L->wk_dv.w_off, L->wk_dv.w_sum, L->wk_dv.rs, L->wk_dv.sv, INK_KV_DIM, INK_H, t - 48, xk, INK_H, sx_k, M, INK_KV_DIM, K_out);
        else             ink_vnni_unified_b128_dispatch(e->cb_u32, base + L->wv_dv.w_off, L->wv_dv.w_sum, L->wv_dv.rs, L->wv_dv.sv, INK_KV_DIM, INK_H, t - 56, xv, INK_H, sx_v, M, INK_KV_DIM, V_out);
      }
    }
    return;
  }

  // Wave 4B: Pipelined Multi-Subchunk (1..4 x 512) Heterogeneous NPU(Q+G) || Zen5(K+V)!
  // Dequantizes Q and G ONCE per layer via 16-core OMP, reuses w_i8_buf across all 512-tok subchunks,
  // ping-pongs x_i8_2304[0..1] & y_pf_buf[0..1], and overlaps 16-task fused K+V with NPU flight!
  if (e->has_i8_pf && e->pf_npu_min_m > 0 && M >= e->pf_npu_min_m) {
    float sx_q[INK_MAX_CHUNK], sx_g[INK_MAX_CHUNK], sx_k[INK_MAX_CHUNK], sx_v[INK_MAX_CHUNK];
    uint8_t* xk_u8 = e->x_u8_pf_qkv + (size_t)0 * INK_MAX_CHUNK * INK_H;
    uint8_t* xv_u8 = e->x_u8_pf_qkv + (size_t)1 * INK_MAX_CHUNK * INK_H;
    int n_sc = (M + 511) / 512;
    int total_jobs = 2 * n_sc; // jobs 0..n_sc-1 = Q subchunks, jobs n_sc..2*n_sc-1 = G subchunks
    const size_t x_len = (size_t)4 * 3 * (INK_H / 64) * 8192;
    const size_t w_len = (size_t)INK_Q_DIM * INK_H;
    const size_t y_len = (size_t)512 * INK_Q_DIM * 2;
    const size_t o3[3] = {0, 0, 0};
    const size_t l3[3] = {x_len, w_len, y_len};

    // Prepare job 0 (Q subchunk 0)
    int mc0 = (M > 512) ? 512 : M;
    ink_dequant_slab_k128_omp(e, base + L->wq_du.w_off, INK_Q_DIM, INK_H, 0);
    ink_pf_pack_x_i8(e, q_in, L->wq_du.su, mc0, INK_Q_DIM, INK_H, e->x_i8_2304[0], sx_q);
    void* b0[3] = {e->x_i8_2304[0], e->w_i8_buf[0], e->y_pf_buf[0]};
    uint64_t sig = xdna_dispatch_async(e->ctx, e->pf_3072x2304, b0, o3, l3, 3, 0);
    e->npu_dispatches++;

    int kv_quant_done = 0;
    int kv_split_done = 0;
    int m_half = M / 2;

    for (int j = 1; j < total_jobs; ++j) {
      // Unpack job j-2 (already completed before job j-1 started; uses same slot j&1!)
      if (j >= 2) {
        int pj = j - 2;
        int p_is_g = (pj >= n_sc);
        int p_sc = p_is_g ? (pj - n_sc) : pj;
        int p_off = p_sc * 512;
        int p_mc = M - p_off; if (p_mc > 512) p_mc = 512;
        const ink_lin_t* plin = p_is_g ? &L->gate_attn : &L->wq_du;
        ink_pf_unpack_i8_y(e->y_pf_buf[pj & 1], plin->rs, plin->sv,
                           (p_is_g ? sx_g : sx_q) + p_off, p_mc, INK_Q_DIM, INK_Q_DIM,
                           (p_is_g ? G_out : Q_out) + (size_t)p_off * INK_Q_DIM);
      }

      // Dequantize G ONCE into w_i8_buf[1] during job 0 flight (w[1] is completely free!)
      if (j == 1) {
        ink_dequant_slab_k128_omp(e, base + L->gate_attn.w_off, INK_Q_DIM, INK_H, 1);
      }

      // Pack X for job j into opposite buffer x_i8_2304[j & 1]
      int is_g = (j >= n_sc);
      int sc = is_g ? (j - n_sc) : j;
      int m_off = sc * 512;
      int mc = M - m_off; if (mc > 512) mc = 512;
      const ink_lin_t* lin = is_g ? &L->gate_attn : &L->wq_du;
      ink_pf_pack_x_i8(e, q_in + (size_t)m_off * INK_H, lin->su, mc, INK_Q_DIM, INK_H,
                       e->x_i8_2304[j & 1], (is_g ? sx_g : sx_q) + m_off);

      // Overlap K+V input quantization inside spare NPU flight windows!
      if (!kv_quant_done && (j == 1 && n_sc == 1)) {
        #pragma omp parallel for schedule(static)
        for (int tm = 0; tm < 2 * M; ++tm) {
          int which = tm / M, m = tm % M;
          if (which == 0) ink_quant_x_vnni_1(e, k_in + (size_t)m * INK_H, L->wk_dv.su, INK_H, &sx_k[m], xk_u8 + (size_t)m * INK_H, NULL);
          else            ink_quant_x_vnni_1(e, v_in + (size_t)m * INK_H, L->wv_dv.su, INK_H, &sx_v[m], xv_u8 + (size_t)m * INK_H, NULL);
        }
        kv_quant_done = 2;
      } else if (n_sc >= 2) {
        if (kv_quant_done == 0 && j == 2) {
          #pragma omp parallel for schedule(static)
          for (int m = 0; m < M; ++m)
            ink_quant_x_vnni_1(e, k_in + (size_t)m * INK_H, L->wk_dv.su, INK_H, &sx_k[m], xk_u8 + (size_t)m * INK_H, NULL);
          kv_quant_done = 1;
        } else if (kv_quant_done == 1 && j == 3) {
          #pragma omp parallel for schedule(static)
          for (int m = 0; m < M; ++m)
            ink_quant_x_vnni_1(e, v_in + (size_t)m * INK_H, L->wv_dv.su, INK_H, &sx_v[m], xv_u8 + (size_t)m * INK_H, NULL);
          kv_quant_done = 2;
        } else if (n_sc >= 3 && kv_quant_done == 2 && !kv_split_done && j == total_jobs - 1) {
          ink_dense_kv_compute_z5(e, L, xk_u8, sx_k, xv_u8, sx_v, 0, m_half, K_out, V_out);
          kv_split_done = 1;
        }
      }

      // Wait for job j-1 to complete and IMMEDIATELY dispatch job j!
      xdna_wait(e->ctx, sig);
      void* bj[3] = {e->x_i8_2304[j & 1], e->w_i8_buf[is_g ? 1 : 0], e->y_pf_buf[j & 1]};
      sig = xdna_dispatch_async(e->ctx, e->pf_3072x2304, bj, o3, l3, 3, 0);
      e->npu_dispatches++;
    }

    // While final NPU job (total_jobs - 1) is in flight: unpack job (total_jobs - 2) + run fused 16-task K+V!
    {
      int pj = total_jobs - 2;
      int p_is_g = (pj >= n_sc);
      int p_sc = p_is_g ? (pj - n_sc) : pj;
      int p_off = p_sc * 512;
      int p_mc = M - p_off; if (p_mc > 512) p_mc = 512;
      const ink_lin_t* plin = p_is_g ? &L->gate_attn : &L->wq_du;
      ink_pf_unpack_i8_y(e->y_pf_buf[pj & 1], plin->rs, plin->sv,
                         (p_is_g ? sx_g : sx_q) + p_off, p_mc, INK_Q_DIM, INK_Q_DIM,
                         (p_is_g ? G_out : Q_out) + (size_t)p_off * INK_Q_DIM);
    }
    if (kv_quant_done < 2) {
      #pragma omp parallel for schedule(static)
      for (int m = 0; m < M; ++m) {
        if (kv_quant_done == 0) ink_quant_x_vnni_1(e, k_in + (size_t)m * INK_H, L->wk_dv.su, INK_H, &sx_k[m], xk_u8 + (size_t)m * INK_H, NULL);
        ink_quant_x_vnni_1(e, v_in + (size_t)m * INK_H, L->wv_dv.su, INK_H, &sx_v[m], xv_u8 + (size_t)m * INK_H, NULL);
      }
    }
    if (kv_split_done) {
      ink_dense_kv_compute_z5(e, L, xk_u8, sx_k, xv_u8, sx_v, m_half, M - m_half, K_out, V_out);
    } else {
      ink_dense_kv_compute_z5(e, L, xk_u8, sx_k, xv_u8, sx_v, 0, M, K_out, V_out);
    }

    // Wait for final job and unpack!
    xdna_wait(e->ctx, sig);
    {
      int lj = total_jobs - 1;
      int l_sc = lj - n_sc;
      int l_off = l_sc * 512;
      int l_mc = M - l_off; if (l_mc > 512) l_mc = 512;
      ink_pf_unpack_i8_y(e->y_pf_buf[lj & 1], L->gate_attn.rs, L->gate_attn.sv,
                         sx_g + l_off, l_mc, INK_Q_DIM, INK_Q_DIM,
                         G_out + (size_t)l_off * INK_Q_DIM);
    }
    return;
  }

  // Pure Zen 5 Fallback: Single-region 64-task fused Q+G+K+V (4 tasks/core on 16 cores, ZERO 8-core idle tail!)
  float sx_q[INK_MAX_CHUNK], sx_g[INK_MAX_CHUNK], sx_k[INK_MAX_CHUNK], sx_v[INK_MAX_CHUNK];
  uint8_t* xq = e->x_u8_pf_qkv + (size_t)0 * INK_MAX_CHUNK * INK_H;
  uint8_t* xg = e->x_u8_pf_qkv + (size_t)1 * INK_MAX_CHUNK * INK_H;
  uint8_t* xk = e->x_u8_pf_qkv + (size_t)2 * INK_MAX_CHUNK * INK_H;
  uint8_t* xv = e->x_u8_pf_qkv + (size_t)3 * INK_MAX_CHUNK * INK_H;
  #pragma omp parallel
  {
    int tid = omp_get_thread_num();
    int8_t* w_loc = e->w_vnni_buf + (size_t)tid * 196608;
    int32_t* y_loc = e->y_i32_pf + (size_t)tid * ((size_t)INK_MAX_CHUNK * 128);
    #pragma omp for schedule(static)
    for (int tm = 0; tm < 4 * M; ++tm) {
      int which = tm / M, m = tm % M;
      if (which == 0)      ink_quant_x_vnni_1(e, q_in + (size_t)m * INK_H, L->wq_du.su,     INK_H, &sx_q[m], xq + (size_t)m * INK_H, NULL);
      else if (which == 1) ink_quant_x_vnni_1(e, q_in + (size_t)m * INK_H, L->gate_attn.su, INK_H, &sx_g[m], xg + (size_t)m * INK_H, NULL);
      else if (which == 2) ink_quant_x_vnni_1(e, k_in + (size_t)m * INK_H, L->wk_dv.su,     INK_H, &sx_k[m], xk + (size_t)m * INK_H, NULL);
      else                 ink_quant_x_vnni_1(e, v_in + (size_t)m * INK_H, L->wv_dv.su,     INK_H, &sx_v[m], xv + (size_t)m * INK_H, NULL);
    }
    #pragma omp for schedule(dynamic, 1)
    for (int t = 0; t < 64; ++t) {
      if (t < 24)
        ink_l2_fused_b128(e, base + L->wq_du.w_off, NULL, INK_Q_DIM, INK_H, L->wq_du.w_sum, L->wq_du.rs, L->wq_du.sv,
                          t, xq, sx_q, M, INK_Q_DIM, Q_out, w_loc, y_loc);
      else if (t < 48)
        ink_l2_fused_b128(e, base + L->gate_attn.w_off, NULL, INK_Q_DIM, INK_H, L->gate_attn.w_sum, L->gate_attn.rs, L->gate_attn.sv,
                          t - 24, xg, sx_g, M, INK_Q_DIM, G_out, w_loc, y_loc);
      else if (t < 56)
        ink_l2_fused_b128(e, base + L->wk_dv.w_off, NULL, INK_KV_DIM, INK_H, L->wk_dv.w_sum, L->wk_dv.rs, L->wk_dv.sv,
                          t - 48, xk, sx_k, M, INK_KV_DIM, K_out, w_loc, y_loc);
      else
        ink_l2_fused_b128(e, base + L->wv_dv.w_off, NULL, INK_KV_DIM, INK_H, L->wv_dv.w_sum, L->wv_dv.rs, L->wv_dv.sv,
                          t - 56, xv, sx_v, M, INK_KV_DIM, V_out, w_loc, y_loc);
    }
  }
}

static void ink_so4_wo_ud(ink_engine_t* e, const ink_layer_t* L, const float* x_in, int M, float* y_out) {
  const uint8_t* base = e->dense_ram ? e->dense_ram : (const uint8_t*)xdna_buf_ptr(e->bo_dense);
  if (M <= e->dense_vnni_max_m && L->wo_ud_top.w_sum) {
    float sx[8];
    uint8_t x_u8_slab[8 * INK_Q_DIM] __attribute__((aligned(64)));
    uint16_t x_bf16[8 * INK_Q_DIM] __attribute__((aligned(64)));
    const uint8_t* slab = base + L->wo_ud_top.w_off;
    #pragma omp parallel
    {
      #pragma omp for schedule(static)
      for (int tm = 0; tm < 2 * M; ++tm) {
        int which = tm / M, m = tm % M;
        if (which == 0) ink_quant_x_vnni_1(e, x_in + (size_t)m * INK_Q_DIM, L->wo_ud_top.su, INK_Q_DIM, &sx[m], x_u8_slab + (size_t)m * INK_Q_DIM, NULL);
        else            f32_to_bf16_vec(x_in + (size_t)m * INK_Q_DIM, x_bf16 + (size_t)m * INK_Q_DIM, INK_Q_DIM);
      }
      #pragma omp for schedule(static) nowait
      for (int t = 0; t < 16; ++t)
        ink_vnni_unified_b128_dispatch(e->cb_u32, slab, L->wo_ud_top.w_sum, L->wo_ud_top.rs, L->wo_ud_top.sv,
                                       2048, INK_Q_DIM, t, x_u8_slab, INK_Q_DIM, sx, M, INK_H, y_out);
      #pragma omp for schedule(static)
      for (int t = 0; t < 16; ++t) {
        int n0 = t * 16;
        for (int m = 0; m < M; ++m)
          bf16_gemv_4row_range(x_bf16 + (size_t)m * INK_Q_DIM, L->wo_ud_tail_bf16, y_out + (size_t)m * INK_H + 2048, n0, n0 + 16, INK_Q_DIM);
      }
    }
    return;
  }

  // Pipelined Multi-Subchunk (1..4 x 512) Full-NPU wo_ud_top (2048x3072) || Zen5 BF16 tail (256x3072)!
  if (e->has_i8_pf && e->pf_npu_min_m > 0 && M >= e->pf_npu_min_m) {
    float sx[INK_MAX_CHUNK];
    int n_sc = (M + 511) / 512;
    const size_t x_len = (size_t)4 * 2 * (INK_Q_DIM / 64) * 8192;
    const size_t w_len = (size_t)2048 * INK_Q_DIM;
    const size_t y_len = (size_t)512 * 2048 * 2;
    const size_t o3[3] = {0, 0, 0};
    const size_t l3[3] = {x_len, w_len, y_len};
    uint16_t* xb_all = (uint16_t*)e->y_i32_pf;

    int mc0 = (M > 512) ? 512 : M;
    ink_dequant_slab_k128_omp(e, base + L->wo_ud_top.w_off, 2048, INK_Q_DIM, 0);
    ink_pf_pack_x_i8(e, x_in, L->wo_ud_top.su, mc0, 2048, INK_Q_DIM, e->x_i8_3072[0], sx);
    void* b0[3] = {e->x_i8_3072[0], e->w_i8_buf[0], e->y_pf_buf[0]};
    uint64_t sig = xdna_dispatch_async(e->ctx, e->pf_2048x3072, b0, o3, l3, 3, 0);
    e->npu_dispatches++;

    for (int sc = 1; sc < n_sc; ++sc) {
      if (sc >= 2) {
        int p_off = (sc - 2) * 512;
        int p_mc = M - p_off; if (p_mc > 512) p_mc = 512;
        ink_pf_unpack_i8_y(e->y_pf_buf[(sc - 2) & 1], L->wo_ud_top.rs, L->wo_ud_top.sv,
                           sx + p_off, p_mc, 2048, INK_H, y_out + (size_t)p_off * INK_H);
      }
      int m_off = sc * 512;
      int mc = M - m_off; if (mc > 512) mc = 512;
      ink_pf_pack_x_i8(e, x_in + (size_t)m_off * INK_Q_DIM, L->wo_ud_top.su, mc, 2048, INK_Q_DIM,
                       e->x_i8_3072[sc & 1], sx + m_off);

      // Compute BF16 tail for previous subchunk (sc - 1) while NPU runs (sc - 1)!
      int t_off = (sc - 1) * 512;
      int t_mc = M - t_off; if (t_mc > 512) t_mc = 512;
      #pragma omp parallel for schedule(static)
      for (int m = 0; m < t_mc; ++m)
        f32_to_bf16_vec(x_in + (size_t)(t_off + m) * INK_Q_DIM, xb_all + (size_t)m * INK_Q_DIM, INK_Q_DIM);
      bf16_gemm_4x4(xb_all, L->wo_ud_tail_bf16, y_out + (size_t)t_off * INK_H + 2048, t_mc, 256, INK_Q_DIM, INK_H);

      xdna_wait(e->ctx, sig);
      void* bs[3] = {e->x_i8_3072[sc & 1], e->w_i8_buf[0], e->y_pf_buf[sc & 1]};
      sig = xdna_dispatch_async(e->ctx, e->pf_2048x3072, bs, o3, l3, 3, 0);
      e->npu_dispatches++;
    }

    if (n_sc >= 2) {
      int p_off = (n_sc - 2) * 512;
      int p_mc = M - p_off; if (p_mc > 512) p_mc = 512;
      ink_pf_unpack_i8_y(e->y_pf_buf[(n_sc - 2) & 1], L->wo_ud_top.rs, L->wo_ud_top.sv,
                         sx + p_off, p_mc, 2048, INK_H, y_out + (size_t)p_off * INK_H);
    }
    int l_off = (n_sc - 1) * 512;
    int l_mc = M - l_off; if (l_mc > 512) l_mc = 512;
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < l_mc; ++m)
      f32_to_bf16_vec(x_in + (size_t)(l_off + m) * INK_Q_DIM, xb_all + (size_t)m * INK_Q_DIM, INK_Q_DIM);
    bf16_gemm_4x4(xb_all, L->wo_ud_tail_bf16, y_out + (size_t)l_off * INK_H + 2048, l_mc, 256, INK_Q_DIM, INK_H);

    xdna_wait(e->ctx, sig);
    ink_pf_unpack_i8_y(e->y_pf_buf[(n_sc - 1) & 1], L->wo_ud_top.rs, L->wo_ud_top.sv,
                       sx + l_off, l_mc, 2048, INK_H, y_out + (size_t)l_off * INK_H);
    return;
  }

  if (M <= 16) {
    // Fused 1-region M=5..16 wo_ud_top (16x L2-fused b128) + wo_ud_tail_bf16 (64x nt-outer weight-reuse)!
    float sx[16];
    uint16_t* xb_all = (uint16_t*)e->y_i32_pf;
    const uint8_t* slab = base + L->wo_ud_top.w_off;
    #pragma omp parallel
    {
      int tid = omp_get_thread_num();
      int8_t* w_loc = e->w_vnni_buf + (size_t)tid * 196608;
      int32_t* y_loc = e->y_i32_pf + (size_t)tid * ((size_t)INK_MAX_CHUNK * 128);
      #pragma omp for schedule(static)
      for (int tm = 0; tm < 2 * M; ++tm) {
        int which = tm / M, m = tm % M;
        if (which == 0) ink_quant_x_vnni_1(e, x_in + (size_t)m * INK_Q_DIM, L->wo_ud_top.su, INK_Q_DIM, &sx[m], e->x_u8_pf + (size_t)m * INK_Q_DIM, NULL);
        else            f32_to_bf16_vec(x_in + (size_t)m * INK_Q_DIM, e->q_in_bf16 + (size_t)m * INK_Q_DIM, INK_Q_DIM);
      }
      #pragma omp for schedule(dynamic, 1) nowait
      for (int b128 = 0; b128 < 16; ++b128)
        ink_l2_fused_b128(e, slab, NULL, 2048, INK_Q_DIM, L->wo_ud_top.w_sum, L->wo_ud_top.rs, L->wo_ud_top.sv,
                          b128, e->x_u8_pf, sx, M, INK_H, y_out, w_loc, y_loc);
      #pragma omp for schedule(static)
      for (int nt = 0; nt < 64; ++nt) {
        int n0 = nt * 4;
        const uint16_t* w0 = L->wo_ud_tail_bf16 + (size_t)(n0 + 0) * INK_Q_DIM;
        const uint16_t* w1 = L->wo_ud_tail_bf16 + (size_t)(n0 + 1) * INK_Q_DIM;
        const uint16_t* w2 = L->wo_ud_tail_bf16 + (size_t)(n0 + 2) * INK_Q_DIM;
        const uint16_t* w3 = L->wo_ud_tail_bf16 + (size_t)(n0 + 3) * INK_Q_DIM;
        int m0 = 0;
        for (; m0 + 4 <= M; m0 += 4) {
          const uint16_t* x0 = e->q_in_bf16 + (size_t)(m0 + 0) * INK_Q_DIM;
          const uint16_t* x1 = e->q_in_bf16 + (size_t)(m0 + 1) * INK_Q_DIM;
          const uint16_t* x2 = e->q_in_bf16 + (size_t)(m0 + 2) * INK_Q_DIM;
          const uint16_t* x3 = e->q_in_bf16 + (size_t)(m0 + 3) * INK_Q_DIM;
          __m512 c00=_mm512_setzero_ps(), c01=_mm512_setzero_ps(), c02=_mm512_setzero_ps(), c03=_mm512_setzero_ps();
          __m512 c10=_mm512_setzero_ps(), c11=_mm512_setzero_ps(), c12=_mm512_setzero_ps(), c13=_mm512_setzero_ps();
          __m512 c20=_mm512_setzero_ps(), c21=_mm512_setzero_ps(), c22=_mm512_setzero_ps(), c23=_mm512_setzero_ps();
          __m512 c30=_mm512_setzero_ps(), c31=_mm512_setzero_ps(), c32=_mm512_setzero_ps(), c33=_mm512_setzero_ps();
          for (int k = 0; k < INK_Q_DIM; k += 32) {
            __m512bh bw0 = (__m512bh)_mm512_loadu_si512((const void*)(w0 + k));
            __m512bh bw1 = (__m512bh)_mm512_loadu_si512((const void*)(w1 + k));
            __m512bh bw2 = (__m512bh)_mm512_loadu_si512((const void*)(w2 + k));
            __m512bh bw3 = (__m512bh)_mm512_loadu_si512((const void*)(w3 + k));
            __m512bh bx;
            bx = (__m512bh)_mm512_loadu_si512((const void*)(x0 + k));
            c00 = _mm512_dpbf16_ps(c00, bx, bw0); c01 = _mm512_dpbf16_ps(c01, bx, bw1);
            c02 = _mm512_dpbf16_ps(c02, bx, bw2); c03 = _mm512_dpbf16_ps(c03, bx, bw3);
            bx = (__m512bh)_mm512_loadu_si512((const void*)(x1 + k));
            c10 = _mm512_dpbf16_ps(c10, bx, bw0); c11 = _mm512_dpbf16_ps(c11, bx, bw1);
            c12 = _mm512_dpbf16_ps(c12, bx, bw2); c13 = _mm512_dpbf16_ps(c13, bx, bw3);
            bx = (__m512bh)_mm512_loadu_si512((const void*)(x2 + k));
            c20 = _mm512_dpbf16_ps(c20, bx, bw0); c21 = _mm512_dpbf16_ps(c21, bx, bw1);
            c22 = _mm512_dpbf16_ps(c22, bx, bw2); c23 = _mm512_dpbf16_ps(c23, bx, bw3);
            bx = (__m512bh)_mm512_loadu_si512((const void*)(x3 + k));
            c30 = _mm512_dpbf16_ps(c30, bx, bw0); c31 = _mm512_dpbf16_ps(c31, bx, bw1);
            c32 = _mm512_dpbf16_ps(c32, bx, bw2); c33 = _mm512_dpbf16_ps(c33, bx, bw3);
          }
          _mm_storeu_ps(y_out + (size_t)(m0 + 0) * INK_H + 2048 + n0, ink_hsum4_zmm(c00, c01, c02, c03));
          _mm_storeu_ps(y_out + (size_t)(m0 + 1) * INK_H + 2048 + n0, ink_hsum4_zmm(c10, c11, c12, c13));
          _mm_storeu_ps(y_out + (size_t)(m0 + 2) * INK_H + 2048 + n0, ink_hsum4_zmm(c20, c21, c22, c23));
          _mm_storeu_ps(y_out + (size_t)(m0 + 3) * INK_H + 2048 + n0, ink_hsum4_zmm(c30, c31, c32, c33));
        }
        for (; m0 < M; ++m0)
          bf16_gemv_4row_range(e->q_in_bf16 + (size_t)m0 * INK_Q_DIM, L->wo_ud_tail_bf16, y_out + (size_t)m0 * INK_H + 2048, n0, n0 + 4, INK_Q_DIM);
      }
    }
    (void)xb_all;
    return;
  }

  ink_dense_z5_6x4(e, &L->wo_ud_top, x_in, M, INK_H, y_out);
  uint16_t* xb_all = (uint16_t*)e->y_i32_pf;
  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m)
    f32_to_bf16_vec(x_in + (size_t)m * INK_Q_DIM, xb_all + (size_t)m * INK_Q_DIM, INK_Q_DIM);
  bf16_gemm_4x4(xb_all, L->wo_ud_tail_bf16, y_out + 2048, M, 256, INK_Q_DIM, INK_H);
}

// Ultra-fast SINGLE-REGION Fused Router + 8-Expert MoE + MLP-SConv + Resid Add for M == 1!
static void ink_moe_m1_all_fused(
    ink_engine_t* e, const ink_layer_t* L, float* conv_mlp,
    const float* x_in, float* h_out
) {
  uint16_t x_in_bf16[INK_H] __attribute__((aligned(64)));
  float logits_r[INK_N_EXPERTS] __attribute__((aligned(64)));
  int top_idx[INK_TOP_K];
  float top_w[INK_TOP_K];

  float gu_all[INK_TOP_K][INK_H] __attribute__((aligned(64)));
  float act_all[INK_TOP_K][INK_I_MOE_PAD] __attribute__((aligned(64)));
  float out_all[INK_TOP_K][INK_H] __attribute__((aligned(64)));
  float sx13[INK_TOP_K], sx2[INK_TOP_K];
  uint8_t x13_slab[INK_TOP_K][INK_H] __attribute__((aligned(64)));
  uint8_t x13_lin[INK_TOP_K][INK_H]  __attribute__((aligned(64)));
  uint8_t x2_slab[INK_TOP_K][INK_I_MOE_PAD] __attribute__((aligned(64)));
  uint8_t x2_lin[INK_TOP_K][INK_I_MOE_PAD]  __attribute__((aligned(64)));

  f32_to_bf16_vec(x_in, x_in_bf16, INK_H);

  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for (int t = 0; t < 16; ++t)
      bf16_gemv_4row_range(x_in_bf16, L->router_w_bf16, logits_r, t * 8, t * 8 + 8, INK_H);

    #pragma omp single
    {
      float scores[INK_N_EXPERTS], biased[INK_N_EXPERTS];
      for (int ex = 0; ex < INK_N_EXPERTS; ++ex) {
        float s = 1.0f / (1.0f + expf(-logits_r[ex]));
        scores[ex] = s; biased[ex] = s + L->router_b[ex];
      }
      int used[INK_N_EXPERTS]; memset(used, 0, sizeof(used));
      float wsum = 0.0f;
      for (int k = 0; k < INK_TOP_K; ++k) {
        int best = -1; float bv = -1e30f;
        for (int ex = 0; ex < INK_N_EXPERTS; ++ex)
          if (!used[ex] && biased[ex] > bv) { bv = biased[ex]; best = ex; }
        used[best] = 1; top_idx[k] = best; top_w[k] = scores[best]; wsum += scores[best];
      }
      float inv_ws = INK_ROUTE_SCALE / (wsum + 1e-20f);
      for (int k = 0; k < INK_TOP_K; ++k) top_w[k] *= inv_ws;
    }

    #pragma omp for schedule(static)
    for (int k = 0; k < INK_TOP_K; ++k) {
      int ex = top_idx[k];
      ink_quant_x_vnni_1(e, x_in, L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS, INK_H, &sx13[k], x13_slab[k], x13_lin[k]);
    }

    #pragma omp for schedule(static)
    for (int it = 0; it < 144; ++it) {
      int k = it / 18, blk = it % 18, ex = top_idx[k];
      const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
      const int32_t* ws = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS;
      if (blk < 16)
        ink_vnni_unified_b128_m1(e->cb_u32, L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE, ws,
                                 sc + 4608, sc + 2304, 2048, INK_H, blk, x13_slab[k], sx13[k], gu_all[k], 0, 0, NULL, NULL);
      else
        ink_vnni_tail_tr_b128_m1(e->cb_u32, L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE, ws + 2048,
                                 sc + 4608 + 2048, sc + 2304 + 2048, INK_H, blk - 16, x13_lin[k], sx13[k], gu_all[k] + 2048);
    }

    #pragma omp for schedule(static)
    for (int k = 0; k < INK_TOP_K; ++k) {
      ink_softcapped_swiglu_vec(gu_all[k], gu_all[k] + INK_I_MOE, act_all[k]);
      int ex = top_idx[k];
      ink_quant_x_vnni_1(e, act_all[k], L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS + 6912, INK_I_MOE_PAD, &sx2[k], x2_slab[k], x2_lin[k]);
    }

    #pragma omp for schedule(static)
    for (int it = 0; it < 144; ++it) {
      int k = it / 18, blk = it % 18, ex = top_idx[k];
      const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
      const int32_t* ws = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS + 2304;
      if (blk < 16)
        ink_vnni_unified_b128_m1(e->cb_u32, L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE + INK_MOE_W13_TOP_B, ws,
                                 sc + 10496, sc + 8192, 2048, INK_I_MOE_PAD, blk, x2_slab[k], sx2[k], out_all[k], 0, 0, NULL, NULL);
      else
        ink_vnni_tail_tr_b128_m1(e->cb_u32, L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE + INK_MOE_W13_TAIL_B, ws + 2048,
                                 sc + 10496 + 2048, sc + 8192 + 2048, INK_I_MOE_PAD, blk - 16, x2_lin[k], sx2[k], out_all[k] + 2048);
    }

    const __m512 vinv_s = _mm512_set1_ps(1.0f / sqrtf(5.0f));
    float* s0 = conv_mlp + 0 * INK_H;
    float* s1 = conv_mlp + 1 * INK_H;
    float* s2 = conv_mlp + 2 * INK_H;
    const float* sw0 = L->mlp_sconv_w_t + 0 * INK_H;
    const float* sw1 = L->mlp_sconv_w_t + 1 * INK_H;
    const float* sw2 = L->mlp_sconv_w_t + 2 * INK_H;
    const float* sw3 = L->mlp_sconv_w_t + 3 * INK_H;
    #pragma omp for schedule(static)
    for (int j = 0; j < INK_H; j += 16) {
      __m512 cur = _mm512_mul_ps(_mm512_set1_ps(top_w[0]), _mm512_load_ps(out_all[0] + j));
      for (int k = 1; k < INK_TOP_K; ++k)
        cur = _mm512_fmadd_ps(_mm512_set1_ps(top_w[k]), _mm512_load_ps(out_all[k] + j), cur);
      __m512 vs0 = _mm512_loadu_ps(s0 + j);
      __m512 vs1 = _mm512_loadu_ps(s1 + j);
      __m512 vs2 = _mm512_loadu_ps(s2 + j);
      __m512 y = _mm512_mul_ps(_mm512_load_ps(sw0 + j), vs0);
      y = _mm512_fmadd_ps(_mm512_load_ps(sw1 + j), vs1, y);
      y = _mm512_fmadd_ps(_mm512_load_ps(sw2 + j), vs2, y);
      y = _mm512_fmadd_ps(_mm512_load_ps(sw3 + j), cur, y);
      _mm512_storeu_ps(s0 + j, vs1);
      _mm512_storeu_ps(s1 + j, vs2);
      _mm512_storeu_ps(s2 + j, cur);
      __m512 sconv_out = _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s);
      __asm__("" : "+x"(sconv_out));
      _mm512_storeu_ps(h_out + j, _mm512_add_ps(_mm512_loadu_ps(h_out + j), sconv_out));
    }
  }
}

// Wave 6B-2: BF16 Pre-Normed BlockAttnRes (2x less DRAM traffic, 36.8 KiB L1D-resident blocks, vdpbf16ps dots!)
// Multi-query fused: loads each ptrs[s] ONCE across all num_q (1..4) queries and writes outputs[q] ONCE!
static void ink_block_attn_res_pn_bf16(
    const uint16_t* const* normed_blocks, int nb,
    const float* partial_f32, const uint16_t* partial_bf16,
    const uint16_t* queries_bf16, int num_q, int M, float** outputs
) {
  int ns = nb + 1;
  const float scale = 1.0f / sqrtf((float)INK_H);
  #pragma omp parallel for schedule(static) if(M >= 2)
  for (int m = 0; m < M; ++m) {
    const uint16_t* ptrs[16];
    uint16_t partial_tmp[INK_H] __attribute__((aligned(64)));
    for (int s = 0; s < nb; ++s) ptrs[s] = normed_blocks[s] + (size_t)m * INK_H;
    if (partial_bf16) {
      ptrs[nb] = partial_bf16 + (size_t)m * INK_H;
    } else {
      unweighted_rmsnorm_bf16(partial_f32 + (size_t)m * INK_H, partial_tmp, INK_H, INK_RMS_EPS);
      ptrs[nb] = partial_tmp;
    }
    if (num_q == 1) {
      const uint16_t* qv = queries_bf16;
      float sc[16], mx = -1e30f;
      for (int s = 0; s < ns; ++s) {
        const uint16_t* ps = ptrs[s];
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        for (int i = 0; i < INK_H; i += 64) {
          a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_loadu_si512((const void*)(qv + i)),
                                    (__m512bh)_mm512_loadu_si512((const void*)(ps + i)));
          a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_loadu_si512((const void*)(qv + i + 32)),
                                    (__m512bh)_mm512_loadu_si512((const void*)(ps + i + 32)));
        }
        sc[s] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * scale;
        if (sc[s] > mx) mx = sc[s];
      }
      float sum = 0.0f;
      for (int s = 0; s < ns; ++s) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
      float inv_s = 1.0f / sum;
      __m512 vw[16];
      for (int s = 0; s < ns; ++s) vw[s] = _mm512_set1_ps(sc[s] * inv_s);
      float* dst = outputs[0] + (size_t)m * INK_H;
      for (int i = 0; i < INK_H; i += 16) {
        __m512 vp0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(ptrs[0] + i))), 16));
        __m512 acc = _mm512_mul_ps(vw[0], vp0);
        for (int s = 1; s < ns; ++s) {
          __m512 vps = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(ptrs[s] + i))), 16));
          acc = _mm512_fmadd_ps(vw[s], vps, acc);
        }
        _mm512_storeu_ps(dst + i, acc);
      }
    } else {
      const uint16_t* qvs[4];
      float sc[4][16];
      for (int q = 0; q < num_q; ++q) qvs[q] = queries_bf16 + (size_t)q * INK_H;
      for (int s = 0; s < ns; ++s) {
        const uint16_t* ps = ptrs[s];
        __m512 a0[4], a1[4];
        for (int q = 0; q < num_q; ++q) { a0[q] = _mm512_setzero_ps(); a1[q] = _mm512_setzero_ps(); }
        for (int i = 0; i < INK_H; i += 64) {
          __m512bh b0 = (__m512bh)_mm512_loadu_si512((const void*)(ps + i));
          __m512bh b1 = (__m512bh)_mm512_loadu_si512((const void*)(ps + i + 32));
          for (int q = 0; q < num_q; ++q) {
            a0[q] = _mm512_dpbf16_ps(a0[q], (__m512bh)_mm512_loadu_si512((const void*)(qvs[q] + i)),      b0);
            a1[q] = _mm512_dpbf16_ps(a1[q], (__m512bh)_mm512_loadu_si512((const void*)(qvs[q] + i + 32)), b1);
          }
        }
        for (int q = 0; q < num_q; ++q)
          sc[q][s] = _mm512_reduce_add_ps(_mm512_add_ps(a0[q], a1[q])) * scale;
      }
      __m512 vw[4][16];
      float* dsts[4];
      for (int q = 0; q < num_q; ++q) {
        float mx = -1e30f;
        for (int s = 0; s < ns; ++s) if (sc[q][s] > mx) mx = sc[q][s];
        float sum = 0.0f;
        for (int s = 0; s < ns; ++s) { sc[q][s] = expf(sc[q][s] - mx); sum += sc[q][s]; }
        float inv_s = 1.0f / sum;
        for (int s = 0; s < ns; ++s) vw[q][s] = _mm512_set1_ps(sc[q][s] * inv_s);
        dsts[q] = outputs[q] + (size_t)m * INK_H;
      }
      for (int i = 0; i < INK_H; i += 16) {
        __m512 vp0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(ptrs[0] + i))), 16));
        __m512 acc[4];
        for (int q = 0; q < num_q; ++q) acc[q] = _mm512_mul_ps(vw[q][0], vp0);
        for (int s = 1; s < ns; ++s) {
          __m512 vps = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(ptrs[s] + i))), 16));
          for (int q = 0; q < num_q; ++q) acc[q] = _mm512_fmadd_ps(vw[q][s], vps, acc[q]);
        }
        for (int q = 0; q < num_q; ++q) _mm512_storeu_ps(dsts[q] + i, acc[q]);
      }
    }
  }
}

// Wave 6B-1: Column-Blocked BF16 MessageGate (ZERO horizontal reductions, ZERO tmp16/f16/g16, stack L2-hot mt<=24!)
// Bit-exact (0.000000) between M=1..8 and M>8 (identical kp accumulation order)!
static inline void ink_mg_down_pk_nb(
    const uint16_t* down_pk, const uint16_t (*cat)[2 * INK_H], float (*gf)[INK_GATE_RANK], int cnt, int nb
) {
  const int k_pairs = INK_H; // (2 * INK_H) / 2 = 2304
  const uint32_t* w_nb = (const uint32_t*)down_pk + (size_t)nb * (size_t)k_pairs * 16;
  int n0 = nb * 16;
  int dm0 = 0;
  for (; dm0 + 12 <= cnt; dm0 += 12) {
    const uint32_t *x0=(const uint32_t*)cat[dm0+0], *x1=(const uint32_t*)cat[dm0+1], *x2=(const uint32_t*)cat[dm0+2], *x3=(const uint32_t*)cat[dm0+3];
    const uint32_t *x4=(const uint32_t*)cat[dm0+4], *x5=(const uint32_t*)cat[dm0+5], *x6=(const uint32_t*)cat[dm0+6], *x7=(const uint32_t*)cat[dm0+7];
    const uint32_t *x8=(const uint32_t*)cat[dm0+8], *x9=(const uint32_t*)cat[dm0+9], *xa=(const uint32_t*)cat[dm0+10], *xb=(const uint32_t*)cat[dm0+11];
    __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
    __m512 a4=_mm512_setzero_ps(), a5=_mm512_setzero_ps(), a6=_mm512_setzero_ps(), a7=_mm512_setzero_ps();
    __m512 a8=_mm512_setzero_ps(), a9=_mm512_setzero_ps(), aa=_mm512_setzero_ps(), ab=_mm512_setzero_ps();
    for (int kp = 0; kp < k_pairs; ++kp) {
      __m512bh wv = (__m512bh)_mm512_load_si512((const void*)(w_nb + (size_t)kp * 16));
      a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_set1_epi32((int)x0[kp]), wv);
      a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_set1_epi32((int)x1[kp]), wv);
      a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_set1_epi32((int)x2[kp]), wv);
      a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_set1_epi32((int)x3[kp]), wv);
      a4 = _mm512_dpbf16_ps(a4, (__m512bh)_mm512_set1_epi32((int)x4[kp]), wv);
      a5 = _mm512_dpbf16_ps(a5, (__m512bh)_mm512_set1_epi32((int)x5[kp]), wv);
      a6 = _mm512_dpbf16_ps(a6, (__m512bh)_mm512_set1_epi32((int)x6[kp]), wv);
      a7 = _mm512_dpbf16_ps(a7, (__m512bh)_mm512_set1_epi32((int)x7[kp]), wv);
      a8 = _mm512_dpbf16_ps(a8, (__m512bh)_mm512_set1_epi32((int)x8[kp]), wv);
      a9 = _mm512_dpbf16_ps(a9, (__m512bh)_mm512_set1_epi32((int)x9[kp]), wv);
      aa = _mm512_dpbf16_ps(aa, (__m512bh)_mm512_set1_epi32((int)xa[kp]), wv);
      ab = _mm512_dpbf16_ps(ab, (__m512bh)_mm512_set1_epi32((int)xb[kp]), wv);
    }
    _mm512_store_ps(&gf[dm0+0][n0], a0);  _mm512_store_ps(&gf[dm0+1][n0], a1);
    _mm512_store_ps(&gf[dm0+2][n0], a2);  _mm512_store_ps(&gf[dm0+3][n0], a3);
    _mm512_store_ps(&gf[dm0+4][n0], a4);  _mm512_store_ps(&gf[dm0+5][n0], a5);
    _mm512_store_ps(&gf[dm0+6][n0], a6);  _mm512_store_ps(&gf[dm0+7][n0], a7);
    _mm512_store_ps(&gf[dm0+8][n0], a8);  _mm512_store_ps(&gf[dm0+9][n0], a9);
    _mm512_store_ps(&gf[dm0+10][n0], aa); _mm512_store_ps(&gf[dm0+11][n0], ab);
  }
  for (; dm0 + 4 <= cnt; dm0 += 4) {
    const uint32_t *x0=(const uint32_t*)cat[dm0+0], *x1=(const uint32_t*)cat[dm0+1], *x2=(const uint32_t*)cat[dm0+2], *x3=(const uint32_t*)cat[dm0+3];
    __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
    for (int kp = 0; kp < k_pairs; ++kp) {
      __m512bh wv = (__m512bh)_mm512_load_si512((const void*)(w_nb + (size_t)kp * 16));
      a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_set1_epi32((int)x0[kp]), wv);
      a1 = _mm512_dpbf16_ps(a1, (__m512bh)_mm512_set1_epi32((int)x1[kp]), wv);
      a2 = _mm512_dpbf16_ps(a2, (__m512bh)_mm512_set1_epi32((int)x2[kp]), wv);
      a3 = _mm512_dpbf16_ps(a3, (__m512bh)_mm512_set1_epi32((int)x3[kp]), wv);
    }
    _mm512_store_ps(&gf[dm0+0][n0], a0); _mm512_store_ps(&gf[dm0+1][n0], a1);
    _mm512_store_ps(&gf[dm0+2][n0], a2); _mm512_store_ps(&gf[dm0+3][n0], a3);
  }
  for (; dm0 < cnt; ++dm0) {
    const uint32_t* x0 = (const uint32_t*)cat[dm0];
    __m512 a0 = _mm512_setzero_ps();
    for (int kp = 0; kp < k_pairs; ++kp)
      a0 = _mm512_dpbf16_ps(a0, (__m512bh)_mm512_set1_epi32((int)x0[kp]), (__m512bh)_mm512_load_si512((const void*)(w_nb + (size_t)kp * 16)));
    _mm512_store_ps(&gf[dm0][n0], a0);
  }
}

static inline void ink_mg_tile_chunk(
    const ink_ctrl_t* c, const uint16_t cat[24][2 * INK_H],
    const float* x, const float* msg, const float* norm_w, float* out,
    int m0, int cnt
) {
  float gf[24][INK_GATE_RANK] __attribute__((aligned(64)));
  uint16_t gb[24][INK_GATE_RANK] __attribute__((aligned(64)));

  // Phase A: Column-blocked down_bf16 ([4 nb][2304 kp][16x2 bf16]) -> ZERO hsum4!
  for (int nb = 0; nb < 4; ++nb)
    ink_mg_down_pk_nb(c->down_bf16, cat, gf, cnt, nb);
  for (int dm = 0; dm < cnt; ++dm) {
    _mm512_store_si512((void*)(gb[dm] +  0), (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(gf[dm] + 16), _mm512_load_ps(gf[dm] +  0)));
    _mm512_store_si512((void*)(gb[dm] + 32), (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(gf[dm] + 48), _mm512_load_ps(gf[dm] + 32)));
  }

  // Phase B: Column-blocked forget + gain fused in 1 kp=0..31 loop (12 tok x 2 = 24 ZMMs, ZERO hsum4, ZERO tmp16!)
  __m512 vss[24];
  if (norm_w) { for (int dm = 0; dm < cnt; ++dm) vss[dm] = _mm512_setzero_ps(); }
  const __m512 vone = _mm512_set1_ps(1.0f);
  const uint32_t* fp32 = (const uint32_t*)c->forget_bf16;
  const uint32_t* gp32 = (const uint32_t*)c->gain_bf16;

  for (int nb = 0; nb < INK_H / 16; ++nb) {
    int n0 = nb * 16;
    const uint32_t* wfp = fp32 + (size_t)nb * 32 * 16;
    const uint32_t* wgp = gp32 + (size_t)nb * 32 * 16;
    int dm0 = 0;
    for (; dm0 + 12 <= cnt; dm0 += 12) {
      const uint32_t *g0=(const uint32_t*)gb[dm0+0], *g1=(const uint32_t*)gb[dm0+1], *g2=(const uint32_t*)gb[dm0+2], *g3=(const uint32_t*)gb[dm0+3];
      const uint32_t *g4=(const uint32_t*)gb[dm0+4], *g5=(const uint32_t*)gb[dm0+5], *g6=(const uint32_t*)gb[dm0+6], *g7=(const uint32_t*)gb[dm0+7];
      const uint32_t *g8=(const uint32_t*)gb[dm0+8], *g9=(const uint32_t*)gb[dm0+9], *ga=(const uint32_t*)gb[dm0+10], *gbp=(const uint32_t*)gb[dm0+11];
      __m512 af0=_mm512_setzero_ps(), af1=_mm512_setzero_ps(), af2=_mm512_setzero_ps(), af3=_mm512_setzero_ps();
      __m512 af4=_mm512_setzero_ps(), af5=_mm512_setzero_ps(), af6=_mm512_setzero_ps(), af7=_mm512_setzero_ps();
      __m512 af8=_mm512_setzero_ps(), af9=_mm512_setzero_ps(), afa=_mm512_setzero_ps(), afb=_mm512_setzero_ps();
      __m512 ag0=_mm512_setzero_ps(), ag1=_mm512_setzero_ps(), ag2=_mm512_setzero_ps(), ag3=_mm512_setzero_ps();
      __m512 ag4=_mm512_setzero_ps(), ag5=_mm512_setzero_ps(), ag6=_mm512_setzero_ps(), ag7=_mm512_setzero_ps();
      __m512 ag8=_mm512_setzero_ps(), ag9=_mm512_setzero_ps(), aga=_mm512_setzero_ps(), agb=_mm512_setzero_ps();
      for (int kp = 0; kp < 32; ++kp) {
        __m512bh wf = (__m512bh)_mm512_load_si512((const void*)(wfp + kp * 16));
        __m512bh wg = (__m512bh)_mm512_load_si512((const void*)(wgp + kp * 16));
        __m512bh bx;
        bx = (__m512bh)_mm512_set1_epi32((int)g0[kp]);  af0 = _mm512_dpbf16_ps(af0, bx, wf); ag0 = _mm512_dpbf16_ps(ag0, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g1[kp]);  af1 = _mm512_dpbf16_ps(af1, bx, wf); ag1 = _mm512_dpbf16_ps(ag1, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g2[kp]);  af2 = _mm512_dpbf16_ps(af2, bx, wf); ag2 = _mm512_dpbf16_ps(ag2, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g3[kp]);  af3 = _mm512_dpbf16_ps(af3, bx, wf); ag3 = _mm512_dpbf16_ps(ag3, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g4[kp]);  af4 = _mm512_dpbf16_ps(af4, bx, wf); ag4 = _mm512_dpbf16_ps(ag4, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g5[kp]);  af5 = _mm512_dpbf16_ps(af5, bx, wf); ag5 = _mm512_dpbf16_ps(ag5, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g6[kp]);  af6 = _mm512_dpbf16_ps(af6, bx, wf); ag6 = _mm512_dpbf16_ps(ag6, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g7[kp]);  af7 = _mm512_dpbf16_ps(af7, bx, wf); ag7 = _mm512_dpbf16_ps(ag7, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g8[kp]);  af8 = _mm512_dpbf16_ps(af8, bx, wf); ag8 = _mm512_dpbf16_ps(ag8, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)g9[kp]);  af9 = _mm512_dpbf16_ps(af9, bx, wf); ag9 = _mm512_dpbf16_ps(ag9, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)ga[kp]);  afa = _mm512_dpbf16_ps(afa, bx, wf); aga = _mm512_dpbf16_ps(aga, bx, wg);
        bx = (__m512bh)_mm512_set1_epi32((int)gbp[kp]); afb = _mm512_dpbf16_ps(afb, bx, wf); agb = _mm512_dpbf16_ps(agb, bx, wg);
      }
      __m512 af[12] = {af0,af1,af2,af3,af4,af5,af6,af7,af8,af9,afa,afb};
      __m512 ag[12] = {ag0,ag1,ag2,ag3,ag4,ag5,ag6,ag7,ag8,ag9,aga,agb};
      for (int d = 0; d < 12; ++d) {
        int m = m0 + dm0 + d;
        __m512 val = _mm512_fmadd_ps(_mm512_sub_ps(vone, ink_fast_tanh_avx512(af[d])), _mm512_loadu_ps(x + (size_t)m * INK_H + n0),
                                     _mm512_mul_ps(ink_fast_tanh_avx512(ag[d]), _mm512_loadu_ps(msg + (size_t)m * INK_H + n0)));
        _mm512_storeu_ps(out + (size_t)m * INK_H + n0, val);
        if (norm_w) vss[dm0 + d] = _mm512_fmadd_ps(val, val, vss[dm0 + d]);
      }
    }
    for (; dm0 < cnt; ++dm0) {
      const uint32_t* gd = (const uint32_t*)gb[dm0];
      __m512 af = _mm512_setzero_ps(), ag = _mm512_setzero_ps();
      for (int kp = 0; kp < 32; ++kp) {
        __m512bh bx = (__m512bh)_mm512_set1_epi32((int)gd[kp]);
        af = _mm512_dpbf16_ps(af, bx, (__m512bh)_mm512_load_si512((const void*)(wfp + kp * 16)));
        ag = _mm512_dpbf16_ps(ag, bx, (__m512bh)_mm512_load_si512((const void*)(wgp + kp * 16)));
      }
      int m = m0 + dm0;
      __m512 val = _mm512_fmadd_ps(_mm512_sub_ps(vone, ink_fast_tanh_avx512(af)), _mm512_loadu_ps(x + (size_t)m * INK_H + n0),
                                   _mm512_mul_ps(ink_fast_tanh_avx512(ag), _mm512_loadu_ps(msg + (size_t)m * INK_H + n0)));
      _mm512_storeu_ps(out + (size_t)m * INK_H + n0, val);
      if (norm_w) vss[dm0] = _mm512_fmadd_ps(val, val, vss[dm0]);
    }
  }

  if (norm_w) {
    for (int dm = 0; dm < cnt; ++dm) {
      float ss = _mm512_reduce_add_ps(vss[dm]);
      __m512 vinv = _mm512_set1_ps(1.0f / sqrtf(ss / (float)INK_H + INK_RMS_EPS));
      float* dst = out + (size_t)(m0 + dm) * INK_H;
      for (int i = 0; i < INK_H; i += 16)
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(dst + i), vinv), _mm512_loadu_ps(norm_w + i)));
    }
  }
}

// Column-Blocked M<=8 Message Gate Helpers (ZERO hsum4, 0.000000 bit-exact with ink_mg_tile_chunk!)
static inline void ink_mg_fg_blk16_m(
    const ink_ctrl_t* c, const uint16_t (*gb_m)[INK_GATE_RANK],
    const float* x, const float* msg, float* out_base, int out_stride, int M, int n0
) {
  const __m512 vone = _mm512_set1_ps(1.0f);
  int nb = n0 >> 4;
  const uint32_t* wfp = (const uint32_t*)c->forget_bf16 + (size_t)nb * 32 * 16;
  const uint32_t* wgp = (const uint32_t*)c->gain_bf16   + (size_t)nb * 32 * 16;
  __m512 af[8], ag[8];
  for (int m = 0; m < M; ++m) { af[m] = _mm512_setzero_ps(); ag[m] = _mm512_setzero_ps(); }
  for (int kp = 0; kp < 32; ++kp) {
    __m512bh wf = (__m512bh)_mm512_load_si512((const void*)(wfp + kp * 16));
    __m512bh wg = (__m512bh)_mm512_load_si512((const void*)(wgp + kp * 16));
    for (int m = 0; m < M; ++m) {
      __m512bh bx = (__m512bh)_mm512_set1_epi32((int)((const uint32_t*)gb_m[m])[kp]);
      af[m] = _mm512_dpbf16_ps(af[m], bx, wf);
      ag[m] = _mm512_dpbf16_ps(ag[m], bx, wg);
    }
  }
  for (int m = 0; m < M; ++m) {
    __m512 fg = ink_fast_tanh_avx512(af[m]);
    __m512 mg = ink_fast_tanh_avx512(ag[m]);
    __m512 vx = _mm512_loadu_ps(x + (size_t)m * INK_H + n0);
    __m512 vm = _mm512_loadu_ps(msg + (size_t)m * INK_H + n0);
    _mm512_storeu_ps(out_base + (size_t)m * out_stride + n0, _mm512_fmadd_ps(_mm512_sub_ps(vone, fg), vx, _mm512_mul_ps(mg, vm)));
  }
}

// Single-Region L1-Resident Fused Message Gate + RMSNorm (SAFE IN-PLACE out == x! Weight-shared for M<=8!)
static void ink_message_gate_normed(
    const ink_ctrl_t* c, const float* x, const float* msg, const float* norm_w, float* out, int M
) {
  if (M <= 8) {
    uint16_t cat_bf16[8][2 * INK_H] __attribute__((aligned(64)));
    float g[8][INK_GATE_RANK] __attribute__((aligned(64)));
    uint16_t g_bf16[8][INK_GATE_RANK] __attribute__((aligned(64)));
    float gated[8][INK_H] __attribute__((aligned(64)));
    #pragma omp parallel
    {
      #pragma omp for schedule(static)
      for (int m = 0; m < M; ++m) {
        unweighted_rmsnorm_bf16(x + (size_t)m * INK_H, cat_bf16[m], INK_H, INK_RMS_EPS);
        unweighted_rmsnorm_bf16(msg + (size_t)m * INK_H, cat_bf16[m] + INK_H, INK_H, INK_RMS_EPS);
      }
      #pragma omp for schedule(static)
      for (int nb = 0; nb < 4; ++nb)
        ink_mg_down_pk_nb(c->down_bf16, cat_bf16, g, M, nb);
      #pragma omp for schedule(static)
      for (int m = 0; m < M; ++m) f32_to_bf16_vec(g[m], g_bf16[m], INK_GATE_RANK);
      int nblk = INK_H / 16;
      #pragma omp for schedule(static)
      for (int bi = 0; bi < nblk; ++bi)
        ink_mg_fg_blk16_m(c, g_bf16, x, msg, &gated[0][0], INK_H, M, bi * 16);
      #pragma omp for schedule(static)
      for (int m = 0; m < M; ++m) {
        if (norm_w) rmsnorm_weighted(gated[m], norm_w, out + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
        else        memcpy(out + (size_t)m * INK_H, gated[m], INK_H * sizeof(float));
      }
    }
    return;
  }

  // M > 8: Stack L2-resident 12/24-token tiled fused column-blocked MessageGate!
  int mt_sz = (M >= 384) ? 24 : 12;
  int n_mt = (M + mt_sz - 1) / mt_sz;
  #pragma omp parallel for schedule(static)
  for (int mt = 0; mt < n_mt; ++mt) {
    int m0 = mt * mt_sz;
    int cnt = M - m0; if (cnt > mt_sz) cnt = mt_sz;
    uint16_t cat24[24][2 * INK_H] __attribute__((aligned(64)));
    for (int dm = 0; dm < cnt; ++dm) {
      int m = m0 + dm;
      unweighted_rmsnorm_bf16(x + (size_t)m * INK_H, cat24[dm], INK_H, INK_RMS_EPS);
      unweighted_rmsnorm_bf16(msg + (size_t)m * INK_H, cat24[dm] + INK_H, INK_H, INK_RMS_EPS);
    }
    ink_mg_tile_chunk(c, cat24, x, msg, norm_w, out, m0, cnt);
  }
}

// Local looped layers (M > 8): Q/K/V share identical x (tmp_a0) -> RMSNorm+BF16 x ONCE per 12/24-tok tile!
static void ink_message_gate_qkv_local_normed(
    const ink_layer_t* L, const float* x,
    const float* mq, const float* mk, const float* mv,
    float* q_out, float* k_out, float* v_out, int M
) {
  int mt_sz = (M >= 384) ? 24 : 12;
  int n_mt = (M + mt_sz - 1) / mt_sz;
  const float* ms[3] = {mq, mk, mv};
  const ink_ctrl_t* cs[3] = {&L->ctrl_q, &L->ctrl_k, &L->ctrl_v};
  float* outs[3] = {q_out, k_out, v_out};
  #pragma omp parallel for schedule(static)
  for (int mt = 0; mt < n_mt; ++mt) {
    int m0 = mt * mt_sz;
    int cnt = M - m0; if (cnt > mt_sz) cnt = mt_sz;
    uint16_t cat24[24][2 * INK_H] __attribute__((aligned(64)));
    for (int dm = 0; dm < cnt; ++dm)
      unweighted_rmsnorm_bf16(x + (size_t)(m0 + dm) * INK_H, cat24[dm], INK_H, INK_RMS_EPS);
    for (int p = 0; p < 3; ++p) {
      for (int dm = 0; dm < cnt; ++dm)
        unweighted_rmsnorm_bf16(ms[p] + (size_t)(m0 + dm) * INK_H, cat24[dm] + INK_H, INK_H, INK_RMS_EPS);
      ink_mg_tile_chunk(cs[p], cat24, x, ms[p], L->attn_norm, outs[p], m0, cnt);
    }
  }
}

static void ink_message_gate_qkv_small(
    const ink_layer_t* L, int M,
    const float* xq, const float* xk, const float* xv,
    const float* mq, const float* mk, const float* mv,
    float* q_out, float* k_out, float* v_out
) {
  uint16_t cat_bf16[3][8][2 * INK_H] __attribute__((aligned(64)));
  float g[3][8][INK_GATE_RANK] __attribute__((aligned(64)));
  uint16_t g_bf16[3][8][INK_GATE_RANK] __attribute__((aligned(64)));
  const float* xs[3] = {xq, xk, xv};
  const float* ms[3] = {mq, mk, mv};
  const ink_ctrl_t* cs[3] = {&L->ctrl_q, &L->ctrl_k, &L->ctrl_v};
  float* outs[3] = {q_out, k_out, v_out};
  const float* norms[3] = {
    L->is_local ? L->attn_norm : L->q_input_norm,
    L->is_local ? L->attn_norm : L->k_input_norm,
    L->is_local ? L->attn_norm : L->v_input_norm,
  };
  int shared_x = (xq == xk && xq == xv) ? 1 : 0;
  int tot_pm = 3 * M;
  #pragma omp parallel
  {
    if (shared_x) {
      #pragma omp for schedule(static)
      for (int m = 0; m < M; ++m) {
        unweighted_rmsnorm_bf16(xq + (size_t)m * INK_H, cat_bf16[0][m], INK_H, INK_RMS_EPS);
        memcpy(cat_bf16[1][m], cat_bf16[0][m], INK_H * sizeof(uint16_t));
        memcpy(cat_bf16[2][m], cat_bf16[0][m], INK_H * sizeof(uint16_t));
      }
      #pragma omp for schedule(static)
      for (int pm = 0; pm < tot_pm; ++pm) {
        int p = pm / M, m = pm % M;
        unweighted_rmsnorm_bf16(ms[p] + (size_t)m * INK_H, cat_bf16[p][m] + INK_H, INK_H, INK_RMS_EPS);
      }
    } else {
      #pragma omp for schedule(static)
      for (int pm = 0; pm < tot_pm; ++pm) {
        int p = pm / M, m = pm % M;
        unweighted_rmsnorm_bf16(xs[p] + (size_t)m * INK_H, cat_bf16[p][m], INK_H, INK_RMS_EPS);
        unweighted_rmsnorm_bf16(ms[p] + (size_t)m * INK_H, cat_bf16[p][m] + INK_H, INK_H, INK_RMS_EPS);
      }
    }
    // 12 tasks (3 ctrls x 4 nb blocks of 16): column-blocked ZERO hsum4!
    #pragma omp for schedule(static)
    for (int t = 0; t < 12; ++t) {
      int p = t >> 2, nb = t & 3;
      ink_mg_down_pk_nb(cs[p]->down_bf16, cat_bf16[p], g[p], M, nb);
    }
    #pragma omp for schedule(static)
    for (int pm = 0; pm < tot_pm; ++pm) {
      int p = pm / M, m = pm % M;
      f32_to_bf16_vec(g[p][m], g_bf16[p][m], INK_GATE_RANK);
    }
    // 432 tasks (3 ctrls x 144 blocks of 16): each loads forget+gain ONCE across all M tokens!
    int nblk = INK_H / 16;
    #pragma omp for schedule(static)
    for (int t = 0; t < 3 * nblk; ++t) {
      int p = t / nblk, bi = t % nblk;
      ink_mg_fg_blk16_m(cs[p], g_bf16[p], xs[p], ms[p], outs[p], INK_H, M, bi * 16);
    }
    #pragma omp for schedule(static)
    for (int pm = 0; pm < tot_pm; ++pm) {
      int p = pm / M, m = pm % M;
      rmsnorm_weighted(outs[p] + (size_t)m * INK_H, norms[p], outs[p] + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
    }
  }
}

// Vectorized AVX-512 Static ShortConv using pre-transposed [4][C] weights (4 vector loads instead of 64 scalar gathers!)
static inline void ink_static_sconv_1(float* xm, int C, const float* w_t, float* state_3xC) {
  const __m512 vinv_s = _mm512_set1_ps(1.0f / sqrtf(5.0f));
  float* s0 = state_3xC + 0 * C;
  float* s1 = state_3xC + 1 * C;
  float* s2 = state_3xC + 2 * C;
  const float* w0 = w_t + 0 * C;
  const float* w1 = w_t + 1 * C;
  const float* w2 = w_t + 2 * C;
  const float* w3 = w_t + 3 * C;
  for (int c0 = 0; c0 < C; c0 += 16) {
    __m512 vs0 = _mm512_loadu_ps(s0 + c0);
    __m512 vs1 = _mm512_loadu_ps(s1 + c0);
    __m512 vs2 = _mm512_loadu_ps(s2 + c0);
    __m512 cur = _mm512_loadu_ps(xm + c0);
    __m512 y = _mm512_mul_ps(_mm512_load_ps(w0 + c0), vs0);
    y = _mm512_fmadd_ps(_mm512_load_ps(w1 + c0), vs1, y);
    y = _mm512_fmadd_ps(_mm512_load_ps(w2 + c0), vs2, y);
    y = _mm512_fmadd_ps(_mm512_load_ps(w3 + c0), cur, y);
    _mm512_storeu_ps(s0 + c0, vs1);
    _mm512_storeu_ps(s1 + c0, vs2);
    _mm512_storeu_ps(s2 + c0, cur);
    _mm512_storeu_ps(xm + c0, _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s));
  }
}

static inline void ink_static_sconv_1_add(float* xm, const float* add_in, float* dst_out, int C, const float* w_t, float* state_3xC) {
  const __m512 vinv_s = _mm512_set1_ps(1.0f / sqrtf(5.0f));
  float* s0 = state_3xC + 0 * C;
  float* s1 = state_3xC + 1 * C;
  float* s2 = state_3xC + 2 * C;
  const float* w0 = w_t + 0 * C;
  const float* w1 = w_t + 1 * C;
  const float* w2 = w_t + 2 * C;
  const float* w3 = w_t + 3 * C;
  for (int c0 = 0; c0 < C; c0 += 16) {
    __m512 vs0 = _mm512_loadu_ps(s0 + c0);
    __m512 vs1 = _mm512_loadu_ps(s1 + c0);
    __m512 vs2 = _mm512_loadu_ps(s2 + c0);
    __m512 cur = _mm512_loadu_ps(xm + c0);
    __m512 y = _mm512_mul_ps(_mm512_load_ps(w0 + c0), vs0);
    y = _mm512_fmadd_ps(_mm512_load_ps(w1 + c0), vs1, y);
    y = _mm512_fmadd_ps(_mm512_load_ps(w2 + c0), vs2, y);
    y = _mm512_fmadd_ps(_mm512_load_ps(w3 + c0), cur, y);
    _mm512_storeu_ps(s0 + c0, vs1);
    _mm512_storeu_ps(s1 + c0, vs2);
    _mm512_storeu_ps(s2 + c0, cur);
    __m512 scv = _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s);
    __asm__("" : "+x"(scv));
    _mm512_storeu_ps(dst_out + c0, _mm512_add_ps(_mm512_loadu_ps(add_in + c0), scv));
  }
}

// 4x64-float tiled AVX-512 Static ShortConv with optional fused residual add & up to 4 mid-chunk state snapshots!
static void ink_static_sconv_seq_add(
    float* X, const float* add_in, float* dst_out, int M, int C, const float* w_t, float* state_3xC,
    int n_snaps, const int* snap_ms, float* const* snap_3xCs
) {
  const __m512 vinv_s = _mm512_set1_ps(1.0f / sqrtf(5.0f));
  float* s0 = state_3xC + 0 * C;
  float* s1 = state_3xC + 1 * C;
  float* s2 = state_3xC + 2 * C;
  const float* w0 = w_t + 0 * C;
  const float* w1 = w_t + 1 * C;
  const float* w2 = w_t + 2 * C;
  const float* w3 = w_t + 3 * C;
  int nblk64 = C / 64;
  #pragma omp parallel for schedule(static)
  for (int b = 0; b < nblk64; ++b) {
    int c_base = b * 64;
    __m512 vw0[4], vw1[4], vw2[4], vw3[4], vs0[4], vs1[4], vs2[4];
    for (int v = 0; v < 4; ++v) {
      int c0 = c_base + v * 16;
      vw0[v] = _mm512_load_ps(w0 + c0); vw1[v] = _mm512_load_ps(w1 + c0);
      vw2[v] = _mm512_load_ps(w2 + c0); vw3[v] = _mm512_load_ps(w3 + c0);
      vs0[v] = _mm512_loadu_ps(s0 + c0);
      vs1[v] = _mm512_loadu_ps(s1 + c0);
      vs2[v] = _mm512_loadu_ps(s2 + c0);
    }
    int next_si = 0;
    if (add_in) {
      for (int m = 0; m < M; ++m) {
        const float* xm = X + (size_t)m * C + c_base;
        const float* am = add_in + (size_t)m * C + c_base;
        float* dm = dst_out + (size_t)m * C + c_base;
        for (int v = 0; v < 4; ++v) {
          __m512 cur = _mm512_loadu_ps(xm + v * 16);
          __m512 y = _mm512_mul_ps(vw0[v], vs0[v]);
          y = _mm512_fmadd_ps(vw1[v], vs1[v], y);
          y = _mm512_fmadd_ps(vw2[v], vs2[v], y);
          y = _mm512_fmadd_ps(vw3[v], cur, y);
          vs0[v] = vs1[v]; vs1[v] = vs2[v]; vs2[v] = cur;
          __m512 scv = _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s);
          __asm__("" : "+x"(scv));
          _mm512_storeu_ps(dm + v * 16, _mm512_add_ps(_mm512_loadu_ps(am + v * 16), scv));
        }
        while (next_si < n_snaps && m == snap_ms[next_si]) {
          float* sp = snap_3xCs[next_si];
          for (int v = 0; v < 4; ++v) {
            int c0 = c_base + v * 16;
            _mm512_storeu_ps(sp + 0 * C + c0, vs0[v]);
            _mm512_storeu_ps(sp + 1 * C + c0, vs1[v]);
            _mm512_storeu_ps(sp + 2 * C + c0, vs2[v]);
          }
          next_si++;
        }
      }
    } else {
      for (int m = 0; m < M; ++m) {
        float* xm = X + (size_t)m * C + c_base;
        for (int v = 0; v < 4; ++v) {
          __m512 cur = _mm512_loadu_ps(xm + v * 16);
          __m512 y = _mm512_mul_ps(vw0[v], vs0[v]);
          y = _mm512_fmadd_ps(vw1[v], vs1[v], y);
          y = _mm512_fmadd_ps(vw2[v], vs2[v], y);
          y = _mm512_fmadd_ps(vw3[v], cur, y);
          vs0[v] = vs1[v]; vs1[v] = vs2[v]; vs2[v] = cur;
          _mm512_storeu_ps(xm + v * 16, _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s));
        }
        while (next_si < n_snaps && m == snap_ms[next_si]) {
          float* sp = snap_3xCs[next_si];
          for (int v = 0; v < 4; ++v) {
            int c0 = c_base + v * 16;
            _mm512_storeu_ps(sp + 0 * C + c0, vs0[v]);
            _mm512_storeu_ps(sp + 1 * C + c0, vs1[v]);
            _mm512_storeu_ps(sp + 2 * C + c0, vs2[v]);
          }
          next_si++;
        }
      }
    }
    for (int v = 0; v < 4; ++v) {
      int c0 = c_base + v * 16;
      _mm512_storeu_ps(s0 + c0, vs0[v]);
      _mm512_storeu_ps(s1 + c0, vs1[v]);
      _mm512_storeu_ps(s2 + c0, vs2[v]);
    }
  }
}

static inline void ink_static_sconv_seq(float* X, int M, int C, const float* w_t, float* state_3xC,
                                        int n_snaps, const int* snap_ms, float* const* snap_3xCs) {
  ink_static_sconv_seq_add(X, NULL, X, M, C, w_t, state_3xC, n_snaps, snap_ms, snap_3xCs);
}

static inline void ink_dynamic_sconv_1(
    float* xm, const float* di, const float* static_w, const float* weight_proj, float* state_3x1024
) {
  const __m512 vinv_s = _mm512_set1_ps(1.0f / 3.0f);
  float dyn[32];
  for (int r = 0; r < 32; ++r) dyn[r] = vec_dot_f32(di, weight_proj + (size_t)r * INK_H, INK_H);
  float* s0 = state_3x1024 + 0 * INK_KV_DIM;
  float* s1 = state_3x1024 + 1 * INK_KV_DIM;
  float* s2 = state_3x1024 + 2 * INK_KV_DIM;
  for (int h = 0; h < INK_N_KV; ++h) {
    __m512 vd0 = _mm512_set1_ps(dyn[h * 4 + 0]);
    __m512 vd1 = _mm512_set1_ps(dyn[h * 4 + 1]);
    __m512 vd2 = _mm512_set1_ps(dyn[h * 4 + 2]);
    __m512 vd3 = _mm512_set1_ps(dyn[h * 4 + 3]);
    for (int d = 0; d < INK_HEAD_DIM; d += 16) {
      int c = h * INK_HEAD_DIM + d;
      __m512 cur = _mm512_loadu_ps(xm + c);
      __m512 vs0 = _mm512_loadu_ps(s0 + c);
      __m512 vs1 = _mm512_loadu_ps(s1 + c);
      __m512 vs2 = _mm512_loadu_ps(s2 + c);
      __m512 y = _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(static_w + 0 * INK_KV_DIM + c), vd0), cur);
      y = _mm512_fmadd_ps(_mm512_add_ps(_mm512_loadu_ps(static_w + 1 * INK_KV_DIM + c), vd1), vs2, y);
      y = _mm512_fmadd_ps(_mm512_add_ps(_mm512_loadu_ps(static_w + 2 * INK_KV_DIM + c), vd2), vs1, y);
      y = _mm512_fmadd_ps(_mm512_add_ps(_mm512_loadu_ps(static_w + 3 * INK_KV_DIM + c), vd3), vs0, y);
      _mm512_storeu_ps(s0 + c, vs1);
      _mm512_storeu_ps(s1 + c, vs2);
      _mm512_storeu_ps(s2 + c, cur);
      _mm512_storeu_ps(xm + c, _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s));
    }
  }
}

static void ink_dynamic_sconv_seq(
    ink_engine_t* e, float* X, const float* DI, int M,
    const float* static_w, const float* weight_proj, float* state_3x1024,
    int n_snaps, const int* snap_ms, float* const* snap_3x1024s
) {
  const __m512 vinv_s = _mm512_set1_ps(1.0f / 3.0f);
  float* dyn_all = e->sconv_dyn;
  // Parallel across tokens m = 0..M-1 (exact same vec_dot_f32 as ink_dynamic_sconv_1 -> BIT-EXACT!)
  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m) {
    const float* di = DI + (size_t)m * INK_H;
    float* dm = dyn_all + (size_t)m * 32;
    for (int r = 0; r < 32; ++r) dm[r] = vec_dot_f32(di, weight_proj + (size_t)r * INK_H, INK_H);
  }
  // Parallel across 16 half-heads (each 64 channels = 4 ZMM regs in-register for entire M loop!)
  float* s0 = state_3x1024 + 0 * INK_KV_DIM;
  float* s1 = state_3x1024 + 1 * INK_KV_DIM;
  float* s2 = state_3x1024 + 2 * INK_KV_DIM;
  #pragma omp parallel for schedule(static)
  for (int hh = 0; hh < 16; ++hh) {
    int h = hh >> 1;
    int c_base = hh * 64;
    __m512 sw0[4], sw1[4], sw2[4], sw3[4], vs0[4], vs1[4], vs2[4];
    for (int v = 0; v < 4; ++v) {
      int c = c_base + v * 16;
      sw0[v] = _mm512_loadu_ps(static_w + 0 * INK_KV_DIM + c);
      sw1[v] = _mm512_loadu_ps(static_w + 1 * INK_KV_DIM + c);
      sw2[v] = _mm512_loadu_ps(static_w + 2 * INK_KV_DIM + c);
      sw3[v] = _mm512_loadu_ps(static_w + 3 * INK_KV_DIM + c);
      vs0[v] = _mm512_loadu_ps(s0 + c);
      vs1[v] = _mm512_loadu_ps(s1 + c);
      vs2[v] = _mm512_loadu_ps(s2 + c);
    }
    int next_si = 0;
    for (int m = 0; m < M; ++m) {
      const float* dm = dyn_all + (size_t)m * 32 + h * 4;
      __m512 vd0 = _mm512_set1_ps(dm[0]), vd1 = _mm512_set1_ps(dm[1]);
      __m512 vd2 = _mm512_set1_ps(dm[2]), vd3 = _mm512_set1_ps(dm[3]);
      float* xm = X + (size_t)m * INK_KV_DIM + c_base;
      for (int v = 0; v < 4; ++v) {
        __m512 cur = _mm512_loadu_ps(xm + v * 16);
        __m512 y = _mm512_mul_ps(_mm512_add_ps(sw0[v], vd0), cur);
        y = _mm512_fmadd_ps(_mm512_add_ps(sw1[v], vd1), vs2[v], y);
        y = _mm512_fmadd_ps(_mm512_add_ps(sw2[v], vd2), vs1[v], y);
        y = _mm512_fmadd_ps(_mm512_add_ps(sw3[v], vd3), vs0[v], y);
        vs0[v] = vs1[v]; vs1[v] = vs2[v]; vs2[v] = cur;
        _mm512_storeu_ps(xm + v * 16, _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s));
      }
      while (next_si < n_snaps && m == snap_ms[next_si]) {
        float* sp = snap_3x1024s[next_si];
        for (int v = 0; v < 4; ++v) {
          int c = c_base + v * 16;
          _mm512_storeu_ps(sp + 0 * INK_KV_DIM + c, vs0[v]);
          _mm512_storeu_ps(sp + 1 * INK_KV_DIM + c, vs1[v]);
          _mm512_storeu_ps(sp + 2 * INK_KV_DIM + c, vs2[v]);
        }
        next_si++;
      }
    }
    for (int v = 0; v < 4; ++v) {
      int c = c_base + v * 16;
      _mm512_storeu_ps(s0 + c, vs0[v]);
      _mm512_storeu_ps(s1 + c, vs1[v]);
      _mm512_storeu_ps(s2 + c, vs2[v]);
    }
  }
}

// =========================================================================
// Wave 6B-3: Symmetric Per-Token/Head Paged INT8 KV Cache + AVX-512 VNNI vpdpbusd
//   - 2x smaller KV RAM (3.14 GiB vs 6.00 GiB @ 32K toks)
//   - 2x less K & V bandwidth + 2x fewer MACs + ZERO horizontal reductions!
//   - 0.000000 BIT-EXACT across M=1, B=2..8, Spec M=8, and Prefill M>=8!
// =========================================================================
static const int32_t INK_REV16[16] __attribute__((aligned(64))) = {
  15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
};

static inline size_t ink_kv_blk_idx(const ink_engine_t* e, int cache_idx, int pb, int kvh) {
  return ((size_t)cache_idx * (size_t)e->num_kv_blocks + (size_t)pb) * INK_N_KV + (size_t)kvh;
}

static inline void ink_kv_i8_quant_q(const float* q_f32, uint32_t q_u8_quad[32], float* q_scale_out) {
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const __m128i v128 = _mm_set1_epi8((char)128);
  __m512 vmax = _mm512_setzero_ps();
  __m512 r[8];
  for (int i = 0; i < 8; ++i) {
    r[i] = _mm512_loadu_ps(q_f32 + i * 16);
    vmax = _mm512_max_ps(vmax, _mm512_and_ps(r[i], absm));
  }
  float amax = _mm512_reduce_max_ps(vmax);
  float qs = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
  *q_scale_out = qs;
  __m512 vinv = _mm512_set1_ps(1.0f / qs);
  uint8_t* qdst = (uint8_t*)q_u8_quad;
  for (int i = 0; i < 8; ++i) {
    __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(r[i], vinv), vlo), vhi);
    __m128i qi = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf));
    _mm_storeu_si128((__m128i*)(qdst + i * 16), _mm_add_epi8(qi, v128));
  }
}

static inline void ink_kv_i8_write_k_token(
    ink_engine_t* e, int cache_idx, const ink_slot_t* sl, int pos, const float* km
) {
  int pb = sl->block_table[pos >> 4];
  int bo = pos & 15;
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  for (int h = 0; h < INK_N_KV; ++h) {
    const float* kh = km + h * INK_HEAD_DIM;
    __m512 kv[8], vss = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) {
      kv[i] = _mm512_loadu_ps(kh + i * 16);
      vss = _mm512_fmadd_ps(kv[i], kv[i], vss);
    }
    float fac = INK_QK_CLIP / (sqrtf(_mm512_reduce_add_ps(vss)) + 1e-6f);
    if (fac > 1.0f) fac = 1.0f;
    __m512 vfac = _mm512_set1_ps(fac);
    __m512 kmax = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) {
      kv[i] = _mm512_mul_ps(kv[i], vfac);
      kmax = _mm512_max_ps(kmax, _mm512_and_ps(kv[i], absm));
    }
    float kamax = _mm512_reduce_max_ps(kmax);
    float ks = (kamax > 1e-12f) ? (kamax / 127.0f) : 1.0f;
    __m512 kinv = _mm512_set1_ps(1.0f / ks);
    int8_t kq[128] __attribute__((aligned(64)));
    int32_t ksum = 0;
    for (int i = 0; i < 8; ++i) {
      __m512i ki32 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(kv[i], kinv), vlo), vhi));
      ksum += _mm512_reduce_add_epi32(ki32);
      _mm_storeu_si128((__m128i*)(kq + i * 16), _mm512_cvtepi32_epi8(ki32));
    }
    size_t idx = ink_kv_blk_idx(e, cache_idx, pb, h);
    e->kv_k_scale_pool[idx * 16 + bo] = ks;
    e->kv_k_bias_pool[idx * 16 + bo]  = 128 * ksum;
    uint32_t* kp = e->kv_k_i8_pool + idx * 512;
    const uint32_t* kq32 = (const uint32_t*)kq;
    for (int dq = 0; dq < 32; ++dq) kp[dq * 16 + bo] = kq32[dq];
  }
}

static inline void ink_kv_i8_quant_v_head(const float* vh, int8_t vq[128], float* vs_out) {
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  __m512 vv[8], vss = _mm512_setzero_ps();
  for (int i = 0; i < 8; ++i) {
    vv[i] = _mm512_loadu_ps(vh + i * 16);
    vss = _mm512_fmadd_ps(vv[i], vv[i], vss);
  }
  __m512 vinv_rms = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(vss) / (float)INK_HEAD_DIM + INK_RMS_EPS));
  __m512 vmax = _mm512_setzero_ps();
  for (int i = 0; i < 8; ++i) {
    vv[i] = _mm512_mul_ps(vv[i], vinv_rms);
    vmax = _mm512_max_ps(vmax, _mm512_and_ps(vv[i], absm));
  }
  float vamax = _mm512_reduce_max_ps(vmax);
  float vs = (vamax > 1e-12f) ? (vamax / 127.0f) : 1.0f;
  *vs_out = vs;
  __m512 vinv = _mm512_set1_ps(1.0f / vs);
  for (int i = 0; i < 8; ++i) {
    __m512i vi32 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(vv[i], vinv), vlo), vhi));
    _mm_storeu_si128((__m128i*)(vq + i * 16), _mm512_cvtepi32_epi8(vi32));
  }
}

static inline void ink_kv_i8_write_v_single(
    ink_engine_t* e, int cache_idx, const ink_slot_t* sl, int pos, const float* vm
) {
  int pb = sl->block_table[pos >> 4];
  int bo = pos & 15;
  int kquad = bo >> 2, ksub = bo & 3;
  for (int h = 0; h < INK_N_KV; ++h) {
    int8_t vq[128] __attribute__((aligned(64)));
    float vs;
    ink_kv_i8_quant_v_head(vm + h * INK_HEAD_DIM, vq, &vs);
    size_t idx = ink_kv_blk_idx(e, cache_idx, pb, h);
    e->kv_v_scale_pool[idx * 16 + bo] = vs;
    uint32_t* vp = e->kv_v_i8_pool + idx * 512;
    for (int d16 = 0; d16 < 8; ++d16) {
      uint8_t* dst = (uint8_t*)(vp + (kquad * 8 + d16) * 16);
      for (int lane = 0; lane < 16; ++lane) dst[lane * 4 + ksub] = (uint8_t)vq[d16 * 16 + lane];
    }
  }
}

static inline void ink_kv_i8_write_v_quad(
    ink_engine_t* e, int cache_idx, const ink_slot_t* sl, int pos_q4,
    const float* vm0, const float* vm1, const float* vm2, const float* vm3
) {
  int pb = sl->block_table[pos_q4 >> 4];
  int bo0 = pos_q4 & 15;
  int kquad = bo0 >> 2;
  for (int h = 0; h < INK_N_KV; ++h) {
    int8_t vq0[128] __attribute__((aligned(64))), vq1[128] __attribute__((aligned(64)));
    int8_t vq2[128] __attribute__((aligned(64))), vq3[128] __attribute__((aligned(64)));
    float vs0, vs1, vs2, vs3;
    ink_kv_i8_quant_v_head(vm0 + h * INK_HEAD_DIM, vq0, &vs0);
    ink_kv_i8_quant_v_head(vm1 + h * INK_HEAD_DIM, vq1, &vs1);
    ink_kv_i8_quant_v_head(vm2 + h * INK_HEAD_DIM, vq2, &vs2);
    ink_kv_i8_quant_v_head(vm3 + h * INK_HEAD_DIM, vq3, &vs3);
    size_t idx = ink_kv_blk_idx(e, cache_idx, pb, h);
    float* vsp = e->kv_v_scale_pool + idx * 16 + bo0;
    vsp[0] = vs0; vsp[1] = vs1; vsp[2] = vs2; vsp[3] = vs3;
    uint32_t* vp = e->kv_v_i8_pool + idx * 512 + (size_t)kquad * 8 * 16;
    for (int d16 = 0; d16 < 8; ++d16) {
      __m128i b0 = _mm_load_si128((const __m128i*)(vq0 + d16 * 16));
      __m128i b1 = _mm_load_si128((const __m128i*)(vq1 + d16 * 16));
      __m128i b2 = _mm_load_si128((const __m128i*)(vq2 + d16 * 16));
      __m128i b3 = _mm_load_si128((const __m128i*)(vq3 + d16 * 16));
      __m128i lo01 = _mm_unpacklo_epi8(b0, b1), hi01 = _mm_unpackhi_epi8(b0, b1);
      __m128i lo23 = _mm_unpacklo_epi8(b2, b3), hi23 = _mm_unpackhi_epi8(b2, b3);
      uint32_t* dst = vp + d16 * 16;
      _mm_storeu_si128((__m128i*)(dst +  0), _mm_unpacklo_epi16(lo01, lo23));
      _mm_storeu_si128((__m128i*)(dst +  4), _mm_unpackhi_epi16(lo01, lo23));
      _mm_storeu_si128((__m128i*)(dst +  8), _mm_unpacklo_epi16(hi01, hi23));
      _mm_storeu_si128((__m128i*)(dst + 12), _mm_unpackhi_epi16(hi01, hi23));
    }
  }
}

static inline __m512 ink_kv_i8_qk_1blk(
    const uint32_t* q_u8_quad, float q_sc_attn,
    const uint32_t* kp_i8, const float* k_scale, const int32_t* k_bias
) {
  __m512i acc = _mm512_setzero_si512();
  for (int dq = 0; dq < 32; ++dq)
    acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32((int)q_u8_quad[dq]),
                              _mm512_load_si512((const void*)(kp_i8 + dq * 16)));
  __m512i unb = _mm512_sub_epi32(acc, _mm512_load_si512((const void*)k_bias));
  __m512 res = _mm512_mul_ps(_mm512_cvtepi32_ps(unb), _mm512_mul_ps(_mm512_set1_ps(q_sc_attn), _mm512_load_ps(k_scale)));
  __asm__("" : "+v"(res));
  return res;
}

static inline int ink_kv_i8_quant_pw(__m512 vw, const float* v_scale, uint32_t w_quad[4], float* wsc_out) {
  __m512 vws = _mm512_mul_ps(vw, _mm512_load_ps(v_scale));
  float wmax = _mm512_reduce_max_ps(vws);
  if (wmax <= 1e-30f) {
    *wsc_out = 0.0f;
    w_quad[0] = w_quad[1] = w_quad[2] = w_quad[3] = 0;
    return 0;
  }
  *wsc_out = wmax * (1.0f / 255.0f);
  __m512i wi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_mul_ps(vws, _mm512_set1_ps(255.0f / wmax)), _mm512_set1_ps(255.0f)));
  _mm_storeu_si128((__m128i*)w_quad, _mm512_cvtusepi32_epi8(wi));
  return 1;
}

static inline void ink_kv_i8_pv_1blk(
    __m512 vw, const uint32_t* vp_i8, const float* v_scale, __m512 acc[8]
) {
  uint32_t w_quad[4]; float wsc;
  if (!ink_kv_i8_quant_pw(vw, v_scale, w_quad, &wsc)) return;
  __m512i i0=_mm512_setzero_si512(), i1=_mm512_setzero_si512(), i2=_mm512_setzero_si512(), i3=_mm512_setzero_si512();
  __m512i i4=_mm512_setzero_si512(), i5=_mm512_setzero_si512(), i6=_mm512_setzero_si512(), i7=_mm512_setzero_si512();
  for (int kq = 0; kq < 4; ++kq) {
    __m512i vwq = _mm512_set1_epi32((int)w_quad[kq]);
    const uint32_t* vpk = vp_i8 + (size_t)kq * 8 * 16;
    i0 = _mm512_dpbusd_epi32(i0, vwq, _mm512_load_si512((const void*)(vpk + 0 * 16)));
    i1 = _mm512_dpbusd_epi32(i1, vwq, _mm512_load_si512((const void*)(vpk + 1 * 16)));
    i2 = _mm512_dpbusd_epi32(i2, vwq, _mm512_load_si512((const void*)(vpk + 2 * 16)));
    i3 = _mm512_dpbusd_epi32(i3, vwq, _mm512_load_si512((const void*)(vpk + 3 * 16)));
    i4 = _mm512_dpbusd_epi32(i4, vwq, _mm512_load_si512((const void*)(vpk + 4 * 16)));
    i5 = _mm512_dpbusd_epi32(i5, vwq, _mm512_load_si512((const void*)(vpk + 5 * 16)));
    i6 = _mm512_dpbusd_epi32(i6, vwq, _mm512_load_si512((const void*)(vpk + 6 * 16)));
    i7 = _mm512_dpbusd_epi32(i7, vwq, _mm512_load_si512((const void*)(vpk + 7 * 16)));
  }
  __m512 vwsc = _mm512_set1_ps(wsc);
  acc[0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0), vwsc, acc[0]);
  acc[1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1), vwsc, acc[1]);
  acc[2] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i2), vwsc, acc[2]);
  acc[3] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i3), vwsc, acc[3]);
  acc[4] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i4), vwsc, acc[4]);
  acc[5] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i5), vwsc, acc[5]);
  acc[6] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i6), vwsc, acc[6]);
  acc[7] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i7), vwsc, acc[7]);
}

static inline void ink_attn_p1_i8_partial_blk(
    const ink_engine_t* e, int cache_idx, const ink_slot_t* sl, int kvh, int bi,
    int pos, int j_start, int b_start, int b_end,
    const uint32_t q_u8[12][32], const float q_sc_attn[12],
    const float rbias[12][INK_REL_EXTENT], float* sc_q[12], float mx[12], int dm
) {
  int pb = sl->block_table[bi];
  size_t idx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
  const uint32_t* kp = e->kv_k_i8_pool + idx * 512;
  const float* ks    = e->kv_k_scale_pool + idx * 16;
  const int32_t* kb  = e->kv_k_bias_pool + idx * 16;
  int t0 = (bi == b_start) ? (j_start & 15) : 0;
  int t1 = (bi == b_end)   ? (pos & 15)     : 15;
  int j_base = bi * INK_KV_BLK;
  int oi_base = j_base + t0 - j_start;
  int qs[3] = { 0 * 4 + dm, 1 * 4 + dm, 2 * 4 + dm };
  __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(), a2 = _mm512_setzero_si512();
  for (int dq = 0; dq < 32; ++dq) {
    __m512i vk = _mm512_load_si512((const void*)(kp + dq * 16));
    a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int)q_u8[qs[0]][dq]), vk);
    a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32((int)q_u8[qs[1]][dq]), vk);
    a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32((int)q_u8[qs[2]][dq]), vk);
  }
  __m512i vkb = _mm512_load_si512((const void*)kb);
  __m512 vks  = _mm512_load_ps(ks);
  float sbuf[3][16] __attribute__((aligned(64)));
  _mm512_store_ps(sbuf[0], _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a0, vkb)), _mm512_mul_ps(_mm512_set1_ps(q_sc_attn[qs[0]]), vks)));
  _mm512_store_ps(sbuf[1], _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a1, vkb)), _mm512_mul_ps(_mm512_set1_ps(q_sc_attn[qs[1]]), vks)));
  _mm512_store_ps(sbuf[2], _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a2, vkb)), _mm512_mul_ps(_mm512_set1_ps(q_sc_attn[qs[2]]), vks)));
  for (int t = t0; t <= t1; ++t) {
    int dist = pos - (j_base + t);
    int oi = oi_base + (t - t0);
    for (int g = 0; g < 3; ++g) {
      int q = qs[g];
      float sv = sbuf[g][t] + ((dist < INK_REL_EXTENT) ? rbias[q][dist] : 0.0f);
      sc_q[q][oi] = sv;
      if (sv > mx[q]) mx[q] = sv;
    }
  }
}

// Zero-spill Pass 1 (12Q x 16K) INT8 VNNI full 16-key block microkernel (ZERO horizontal reductions, 2x less K BW!)
static __attribute__((noinline)) void ink_p1_i8_12x16_fullblk(
    const uint32_t* __restrict__ kp_i8, const float* __restrict__ k_scale, const int32_t* __restrict__ k_bias,
    const uint32_t q_u8[12][32], const float q_sc_attn[12],
    int pos0, int j_base, const int oi_dm[4],
    const float rbias[12][INK_REL_EXTENT],
    float* __restrict__ sc_q[12], __m512 vmax_q[12]
) {
  __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512(), a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
  __m512i a4=_mm512_setzero_si512(), a5=_mm512_setzero_si512(), a6=_mm512_setzero_si512(), a7=_mm512_setzero_si512();
  __m512i a8=_mm512_setzero_si512(), a9=_mm512_setzero_si512(), a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
  for (int dq = 0; dq < 32; ++dq) {
    __m512i vk = _mm512_load_si512((const void*)(kp_i8 + dq * 16));
    a0  = _mm512_dpbusd_epi32(a0,  _mm512_set1_epi32((int)q_u8[ 0][dq]), vk);
    a1  = _mm512_dpbusd_epi32(a1,  _mm512_set1_epi32((int)q_u8[ 1][dq]), vk);
    a2  = _mm512_dpbusd_epi32(a2,  _mm512_set1_epi32((int)q_u8[ 2][dq]), vk);
    a3  = _mm512_dpbusd_epi32(a3,  _mm512_set1_epi32((int)q_u8[ 3][dq]), vk);
    a4  = _mm512_dpbusd_epi32(a4,  _mm512_set1_epi32((int)q_u8[ 4][dq]), vk);
    a5  = _mm512_dpbusd_epi32(a5,  _mm512_set1_epi32((int)q_u8[ 5][dq]), vk);
    a6  = _mm512_dpbusd_epi32(a6,  _mm512_set1_epi32((int)q_u8[ 6][dq]), vk);
    a7  = _mm512_dpbusd_epi32(a7,  _mm512_set1_epi32((int)q_u8[ 7][dq]), vk);
    a8  = _mm512_dpbusd_epi32(a8,  _mm512_set1_epi32((int)q_u8[ 8][dq]), vk);
    a9  = _mm512_dpbusd_epi32(a9,  _mm512_set1_epi32((int)q_u8[ 9][dq]), vk);
    a10 = _mm512_dpbusd_epi32(a10, _mm512_set1_epi32((int)q_u8[10][dq]), vk);
    a11 = _mm512_dpbusd_epi32(a11, _mm512_set1_epi32((int)q_u8[11][dq]), vk);
  }
  __m512i av[12] = {a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11};
  __m512i vkb   = _mm512_load_si512((const void*)k_bias);
  __m512  vks   = _mm512_load_ps(k_scale);
  __m512i vrev  = _mm512_load_si512((const void*)INK_REV16);
  int d0_base = pos0 - j_base;

  if (d0_base + 3 < INK_REL_EXTENT) {
    for (int q = 0; q < 12; ++q) {
      int dm = q & 3;
      int d15 = d0_base + dm - 15;
      __m512 s16 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(av[q], vkb)),
                                 _mm512_mul_ps(_mm512_set1_ps(q_sc_attn[q]), vks));
      __asm__("" : "+v"(s16));
      s16 = _mm512_add_ps(s16, _mm512_permutexvar_ps(vrev, _mm512_loadu_ps(rbias[q] + d15)));
      _mm512_storeu_ps(sc_q[q] + oi_dm[dm], s16);
      vmax_q[q] = _mm512_max_ps(vmax_q[q], s16);
    }
  } else if (d0_base - 15 < INK_REL_EXTENT) {
    for (int q = 0; q < 12; ++q) {
      int dm = q & 3;
      int d0 = d0_base + dm, d15 = d0 - 15;
      __m512 s16 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(av[q], vkb)),
                                 _mm512_mul_ps(_mm512_set1_ps(q_sc_attn[q]), vks));
      __asm__("" : "+v"(s16));
      if (d0 < INK_REL_EXTENT) {
        s16 = _mm512_add_ps(s16, _mm512_permutexvar_ps(vrev, _mm512_loadu_ps(rbias[q] + d15)));
      } else if (d15 < INK_REL_EXTENT) {
        float rt[16] __attribute__((aligned(64)));
        for (int t = 0; t < 16; ++t) { int d = d0 - t; rt[t] = (d < INK_REL_EXTENT) ? rbias[q][d] : 0.0f; }
        s16 = _mm512_add_ps(s16, _mm512_load_ps(rt));
      }
      _mm512_storeu_ps(sc_q[q] + oi_dm[dm], s16);
      vmax_q[q] = _mm512_max_ps(vmax_q[q], s16);
    }
  } else {
    for (int q = 0; q < 12; ++q) {
      int dm = q & 3;
      __m512 s16 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(av[q], vkb)),
                                 _mm512_mul_ps(_mm512_set1_ps(q_sc_attn[q]), vks));
      _mm512_storeu_ps(sc_q[q] + oi_dm[dm], s16);
      vmax_q[q] = _mm512_max_ps(vmax_q[q], s16);
    }
  }
}

// Zero-spill Pass 3 (12Q x 2D x 16K) Unsigned*Signed INT8 VNNI full-block microkernel (24 ZMM i32 accs, 2x less V BW!)
static __attribute__((noinline)) void ink_p3_i8_12x2_blk(
    const uint32_t* __restrict__ vp_i8,
    const uint32_t wq[12][4], const float wsc[12],
    int i0, int i1,
    __m512* __restrict__ acc0_io, __m512* __restrict__ acc1_io
) {
  __m512i a0_0=_mm512_setzero_si512(), a0_1=_mm512_setzero_si512(), a0_2=_mm512_setzero_si512(), a0_3=_mm512_setzero_si512();
  __m512i a0_4=_mm512_setzero_si512(), a0_5=_mm512_setzero_si512(), a0_6=_mm512_setzero_si512(), a0_7=_mm512_setzero_si512();
  __m512i a0_8=_mm512_setzero_si512(), a0_9=_mm512_setzero_si512(), a0_10=_mm512_setzero_si512(), a0_11=_mm512_setzero_si512();
  __m512i a1_0=_mm512_setzero_si512(), a1_1=_mm512_setzero_si512(), a1_2=_mm512_setzero_si512(), a1_3=_mm512_setzero_si512();
  __m512i a1_4=_mm512_setzero_si512(), a1_5=_mm512_setzero_si512(), a1_6=_mm512_setzero_si512(), a1_7=_mm512_setzero_si512();
  __m512i a1_8=_mm512_setzero_si512(), a1_9=_mm512_setzero_si512(), a1_10=_mm512_setzero_si512(), a1_11=_mm512_setzero_si512();

  for (int kq = 0; kq < 4; ++kq) {
    const uint32_t* vpk = vp_i8 + (size_t)kq * 8 * 16;
    __m512i vv0 = _mm512_load_si512((const void*)(vpk + i0 * 16));
    __m512i vv1 = _mm512_load_si512((const void*)(vpk + i1 * 16));
    __m512i b;
    b = _mm512_set1_epi32((int)wq[ 0][kq]); a0_0  = _mm512_dpbusd_epi32(a0_0,  b, vv0); a1_0  = _mm512_dpbusd_epi32(a1_0,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 1][kq]); a0_1  = _mm512_dpbusd_epi32(a0_1,  b, vv0); a1_1  = _mm512_dpbusd_epi32(a1_1,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 2][kq]); a0_2  = _mm512_dpbusd_epi32(a0_2,  b, vv0); a1_2  = _mm512_dpbusd_epi32(a1_2,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 3][kq]); a0_3  = _mm512_dpbusd_epi32(a0_3,  b, vv0); a1_3  = _mm512_dpbusd_epi32(a1_3,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 4][kq]); a0_4  = _mm512_dpbusd_epi32(a0_4,  b, vv0); a1_4  = _mm512_dpbusd_epi32(a1_4,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 5][kq]); a0_5  = _mm512_dpbusd_epi32(a0_5,  b, vv0); a1_5  = _mm512_dpbusd_epi32(a1_5,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 6][kq]); a0_6  = _mm512_dpbusd_epi32(a0_6,  b, vv0); a1_6  = _mm512_dpbusd_epi32(a1_6,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 7][kq]); a0_7  = _mm512_dpbusd_epi32(a0_7,  b, vv0); a1_7  = _mm512_dpbusd_epi32(a1_7,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 8][kq]); a0_8  = _mm512_dpbusd_epi32(a0_8,  b, vv0); a1_8  = _mm512_dpbusd_epi32(a1_8,  b, vv1);
    b = _mm512_set1_epi32((int)wq[ 9][kq]); a0_9  = _mm512_dpbusd_epi32(a0_9,  b, vv0); a1_9  = _mm512_dpbusd_epi32(a1_9,  b, vv1);
    b = _mm512_set1_epi32((int)wq[10][kq]); a0_10 = _mm512_dpbusd_epi32(a0_10, b, vv0); a1_10 = _mm512_dpbusd_epi32(a1_10, b, vv1);
    b = _mm512_set1_epi32((int)wq[11][kq]); a0_11 = _mm512_dpbusd_epi32(a0_11, b, vv0); a1_11 = _mm512_dpbusd_epi32(a1_11, b, vv1);
  }
  __m512i r0[12] = {a0_0,a0_1,a0_2,a0_3,a0_4,a0_5,a0_6,a0_7,a0_8,a0_9,a0_10,a0_11};
  __m512i r1[12] = {a1_0,a1_1,a1_2,a1_3,a1_4,a1_5,a1_6,a1_7,a1_8,a1_9,a1_10,a1_11};
  for (int q = 0; q < 12; ++q) {
    __m512 s = _mm512_set1_ps(wsc[q]);
    acc0_io[q] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r0[q]), s, acc0_io[q]);
    acc1_io[q] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r1[q]), s, acc1_io[q]);
  }
}

static inline void ink_attn_p3_i8_partial_blk(
    const ink_engine_t* e, int cache_idx, const ink_slot_t* sl, int kvh, int bi,
    int pos, int j_start, int b_start, int b_end,
    float* const sc_q[12], __m512 acc_all[4][2][12], int dm
) {
  int pb = sl->block_table[bi];
  size_t idx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
  const uint32_t* vp = e->kv_v_i8_pool + idx * 512;
  const float* vs    = e->kv_v_scale_pool + idx * 16;
  int t0 = (bi == b_start) ? (j_start & 15) : 0;
  int t1 = (bi == b_end)   ? (pos & 15)     : 15;
  int oi_blk = bi * INK_KV_BLK + t0 - j_start;
  for (int g = 0; g < 3; ++g) {
    int q = g * 4 + dm;
    float pw[16] __attribute__((aligned(64)));
    memset(pw, 0, sizeof(pw));
    for (int t = t0; t <= t1; ++t) pw[t] = sc_q[q][oi_blk + (t - t0)];
    __m512 acc8[8] = {
      acc_all[0][0][q], acc_all[0][1][q], acc_all[1][0][q], acc_all[1][1][q],
      acc_all[2][0][q], acc_all[2][1][q], acc_all[3][0][q], acc_all[3][1][q],
    };
    ink_kv_i8_pv_1blk(_mm512_load_ps(pw), vp, vs, acc8);
    acc_all[0][0][q]=acc8[0]; acc_all[0][1][q]=acc8[1]; acc_all[1][0][q]=acc8[2]; acc_all[1][1][q]=acc8[3];
    acc_all[2][0][q]=acc8[4]; acc_all[2][1][q]=acc8[5]; acc_all[3][0][q]=acc8[6]; acc_all[3][1][q]=acc8[7];
  }
}

static void ink_attn_tile4_kvh(
    ink_engine_t* e, const ink_layer_t* L, int cache_idx,
    const ink_slot_t* sl, const float* wr_pre, const float* sink_pre,
    int m0, int pos0, int kvh, float attn_scale, float* sc_base
) {
  int h_base = kvh * INK_GQA;
  float* sc_q[12];
  for (int q = 0; q < 12; ++q) sc_q[q] = sc_base + (size_t)q * (size_t)e->max_seq;

  float sink_q[12];
  float rh_q[12][INK_D_REL] __attribute__((aligned(64)));
  uint32_t q_u8[12][32] __attribute__((aligned(64)));
  float q_sc_attn[12];
  int j_s[4], kv_l[4], b_s[4], b_e[4];
  for (int dm = 0; dm < 4; ++dm) {
    int m = m0 + dm;
    int pos = pos0 + dm;
    float tau = 1.0f;
    if (!L->is_local) {
      float ratio = (float)(pos + 1) / INK_LOG_N_FLOOR;
      if (ratio > 1.0f) tau = 1.0f + INK_LOG_ALPHA * logf(ratio);
    }
    const uint16_t* qin_b = e->q_in_bf16 + (size_t)m * INK_H;
    for (int g = 0; g < 3; ++g) {
      int h = h_base + g;
      int q = g * 4 + dm;
      sink_q[q] = sink_pre ? sink_pre[(size_t)m * INK_N_HEADS + h]
                           : vec_dot_bf16(qin_b, L->sink_proj_bf16 + (size_t)h * INK_H, INK_H);
      if (wr_pre) memcpy(rh_q[q], wr_pre + (size_t)m * (INK_N_HEADS * INK_D_REL) + h * INK_D_REL, INK_D_REL * sizeof(float));
      else        bf16_gemv_4row_range(qin_b, L->wr_du_bf16 + (size_t)(h * INK_D_REL) * INK_H, rh_q[q], 0, INK_D_REL, INK_H);
      const float* rsc = L->rel_l2_scale + h * INK_D_REL;
      float rss = 0.0f;
      for (int r = 0; r < INK_D_REL; ++r) { rh_q[q][r] *= rsc[r]; rss += rh_q[q][r] * rh_q[q][r]; }
      float rfac = INK_REL_CLIP / (sqrtf(rss) + 1e-6f);
      if (rfac > 1.0f) rfac = 1.0f;
      rfac *= tau;
      for (int r = 0; r < INK_D_REL; ++r) rh_q[q][r] *= rfac;
      float qs;
      ink_kv_i8_quant_q(e->sc_Q + (size_t)m * INK_Q_DIM + h * INK_HEAD_DIM, q_u8[q], &qs);
      q_sc_attn[q] = qs * attn_scale;
    }
    j_s[dm]  = L->is_local ? ((pos + 1 > INK_SWA_WIN) ? (pos + 1 - INK_SWA_WIN) : 0) : 0;
    kv_l[dm] = pos - j_s[dm] + 1;
    b_s[dm]  = j_s[dm] >> 4;
    b_e[dm]  = pos >> 4;
  }

  float rbias[12][INK_REL_EXTENT] __attribute__((aligned(64)));
  int rel_lim = kv_l[3] < INK_REL_EXTENT ? kv_l[3] : INK_REL_EXTENT;
  int n_db = (rel_lim + 15) >> 4;
  if (n_db > INK_REL_EXTENT / 16) n_db = INK_REL_EXTENT / 16;
  for (int db = 0; db < n_db; ++db) {
    const float* rp_blk = L->rel_proj_pack + (size_t)db * (INK_D_REL * 16);
    __m512 rp = _mm512_load_ps(rp_blk);
    __m512 a[12];
    for (int q = 0; q < 12; ++q) a[q] = _mm512_mul_ps(_mm512_set1_ps(rh_q[q][0]), rp);
    for (int r = 1; r < INK_D_REL; ++r) {
      rp = _mm512_load_ps(rp_blk + r * 16);
      for (int q = 0; q < 12; ++q) a[q] = _mm512_fmadd_ps(_mm512_set1_ps(rh_q[q][r]), rp, a[q]);
    }
    int d = db * 16;
    for (int q = 0; q < 12; ++q) _mm512_store_ps(rbias[q] + d, a[q]);
  }

  int b_full_start = (j_s[3] + 15) >> 4;
  int b_full_end   = (pos0 >> 4) - 1;
  float mx[12];
  __m512 vmax_q[12];
  for (int q = 0; q < 12; ++q) { mx[q] = sink_q[q]; vmax_q[q] = _mm512_set1_ps(sink_q[q]); }

  if (b_full_start > b_full_end) {
    for (int dm = 0; dm < 4; ++dm)
      for (int bi = b_s[dm]; bi <= b_e[dm]; ++bi)
        ink_attn_p1_i8_partial_blk(e, cache_idx, sl, kvh, bi, pos0 + dm, j_s[dm], b_s[dm], b_e[dm], q_u8, q_sc_attn, rbias, sc_q, mx, dm);
  } else {
    for (int dm = 0; dm < 4; ++dm)
      for (int bi = b_s[dm]; bi < b_full_start; ++bi)
        ink_attn_p1_i8_partial_blk(e, cache_idx, sl, kvh, bi, pos0 + dm, j_s[dm], b_s[dm], b_e[dm], q_u8, q_sc_attn, rbias, sc_q, mx, dm);

    for (int bi = b_full_start; bi <= b_full_end; ++bi) {
      int pb = sl->block_table[bi];
      size_t idx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
      int j_base = bi * INK_KV_BLK;
      int oi_dm[4] = { j_base - j_s[0], j_base - j_s[1], j_base - j_s[2], j_base - j_s[3] };
      ink_p1_i8_12x16_fullblk(e->kv_k_i8_pool + idx * 512, e->kv_k_scale_pool + idx * 16, e->kv_k_bias_pool + idx * 16,
                              q_u8, q_sc_attn, pos0, j_base, oi_dm, rbias, sc_q, vmax_q);
    }

    for (int dm = 0; dm < 4; ++dm)
      for (int bi = b_full_end + 1; bi <= b_e[dm]; ++bi)
        ink_attn_p1_i8_partial_blk(e, cache_idx, sl, kvh, bi, pos0 + dm, j_s[dm], b_s[dm], b_e[dm], q_u8, q_sc_attn, rbias, sc_q, mx, dm);
  }
  for (int q = 0; q < 12; ++q) {
    float vm = _mm512_reduce_max_ps(vmax_q[q]);
    if (vm > mx[q]) mx[q] = vm;
  }

  // Pass 2: Vectorized Softmax in-place in sc_q (ZERO BF16 prob conversion!)
  float sum_p[12];
  for (int g = 0; g < 3; ++g) {
    for (int dm = 0; dm < 4; ++dm) {
      int q = g * 4 + dm;
      int kv_len = kv_l[dm];
      float sp = expf(sink_q[q] - mx[q]);
      __m512 vmax = _mm512_set1_ps(mx[q]);
      __m512 vsum = _mm512_setzero_ps();
      float* sg = sc_q[q];
      int idx = 0;
      for (; idx + 16 <= kv_len; idx += 16) {
        __m512 p16 = ink_fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(sg + idx), vmax));
        _mm512_storeu_ps(sg + idx, p16);
        vsum = _mm512_add_ps(vsum, p16);
      }
      sp += _mm512_reduce_add_ps(vsum);
      for (; idx < kv_len; ++idx) {
        float p = expf(sg[idx] - mx[q]);
        sg[idx] = p;
        sp += p;
      }
      sum_p[q] = sp;
    }
  }

  // Pass 3: Strictly Chronological 12Q x 16K Unsigned*Signed INT8 VNNI P.V!
  __m512 acc_all[4][2][12];
  for (int d2 = 0; d2 < 4; ++d2)
    for (int q = 0; q < 12; ++q) { acc_all[d2][0][q] = _mm512_setzero_ps(); acc_all[d2][1][q] = _mm512_setzero_ps(); }

  if (b_full_start > b_full_end) {
    for (int dm = 0; dm < 4; ++dm)
      for (int bi = b_s[dm]; bi <= b_e[dm]; ++bi)
        ink_attn_p3_i8_partial_blk(e, cache_idx, sl, kvh, bi, pos0 + dm, j_s[dm], b_s[dm], b_e[dm], sc_q, acc_all, dm);
  } else {
    for (int dm = 0; dm < 4; ++dm)
      for (int bi = b_s[dm]; bi < b_full_start; ++bi)
        ink_attn_p3_i8_partial_blk(e, cache_idx, sl, kvh, bi, pos0 + dm, j_s[dm], b_s[dm], b_e[dm], sc_q, acc_all, dm);

    for (int bi = b_full_start; bi <= b_full_end; ++bi) {
      int pb = sl->block_table[bi];
      size_t idx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
      const uint32_t* vp = e->kv_v_i8_pool + idx * 512;
      const float* vs    = e->kv_v_scale_pool + idx * 16;
      int key0 = bi * INK_KV_BLK;
      uint32_t wq[12][4];
      float wsc[12];
      int any_nz = 0;
      for (int q = 0; q < 12; ++q) {
        int dm = q & 3;
        any_nz |= ink_kv_i8_quant_pw(_mm512_loadu_ps(sc_q[q] + (key0 - j_s[dm])), vs, wq[q], &wsc[q]);
      }
      if (any_nz) {
        for (int d2 = 0; d2 < 4; ++d2)
          ink_p3_i8_12x2_blk(vp, wq, wsc, d2 * 2, d2 * 2 + 1, acc_all[d2][0], acc_all[d2][1]);
      }
    }

    for (int dm = 0; dm < 4; ++dm)
      for (int bi = b_full_end + 1; bi <= b_e[dm]; ++bi)
        ink_attn_p3_i8_partial_blk(e, cache_idx, sl, kvh, bi, pos0 + dm, j_s[dm], b_s[dm], b_e[dm], sc_q, acc_all, dm);
  }

  for (int g = 0; g < 3; ++g) {
    int h = h_base + g;
    for (int dm = 0; dm < 4; ++dm) {
      int q = g * 4 + dm;
      int m = m0 + dm;
      __m512 vinv = _mm512_set1_ps(1.0f / sum_p[q]);
      float* dst_h = e->sc_aout + (size_t)m * INK_Q_DIM + h * INK_HEAD_DIM;
      const float* gh = e->sc_gate + (size_t)m * INK_Q_DIM + h * INK_HEAD_DIM;
      for (int d2 = 0; d2 < 4; ++d2) {
        int i0 = d2 * 2, i1 = d2 * 2 + 1;
        __m512 sg0 = ink_fast_sigmoid_avx512(_mm512_loadu_ps(gh + i0 * 16));
        __m512 sg1 = ink_fast_sigmoid_avx512(_mm512_loadu_ps(gh + i1 * 16));
        _mm512_storeu_ps(dst_h + i0 * 16, _mm512_mul_ps(_mm512_mul_ps(acc_all[d2][0][q], vinv), sg0));
        _mm512_storeu_ps(dst_h + i1 * 16, _mm512_mul_ps(_mm512_mul_ps(acc_all[d2][1][q], vinv), sg1));
      }
    }
  }
}

typedef struct { int ex, off, cnt; } ink_small_ex_t;

static void ink_run_layer_ex(
    ink_engine_t* e, int l, int cache_idx, int M,
    const int* tok_slots, const int* tok_pos, int is_batch, int record_spec_hist,
    const float* h_in, const uint16_t* normed_h_in,
    const uint16_t* const* normed_block_states, int nb,
    const uint16_t* const* normed_prev_blocks, int n_prev_b, const uint16_t* normed_prev_h,
    int is_loop_msg,
    float* h_out
) {
  const ink_layer_t* L = &e->layers[l];
  int is_boundary = (l % INK_BLOCK_SZ == 0) ? 1 : 0;

  double t_m0 = ink_now_s();
  float* msg_q = e->msg_buf + 0 * (size_t)M * INK_H;
  float* msg_k = e->msg_buf + 1 * (size_t)M * INK_H;
  float* msg_v = e->msg_buf + 2 * (size_t)M * INK_H;
  float* msg_m = e->msg_buf + 3 * (size_t)M * INK_H;
  if (is_loop_msg) {
    float* mouts[4] = {msg_q, msg_k, msg_v, msg_m};
    ink_block_attn_res_pn_bf16(normed_prev_blocks, n_prev_b, NULL, normed_prev_h,
                               e->msg_queries_bf16 + (size_t)(l - INK_LOOP_START) * 4 * INK_H, 4, M, mouts);
  }

  const float* q_in_ptr = e->sc_q_in;
  const float* k_in_ptr = e->sc_k_in;
  const float* v_in_ptr = e->sc_v_in;
  if (L->is_local) {
    const float* tmp_a0;
    if (l == 0) {
      tmp_a0 = h_in;
    } else {
      float* outs[1] = {e->sc_min};
      ink_block_attn_res_pn_bf16(normed_block_states, nb, normed_h_in ? NULL : h_in, normed_h_in, L->attn_res_q_bf16, 1, M, outs);
      tmp_a0 = e->sc_min;
    }
    if (is_loop_msg) {
      if (M <= 8) {
        ink_message_gate_qkv_small(L, M, tmp_a0, tmp_a0, tmp_a0, msg_q, msg_k, msg_v, e->sc_q_in, e->sc_k_in, e->sc_v_in);
      } else {
        ink_message_gate_qkv_local_normed(L, tmp_a0, msg_q, msg_k, msg_v, e->sc_q_in, e->sc_k_in, e->sc_v_in, M);
      }
    } else {
      #pragma omp parallel for schedule(static) if(M >= 8)
      for (int m = 0; m < M; ++m) rmsnorm_weighted(tmp_a0 + (size_t)m * INK_H, L->attn_norm, e->sc_q_in + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
      k_in_ptr = e->sc_q_in;
      v_in_ptr = e->sc_q_in;
    }
  } else {
    float* outs[3] = {e->sc_q_in, e->sc_k_in, e->sc_v_in};
    ink_block_attn_res_pn_bf16(normed_block_states, nb, normed_h_in ? NULL : h_in, normed_h_in, L->attn_res_q_bf16, 3, M, outs);
    if (is_loop_msg) {
      if (M <= 8) {
        float q_save[8 * INK_H], k_save[8 * INK_H], v_save[8 * INK_H];
        memcpy(q_save, e->sc_q_in, (size_t)M * INK_H * sizeof(float));
        memcpy(k_save, e->sc_k_in, (size_t)M * INK_H * sizeof(float));
        memcpy(v_save, e->sc_v_in, (size_t)M * INK_H * sizeof(float));
        ink_message_gate_qkv_small(L, M, q_save, k_save, v_save, msg_q, msg_k, msg_v, e->sc_q_in, e->sc_k_in, e->sc_v_in);
      } else {
        ink_message_gate_normed(&L->ctrl_q, e->sc_q_in, msg_q, L->q_input_norm, e->sc_q_in, M);
        ink_message_gate_normed(&L->ctrl_k, e->sc_k_in, msg_k, L->k_input_norm, e->sc_k_in, M);
        ink_message_gate_normed(&L->ctrl_v, e->sc_v_in, msg_v, L->v_input_norm, e->sc_v_in, M);
      }
    } else {
      #pragma omp parallel for schedule(static) if(M >= 8)
      for (int m = 0; m < M; ++m) {
        rmsnorm_weighted(e->sc_q_in + (size_t)m * INK_H, L->q_input_norm, e->sc_q_in + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
        rmsnorm_weighted(e->sc_k_in + (size_t)m * INK_H, L->k_input_norm, e->sc_k_in + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
        rmsnorm_weighted(e->sc_v_in + (size_t)m * INK_H, L->v_input_norm, e->sc_v_in + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
      }
    }
  }
  e->t_misc += ink_now_s() - t_m0;

  double t_d0 = ink_now_s();
  ink_dense_qkvg_fused(e, L, q_in_ptr, k_in_ptr, v_in_ptr, M, e->sc_Q, e->sc_gate, e->sc_K, e->sc_V);
  e->t_dense += ink_now_s() - t_d0;

  // ShortConv K/V: Parallel AVX-512 over channels for Prefill (M >= 8) / Multi-Slot Prefill, per-token for Batch/Spec!
  double t_at = ink_now_s();
  if (is_batch) {
    #pragma omp parallel for schedule(static) if(M >= 2)
    for (int m = 0; m < M; ++m) {
      float* cs = e->slots[tok_slots[m]].conv_state;
      if (L->is_local) {
        ink_static_sconv_1(e->sc_K + (size_t)m * INK_KV_DIM, INK_KV_DIM, L->k_sconv_w_t, slot_conv_k(cs, cache_idx));
        ink_static_sconv_1(e->sc_V + (size_t)m * INK_KV_DIM, INK_KV_DIM, L->v_sconv_w_t, slot_conv_v(cs, cache_idx));
      } else {
        ink_dynamic_sconv_1(e->sc_K + (size_t)m * INK_KV_DIM, e->sc_k_in + (size_t)m * INK_H, L->k_sconv_static, L->k_sconv_proj, slot_conv_k(cs, cache_idx));
        ink_dynamic_sconv_1(e->sc_V + (size_t)m * INK_KV_DIM, e->sc_v_in + (size_t)m * INK_H, L->v_sconv_static, L->v_sconv_proj, slot_conv_v(cs, cache_idx));
      }
    }
  } else if (e->n_segs_cur > 1) {
    for (int si = 0; si < e->n_segs_cur; ++si) {
      int m0 = e->seg_m0_cur[si], slen = e->seg_len_cur[si];
      float* cs = e->slots[e->seg_slot_cur[si]].conv_state;
      float* ck = slot_conv_k(cs, cache_idx);
      float* cv = slot_conv_v(cs, cache_idx);
      int n_sn = e->seg_n_snaps_cur[si];
      float* sk_arr[INK_MAX_SNAPS]; float* sv_arr[INK_MAX_SNAPS];
      for (int sn = 0; sn < n_sn; ++sn) {
        sk_arr[sn] = slot_conv_k(e->seg_snap_dst_cur[si][sn], cache_idx);
        sv_arr[sn] = slot_conv_v(e->seg_snap_dst_cur[si][sn], cache_idx);
      }
      if (slen >= 8) {
        if (L->is_local) {
          ink_static_sconv_seq(e->sc_K + (size_t)m0 * INK_KV_DIM, slen, INK_KV_DIM, L->k_sconv_w_t, ck, n_sn, e->seg_snap_m_cur[si], sk_arr);
          ink_static_sconv_seq(e->sc_V + (size_t)m0 * INK_KV_DIM, slen, INK_KV_DIM, L->v_sconv_w_t, cv, n_sn, e->seg_snap_m_cur[si], sv_arr);
        } else {
          ink_dynamic_sconv_seq(e, e->sc_K + (size_t)m0 * INK_KV_DIM, e->sc_k_in + (size_t)m0 * INK_H, slen, L->k_sconv_static, L->k_sconv_proj, ck, n_sn, e->seg_snap_m_cur[si], sk_arr);
          ink_dynamic_sconv_seq(e, e->sc_V + (size_t)m0 * INK_KV_DIM, e->sc_v_in + (size_t)m0 * INK_H, slen, L->v_sconv_static, L->v_sconv_proj, cv, n_sn, e->seg_snap_m_cur[si], sv_arr);
        }
      } else {
        int next_sn = 0;
        for (int dm = 0; dm < slen; ++dm) {
          int m = m0 + dm;
          if (L->is_local) {
            ink_static_sconv_1(e->sc_K + (size_t)m * INK_KV_DIM, INK_KV_DIM, L->k_sconv_w_t, ck);
            ink_static_sconv_1(e->sc_V + (size_t)m * INK_KV_DIM, INK_KV_DIM, L->v_sconv_w_t, cv);
          } else {
            ink_dynamic_sconv_1(e->sc_K + (size_t)m * INK_KV_DIM, e->sc_k_in + (size_t)m * INK_H, L->k_sconv_static, L->k_sconv_proj, ck);
            ink_dynamic_sconv_1(e->sc_V + (size_t)m * INK_KV_DIM, e->sc_v_in + (size_t)m * INK_H, L->v_sconv_static, L->v_sconv_proj, cv);
          }
          while (next_sn < n_sn && dm == e->seg_snap_m_cur[si][next_sn]) {
            memcpy(sk_arr[next_sn], ck, 3 * INK_KV_DIM * sizeof(float));
            memcpy(sv_arr[next_sn], cv, 3 * INK_KV_DIM * sizeof(float));
            next_sn++;
          }
        }
      }
    }
  } else {
    float* cs = e->slots[tok_slots[0]].conv_state;
    float* ck = slot_conv_k(cs, cache_idx);
    float* cv = slot_conv_v(cs, cache_idx);
    int n_sn = e->n_snaps_cur;
    float* sk_arr[INK_MAX_SNAPS]; float* sv_arr[INK_MAX_SNAPS];
    for (int si = 0; si < n_sn; ++si) {
      sk_arr[si] = slot_conv_k(e->snap_conv_dst[si], cache_idx);
      sv_arr[si] = slot_conv_v(e->snap_conv_dst[si], cache_idx);
    }
    if (M >= 8 && !record_spec_hist) {
      if (L->is_local) {
        ink_static_sconv_seq(e->sc_K, M, INK_KV_DIM, L->k_sconv_w_t, ck, n_sn, e->snap_m_cur, sk_arr);
        ink_static_sconv_seq(e->sc_V, M, INK_KV_DIM, L->v_sconv_w_t, cv, n_sn, e->snap_m_cur, sv_arr);
      } else {
        ink_dynamic_sconv_seq(e, e->sc_K, e->sc_k_in, M, L->k_sconv_static, L->k_sconv_proj, ck, n_sn, e->snap_m_cur, sk_arr);
        ink_dynamic_sconv_seq(e, e->sc_V, e->sc_v_in, M, L->v_sconv_static, L->v_sconv_proj, cv, n_sn, e->snap_m_cur, sv_arr);
      }
    } else if (record_spec_hist && M >= 4 && M <= INK_MAX_SNAPS) {
      int spec_ms[INK_MAX_SNAPS];
      float* sk_sp[INK_MAX_SNAPS]; float* sv_sp[INK_MAX_SNAPS];
      for (int m = 0; m < M; ++m) {
        spec_ms[m] = m;
        sk_sp[m] = slot_conv_k(e->spec_conv_hist[m], cache_idx);
        sv_sp[m] = slot_conv_v(e->spec_conv_hist[m], cache_idx);
      }
      if (L->is_local) {
        ink_static_sconv_seq(e->sc_K, M, INK_KV_DIM, L->k_sconv_w_t, ck, M, spec_ms, sk_sp);
        ink_static_sconv_seq(e->sc_V, M, INK_KV_DIM, L->v_sconv_w_t, cv, M, spec_ms, sv_sp);
      } else {
        ink_dynamic_sconv_seq(e, e->sc_K, e->sc_k_in, M, L->k_sconv_static, L->k_sconv_proj, ck, M, spec_ms, sk_sp);
        ink_dynamic_sconv_seq(e, e->sc_V, e->sc_v_in, M, L->v_sconv_static, L->v_sconv_proj, cv, M, spec_ms, sv_sp);
      }
    } else {
      int next_si = 0;
      for (int m = 0; m < M; ++m) {
        if (L->is_local) {
          ink_static_sconv_1(e->sc_K + (size_t)m * INK_KV_DIM, INK_KV_DIM, L->k_sconv_w_t, ck);
          ink_static_sconv_1(e->sc_V + (size_t)m * INK_KV_DIM, INK_KV_DIM, L->v_sconv_w_t, cv);
        } else {
          ink_dynamic_sconv_1(e->sc_K + (size_t)m * INK_KV_DIM, e->sc_k_in + (size_t)m * INK_H, L->k_sconv_static, L->k_sconv_proj, ck);
          ink_dynamic_sconv_1(e->sc_V + (size_t)m * INK_KV_DIM, e->sc_v_in + (size_t)m * INK_H, L->v_sconv_static, L->v_sconv_proj, cv);
        }
        if (record_spec_hist) {
          memcpy(slot_conv_k(e->spec_conv_hist[m], cache_idx), ck, 3 * INK_KV_DIM * sizeof(float));
          memcpy(slot_conv_v(e->spec_conv_hist[m], cache_idx), cv, 3 * INK_KV_DIM * sizeof(float));
        }
        while (next_si < n_sn && m == e->snap_m_cur[next_si]) {
          memcpy(sk_arr[next_si], ck, 3 * INK_KV_DIM * sizeof(float));
          memcpy(sv_arr[next_si], cv, 3 * INK_KV_DIM * sizeof(float));
          next_si++;
        }
      }
    }
  }

  // Vectorized AVX-512 Prep Q + Write Paged Symmetric INT8 K & V!
  #pragma omp parallel for schedule(static) if(M >= 4)
  for (int m = 0; m < M; ++m) {
    f32_to_bf16_vec(e->sc_q_in + (size_t)m * INK_H, e->q_in_bf16 + (size_t)m * INK_H, INK_H);
    int pos = tok_pos[m];
    const ink_slot_t* sl = &e->slots[tok_slots[m]];
    float tau = 1.0f;
    if (!L->is_local) {
      float ratio = (float)(pos + 1) / INK_LOG_N_FLOOR;
      if (ratio > 1.0f) tau = 1.0f + INK_LOG_ALPHA * logf(ratio);
    }
    float* qm = e->sc_Q + (size_t)m * INK_Q_DIM;
    for (int h = 0; h < INK_N_HEADS; ++h) {
      float* qh = qm + h * INK_HEAD_DIM;
      const float* sc = L->q_l2_scale + h * INK_HEAD_DIM;
      __m512 qv[8], vss = _mm512_setzero_ps();
      for (int i = 0; i < 8; ++i) {
        qv[i] = _mm512_mul_ps(_mm512_loadu_ps(qh + i * 16), _mm512_loadu_ps(sc + i * 16));
        vss = _mm512_fmadd_ps(qv[i], qv[i], vss);
      }
      float fac = INK_QK_CLIP / (sqrtf(_mm512_reduce_add_ps(vss)) + 1e-6f);
      if (fac > 1.0f) fac = 1.0f;
      __m512 vfac = _mm512_set1_ps(fac * tau);
      for (int i = 0; i < 8; ++i)
        _mm512_storeu_ps(qh + i * 16, _mm512_mul_ps(qv[i], vfac));
    }
    ink_kv_i8_write_k_token(e, cache_idx, sl, pos, e->sc_K + (size_t)m * INK_KV_DIM);
    if (is_batch) {
      ink_kv_i8_write_v_single(e, cache_idx, sl, pos, e->sc_V + (size_t)m * INK_KV_DIM);
    }
  }
  // Race-free 4-token SIMD quad V write for contiguous slot prefill/spec/multi-slot!
  if (!is_batch) {
    if (e->n_segs_cur > 1) {
      for (int si = 0; si < e->n_segs_cur; ++si) {
        int m0 = e->seg_m0_cur[si], slen = e->seg_len_cur[si];
        const ink_slot_t* sl = &e->slots[e->seg_slot_cur[si]];
        int dm_start = 0;
        while (dm_start < slen && (tok_pos[m0 + dm_start] & 3) != 0) {
          ink_kv_i8_write_v_single(e, cache_idx, sl, tok_pos[m0 + dm_start], e->sc_V + (size_t)(m0 + dm_start) * INK_KV_DIM);
          dm_start++;
        }
        int n_quads = (slen - dm_start) >> 2;
        #pragma omp parallel for schedule(static) if(n_quads >= 4)
        for (int qi = 0; qi < n_quads; ++qi) {
          int m = m0 + dm_start + qi * 4;
          ink_kv_i8_write_v_quad(e, cache_idx, sl, tok_pos[m],
                                 e->sc_V + (size_t)(m + 0) * INK_KV_DIM, e->sc_V + (size_t)(m + 1) * INK_KV_DIM,
                                 e->sc_V + (size_t)(m + 2) * INK_KV_DIM, e->sc_V + (size_t)(m + 3) * INK_KV_DIM);
        }
        for (int dm = dm_start + n_quads * 4; dm < slen; ++dm)
          ink_kv_i8_write_v_single(e, cache_idx, sl, tok_pos[m0 + dm], e->sc_V + (size_t)(m0 + dm) * INK_KV_DIM);
      }
    } else {
      const ink_slot_t* sl = &e->slots[tok_slots[0]];
      int m_start = 0;
      while (m_start < M && (tok_pos[m_start] & 3) != 0) {
        ink_kv_i8_write_v_single(e, cache_idx, sl, tok_pos[m_start], e->sc_V + (size_t)m_start * INK_KV_DIM);
        m_start++;
      }
      int n_quads = (M - m_start) >> 2;
      #pragma omp parallel for schedule(static) if(n_quads >= 4)
      for (int qi = 0; qi < n_quads; ++qi) {
        int m = m_start + qi * 4;
        ink_kv_i8_write_v_quad(e, cache_idx, sl, tok_pos[m],
                               e->sc_V + (size_t)(m + 0) * INK_KV_DIM, e->sc_V + (size_t)(m + 1) * INK_KV_DIM,
                               e->sc_V + (size_t)(m + 2) * INK_KV_DIM, e->sc_V + (size_t)(m + 3) * INK_KV_DIM);
      }
      for (int m = m_start + n_quads * 4; m < M; ++m)
        ink_kv_i8_write_v_single(e, cache_idx, sl, tok_pos[m], e->sc_V + (size_t)m * INK_KV_DIM);
    }
  }

  float* wr_pre = NULL;
  float* sink_pre = NULL;
  if (M >= 4) {
    wr_pre   = (float*)e->ex_gu;
    sink_pre = (float*)e->ex_out;
    bf16_gemm_4x4(e->q_in_bf16, L->wr_du_bf16,     wr_pre,   M, INK_N_HEADS * INK_D_REL, INK_H, INK_N_HEADS * INK_D_REL);
    bf16_gemm_4x4(e->q_in_bf16, L->sink_proj_bf16, sink_pre, M, INK_N_HEADS,             INK_H, INK_N_HEADS);
  }

  // Wave 6B-3 Ultra-Fast Paged INT8 KV Attention (AVX-512 VNNI vpdpbusd):
  //  - Contiguous Prefill (!is_batch && M>=8): 12Q x 16K vpdpbusd Pass 1 + 12Q x 16K unsigned*signed vpdpbusd Pass 3!
  //  - Remainder / Continuous Batch (M>=2): 3-GQA x 16K vpdpbusd Pass 1 + 3-GQA x 16K vpdpbusd Pass 3!
  //  - M==1 Decode: 24-head 16K vpdpbusd Pass 1 + Pass 3!
  const float attn_scale = 1.0f / sqrtf((float)INK_HEAD_DIM);
  const __m512i vrev16 = _mm512_load_si512((const void*)INK_REV16);
  if (M >= 2) {
    int tile_slot[INK_MAX_CHUNK / 4], tile_m0[INK_MAX_CHUNK / 4], n_tiles = 0;
    int rem_m[32], n_rem = 0;
    if (e->n_segs_cur > 1) {
      for (int si = 0; si < e->n_segs_cur; ++si) {
        int m0s = e->seg_m0_cur[si], slen = e->seg_len_cur[si];
        int n4 = slen / 4;
        for (int t = 0; t < n4; ++t) { tile_slot[n_tiles] = e->seg_slot_cur[si]; tile_m0[n_tiles] = m0s + t * 4; n_tiles++; }
        for (int m = m0s + n4 * 4; m < m0s + slen; ++m) rem_m[n_rem++] = m;
      }
    } else {
      int n_m4 = (!is_batch && M >= 8) ? (M / 4) : 0;
      for (int t = 0; t < n_m4; ++t) { tile_slot[n_tiles] = tok_slots[0]; tile_m0[n_tiles] = t * 4; n_tiles++; }
      for (int m = n_m4 * 4; m < M; ++m) rem_m[n_rem++] = m;
    }
    #pragma omp parallel
    {
      int tid = omp_get_thread_num();
      float* sc_base = e->thr_scores + (size_t)tid * 12 * (size_t)e->max_seq;

      if (n_tiles > 0) {
        #pragma omp for collapse(2) schedule(dynamic, 1) nowait
        for (int t_rev = 0; t_rev < n_tiles; ++t_rev) {
          for (int kvh = 0; kvh < INK_N_KV; ++kvh) {
            int ti = n_tiles - 1 - t_rev;
            int m0 = tile_m0[ti];
            ink_attn_tile4_kvh(e, L, cache_idx, &e->slots[tile_slot[ti]], wr_pre, sink_pre,
                               m0, tok_pos[m0], kvh, attn_scale, sc_base);
          }
        }
      }

      if (n_rem > 0) {
        float* sc0 = sc_base;
        float* sc1 = sc_base + (size_t)e->max_seq;
        float* sc2 = sc_base + (size_t)2 * (size_t)e->max_seq;

        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (int r_rev = 0; r_rev < n_rem; ++r_rev) {
          for (int kvh = 0; kvh < INK_N_KV; ++kvh) {
            int m = rem_m[n_rem - 1 - r_rev];
            int pos = tok_pos[m];
            const ink_slot_t* sl = &e->slots[tok_slots[m]];
            float tau = 1.0f;
            if (!L->is_local) {
              float ratio = (float)(pos + 1) / INK_LOG_N_FLOOR;
              if (ratio > 1.0f) tau = 1.0f + INK_LOG_ALPHA * logf(ratio);
            }
            const uint16_t* qin_b = e->q_in_bf16 + (size_t)m * INK_H;
            int h_base = kvh * INK_GQA;
            float sink_g[3];
            float rh[3][INK_D_REL] __attribute__((aligned(64)));
            uint32_t q_u8[3][32] __attribute__((aligned(64)));
            float q_sc[3];
            for (int g = 0; g < 3; ++g) {
              int h = h_base + g;
              sink_g[g] = sink_pre ? sink_pre[(size_t)m * INK_N_HEADS + h]
                                   : vec_dot_bf16(qin_b, L->sink_proj_bf16 + (size_t)h * INK_H, INK_H);
              if (wr_pre) memcpy(rh[g], wr_pre + (size_t)m * (INK_N_HEADS * INK_D_REL) + h * INK_D_REL, INK_D_REL * sizeof(float));
              else        bf16_gemv_4row_range(qin_b, L->wr_du_bf16 + (size_t)(h * INK_D_REL) * INK_H, rh[g], 0, INK_D_REL, INK_H);
              const float* rsc = L->rel_l2_scale + h * INK_D_REL;
              float rss = 0.0f;
              for (int r = 0; r < INK_D_REL; ++r) { rh[g][r] *= rsc[r]; rss += rh[g][r] * rh[g][r]; }
              float rfac = INK_REL_CLIP / (sqrtf(rss) + 1e-6f);
              if (rfac > 1.0f) rfac = 1.0f;
              rfac *= tau;
              for (int r = 0; r < INK_D_REL; ++r) rh[g][r] *= rfac;
              float qs;
              ink_kv_i8_quant_q(e->sc_Q + (size_t)m * INK_Q_DIM + h * INK_HEAD_DIM, q_u8[g], &qs);
              q_sc[g] = qs * attn_scale;
            }

            int j_start = L->is_local ? ((pos + 1 > INK_SWA_WIN) ? (pos + 1 - INK_SWA_WIN) : 0) : 0;
            int kv_len = pos - j_start + 1;
            int rel_lim = kv_len < INK_REL_EXTENT ? kv_len : INK_REL_EXTENT;
            float rbias0[INK_REL_EXTENT] __attribute__((aligned(64)));
            float rbias1[INK_REL_EXTENT] __attribute__((aligned(64)));
            float rbias2[INK_REL_EXTENT] __attribute__((aligned(64)));
            int n_db = (rel_lim + 15) >> 4;
            if (n_db > INK_REL_EXTENT / 16) n_db = INK_REL_EXTENT / 16;
            for (int db = 0; db < n_db; ++db) {
              const float* rp_blk = L->rel_proj_pack + (size_t)db * (INK_D_REL * 16);
              __m512 rp = _mm512_load_ps(rp_blk);
              __m512 a0 = _mm512_mul_ps(_mm512_set1_ps(rh[0][0]), rp);
              __m512 a1 = _mm512_mul_ps(_mm512_set1_ps(rh[1][0]), rp);
              __m512 a2 = _mm512_mul_ps(_mm512_set1_ps(rh[2][0]), rp);
              for (int r = 1; r < INK_D_REL; ++r) {
                rp = _mm512_load_ps(rp_blk + r * 16);
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(rh[0][r]), rp, a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(rh[1][r]), rp, a1);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(rh[2][r]), rp, a2);
              }
              int d = db * 16;
              _mm512_store_ps(rbias0 + d, a0);
              _mm512_store_ps(rbias1 + d, a1);
              _mm512_store_ps(rbias2 + d, a2);
            }

            int b_start = j_start >> 4;
            int b_end   = pos >> 4;
            __m512 vmax0 = _mm512_set1_ps(sink_g[0]);
            __m512 vmax1 = _mm512_set1_ps(sink_g[1]);
            __m512 vmax2 = _mm512_set1_ps(sink_g[2]);
            float mx0 = sink_g[0], mx1 = sink_g[1], mx2 = sink_g[2];
            int out_i = 0;
            for (int bi = b_start; bi <= b_end; ++bi) {
              int pb = sl->block_table[bi];
              size_t idx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
              const uint32_t* kp = e->kv_k_i8_pool + idx * 512;
              const float* ks    = e->kv_k_scale_pool + idx * 16;
              const int32_t* kb  = e->kv_k_bias_pool + idx * 16;
              __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(), a2 = _mm512_setzero_si512();
              for (int dq = 0; dq < 32; ++dq) {
                __m512i vk = _mm512_load_si512((const void*)(kp + dq * 16));
                a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int)q_u8[0][dq]), vk);
                a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32((int)q_u8[1][dq]), vk);
                a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32((int)q_u8[2][dq]), vk);
              }
              __m512i vkb = _mm512_load_si512((const void*)kb);
              __m512 vks  = _mm512_load_ps(ks);
              __m512 s0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a0, vkb)), _mm512_mul_ps(_mm512_set1_ps(q_sc[0]), vks));
              __m512 s1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a1, vkb)), _mm512_mul_ps(_mm512_set1_ps(q_sc[1]), vks));
              __m512 s2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a2, vkb)), _mm512_mul_ps(_mm512_set1_ps(q_sc[2]), vks));
              __asm__("" : "+v"(s0), "+v"(s1), "+v"(s2));
              int t0 = (bi == b_start) ? (j_start & 15) : 0;
              int t1 = (bi == b_end)   ? (pos & 15)     : 15;
              int j_base = bi * INK_KV_BLK;
              if (t0 == 0 && t1 == 15) {
                int d0 = pos - j_base, d15 = d0 - 15;
                if (d0 < INK_REL_EXTENT) {
                  s0 = _mm512_add_ps(s0, _mm512_permutexvar_ps(vrev16, _mm512_loadu_ps(rbias0 + d15)));
                  s1 = _mm512_add_ps(s1, _mm512_permutexvar_ps(vrev16, _mm512_loadu_ps(rbias1 + d15)));
                  s2 = _mm512_add_ps(s2, _mm512_permutexvar_ps(vrev16, _mm512_loadu_ps(rbias2 + d15)));
                } else if (d15 < INK_REL_EXTENT) {
                  float r0[16] __attribute__((aligned(64))), r1[16] __attribute__((aligned(64))), r2[16] __attribute__((aligned(64)));
                  for (int t = 0; t < 16; ++t) {
                    int d = d0 - t;
                    r0[t] = (d < INK_REL_EXTENT) ? rbias0[d] : 0.0f;
                    r1[t] = (d < INK_REL_EXTENT) ? rbias1[d] : 0.0f;
                    r2[t] = (d < INK_REL_EXTENT) ? rbias2[d] : 0.0f;
                  }
                  s0 = _mm512_add_ps(s0, _mm512_load_ps(r0));
                  s1 = _mm512_add_ps(s1, _mm512_load_ps(r1));
                  s2 = _mm512_add_ps(s2, _mm512_load_ps(r2));
                }
                _mm512_storeu_ps(sc0 + out_i, s0);
                _mm512_storeu_ps(sc1 + out_i, s1);
                _mm512_storeu_ps(sc2 + out_i, s2);
                vmax0 = _mm512_max_ps(vmax0, s0);
                vmax1 = _mm512_max_ps(vmax1, s1);
                vmax2 = _mm512_max_ps(vmax2, s2);
                out_i += 16;
              } else {
                float b0[16] __attribute__((aligned(64))), b1[16] __attribute__((aligned(64))), b2[16] __attribute__((aligned(64)));
                _mm512_store_ps(b0, s0); _mm512_store_ps(b1, s1); _mm512_store_ps(b2, s2);
                for (int t = t0; t <= t1; ++t) {
                  int dist = pos - (j_base + t);
                  float v0 = b0[t] + ((dist < INK_REL_EXTENT) ? rbias0[dist] : 0.0f);
                  float v1 = b1[t] + ((dist < INK_REL_EXTENT) ? rbias1[dist] : 0.0f);
                  float v2 = b2[t] + ((dist < INK_REL_EXTENT) ? rbias2[dist] : 0.0f);
                  sc0[out_i] = v0; sc1[out_i] = v1; sc2[out_i] = v2; out_i++;
                  if (v0 > mx0) mx0 = v0;
                  if (v1 > mx1) mx1 = v1;
                  if (v2 > mx2) mx2 = v2;
                }
              }
            }
            {
              float v;
              v = _mm512_reduce_max_ps(vmax0); if (v > mx0) mx0 = v;
              v = _mm512_reduce_max_ps(vmax1); if (v > mx1) mx1 = v;
              v = _mm512_reduce_max_ps(vmax2); if (v > mx2) mx2 = v;
            }

            float* sc_arr[3] = {sc0, sc1, sc2};
            float mx_arr[3]  = {mx0, mx1, mx2};
            float sum_p[3];
            for (int g = 0; g < 3; ++g) {
              float sp = expf(sink_g[g] - mx_arr[g]);
              __m512 vmax = _mm512_set1_ps(mx_arr[g]);
              __m512 vsum = _mm512_setzero_ps();
              float* sg = sc_arr[g];
              int idx = 0;
              for (; idx + 16 <= kv_len; idx += 16) {
                __m512 p16 = ink_fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(sg + idx), vmax));
                _mm512_storeu_ps(sg + idx, p16);
                vsum = _mm512_add_ps(vsum, p16);
              }
              sp += _mm512_reduce_add_ps(vsum);
              for (; idx < kv_len; ++idx) {
                float p = expf(sg[idx] - mx_arr[g]);
                sg[idx] = p;
                sp += p;
              }
              sum_p[g] = sp;
            }

            // Pass 3: 3-GQA Shared-V INT8 VNNI P.V!
            __m512 acc0[8], acc1[8], acc2[8];
            for (int i = 0; i < 8; ++i) { acc0[i] = _mm512_setzero_ps(); acc1[i] = _mm512_setzero_ps(); acc2[i] = _mm512_setzero_ps(); }
            out_i = 0;
            for (int bi = b_start; bi <= b_end; ++bi) {
              int pb = sl->block_table[bi];
              size_t idx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
              const uint32_t* vp = e->kv_v_i8_pool + idx * 512;
              const float* vs    = e->kv_v_scale_pool + idx * 16;
              int t0 = (bi == b_start) ? (j_start & 15) : 0;
              int t1 = (bi == b_end)   ? (pos & 15)     : 15;
              __m512 vw0, vw1, vw2;
              if (t0 == 0 && t1 == 15) {
                vw0 = _mm512_loadu_ps(sc0 + out_i);
                vw1 = _mm512_loadu_ps(sc1 + out_i);
                vw2 = _mm512_loadu_ps(sc2 + out_i);
                out_i += 16;
              } else {
                float p0[16] __attribute__((aligned(64))), p1[16] __attribute__((aligned(64))), p2[16] __attribute__((aligned(64)));
                memset(p0, 0, sizeof(p0)); memset(p1, 0, sizeof(p1)); memset(p2, 0, sizeof(p2));
                for (int t = t0; t <= t1; ++t) { p0[t] = sc0[out_i]; p1[t] = sc1[out_i]; p2[t] = sc2[out_i]; out_i++; }
                vw0 = _mm512_load_ps(p0); vw1 = _mm512_load_ps(p1); vw2 = _mm512_load_ps(p2);
              }
              uint32_t wq0[4], wq1[4], wq2[4];
              float ws0, ws1, ws2;
              int a_nz = ink_kv_i8_quant_pw(vw0, vs, wq0, &ws0)
                       | ink_kv_i8_quant_pw(vw1, vs, wq1, &ws1)
                       | ink_kv_i8_quant_pw(vw2, vs, wq2, &ws2);
              if (a_nz) {
                __m512i i0[8], i1[8], i2[8];
                for (int d = 0; d < 8; ++d) { i0[d] = _mm512_setzero_si512(); i1[d] = _mm512_setzero_si512(); i2[d] = _mm512_setzero_si512(); }
                for (int kq = 0; kq < 4; ++kq) {
                  __m512i b0 = _mm512_set1_epi32((int)wq0[kq]);
                  __m512i b1 = _mm512_set1_epi32((int)wq1[kq]);
                  __m512i b2 = _mm512_set1_epi32((int)wq2[kq]);
                  const uint32_t* vpk = vp + (size_t)kq * 8 * 16;
                  for (int d = 0; d < 8; ++d) {
                    __m512i vv = _mm512_load_si512((const void*)(vpk + d * 16));
                    i0[d] = _mm512_dpbusd_epi32(i0[d], b0, vv);
                    i1[d] = _mm512_dpbusd_epi32(i1[d], b1, vv);
                    i2[d] = _mm512_dpbusd_epi32(i2[d], b2, vv);
                  }
                }
                __m512 vws0 = _mm512_set1_ps(ws0), vws1 = _mm512_set1_ps(ws1), vws2 = _mm512_set1_ps(ws2);
                for (int d = 0; d < 8; ++d) {
                  acc0[d] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0[d]), vws0, acc0[d]);
                  acc1[d] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1[d]), vws1, acc1[d]);
                  acc2[d] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i2[d]), vws2, acc2[d]);
                }
              }
            }

            __m512* accs[3] = {acc0, acc1, acc2};
            for (int g = 0; g < 3; ++g) {
              int h = h_base + g;
              __m512 vinv = _mm512_set1_ps(1.0f / sum_p[g]);
              float* dst_h = e->sc_aout + (size_t)m * INK_Q_DIM + h * INK_HEAD_DIM;
              const float* gh = e->sc_gate + (size_t)m * INK_Q_DIM + h * INK_HEAD_DIM;
              for (int i = 0; i < 8; ++i) {
                __m512 sg = ink_fast_sigmoid_avx512(_mm512_loadu_ps(gh + i * 16));
                _mm512_storeu_ps(dst_h + i * 16, _mm512_mul_ps(_mm512_mul_ps(accs[g][i], vinv), sg));
              }
            }
          }
        }
      }
    }
  } else {
    #pragma omp parallel
    {
      int tid = omp_get_thread_num();
      float* scores = e->thr_scores + (size_t)tid * 12 * (size_t)e->max_seq;

      #pragma omp for schedule(dynamic, 1)
      for (int h = 0; h < INK_N_HEADS; ++h) {
        int m = 0;
        int pos = tok_pos[m];
        const ink_slot_t* sl = &e->slots[tok_slots[m]];
        float tau = 1.0f;
        if (!L->is_local) {
          float ratio = (float)(pos + 1) / INK_LOG_N_FLOOR;
          if (ratio > 1.0f) tau = 1.0f + INK_LOG_ALPHA * logf(ratio);
        }
        const uint16_t* qin_b = e->q_in_bf16;
        const float* qh = e->sc_Q + h * INK_HEAD_DIM;
        float sink_h = vec_dot_bf16(qin_b, L->sink_proj_bf16 + (size_t)h * INK_H, INK_H);

        float rh[INK_D_REL] __attribute__((aligned(64)));
        bf16_gemv_4row_range(qin_b, L->wr_du_bf16 + (size_t)(h * INK_D_REL) * INK_H, rh, 0, INK_D_REL, INK_H);
        const float* rsc = L->rel_l2_scale + h * INK_D_REL;
        float rss = 0.0f;
        for (int r = 0; r < INK_D_REL; ++r) { rh[r] *= rsc[r]; rss += rh[r] * rh[r]; }
        float rfac = INK_REL_CLIP / (sqrtf(rss) + 1e-6f);
        if (rfac > 1.0f) rfac = 1.0f;
        rfac *= tau;
        for (int r = 0; r < INK_D_REL; ++r) rh[r] *= rfac;

        int j_start = L->is_local ? ((pos + 1 > INK_SWA_WIN) ? (pos + 1 - INK_SWA_WIN) : 0) : 0;
        int kv_len = pos - j_start + 1;
        int rel_lim = kv_len < INK_REL_EXTENT ? kv_len : INK_REL_EXTENT;
        float rbias[INK_REL_EXTENT] __attribute__((aligned(64)));
        int n_db = (rel_lim + 15) >> 4;
        if (n_db > INK_REL_EXTENT / 16) n_db = INK_REL_EXTENT / 16;
        for (int db = 0; db < n_db; ++db) {
          const float* rp_blk = L->rel_proj_pack + (size_t)db * (INK_D_REL * 16);
          __m512 acc = _mm512_mul_ps(_mm512_set1_ps(rh[0]), _mm512_load_ps(rp_blk));
          for (int r = 1; r < INK_D_REL; ++r)
            acc = _mm512_fmadd_ps(_mm512_set1_ps(rh[r]), _mm512_load_ps(rp_blk + r * 16), acc);
          _mm512_store_ps(rbias + db * 16, acc);
        }

        uint32_t q_u8[32] __attribute__((aligned(64)));
        float qs;
        ink_kv_i8_quant_q(qh, q_u8, &qs);
        float q_sc_attn = qs * attn_scale;

        int kvh = h / INK_GQA;
        __m512 vmax16 = _mm512_set1_ps(sink_h);
        float max_s = sink_h;
        int b_start = j_start >> 4;
        int b_end   = pos >> 4;
        int out_i = 0;
        for (int bi = b_start; bi <= b_end; ++bi) {
          int pb = sl->block_table[bi];
          size_t idx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
          __m512 s16 = ink_kv_i8_qk_1blk(q_u8, q_sc_attn, e->kv_k_i8_pool + idx * 512,
                                         e->kv_k_scale_pool + idx * 16, e->kv_k_bias_pool + idx * 16);
          int t0 = (bi == b_start) ? (j_start & 15) : 0;
          int t1 = (bi == b_end)   ? (pos & 15)     : 15;
          int j_base = bi * INK_KV_BLK;
          if (t0 == 0 && t1 == 15) {
            int d0 = pos - j_base, d15 = d0 - 15;
            if (d0 < INK_REL_EXTENT) {
              s16 = _mm512_add_ps(s16, _mm512_permutexvar_ps(vrev16, _mm512_loadu_ps(rbias + d15)));
            } else if (d15 < INK_REL_EXTENT) {
              float rt[16] __attribute__((aligned(64)));
              for (int t = 0; t < 16; ++t) { int d = d0 - t; rt[t] = (d < INK_REL_EXTENT) ? rbias[d] : 0.0f; }
              s16 = _mm512_add_ps(s16, _mm512_load_ps(rt));
            }
            _mm512_storeu_ps(scores + out_i, s16);
            vmax16 = _mm512_max_ps(vmax16, s16);
            out_i += 16;
          } else {
            float sb[16] __attribute__((aligned(64)));
            _mm512_store_ps(sb, s16);
            for (int t = t0; t <= t1; ++t) {
              int dist = pos - (j_base + t);
              float sc = sb[t] + ((dist < INK_REL_EXTENT) ? rbias[dist] : 0.0f);
              scores[out_i++] = sc;
              if (sc > max_s) max_s = sc;
            }
          }
        }
        { float vm = _mm512_reduce_max_ps(vmax16); if (vm > max_s) max_s = vm; }

        float sum_p = expf(sink_h - max_s);
        __m512 vmax = _mm512_set1_ps(max_s);
        __m512 vsum = _mm512_setzero_ps();
        int idx = 0;
        for (; idx + 16 <= kv_len; idx += 16) {
          __m512 p16 = ink_fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + idx), vmax));
          _mm512_storeu_ps(scores + idx, p16);
          vsum = _mm512_add_ps(vsum, p16);
        }
        sum_p += _mm512_reduce_add_ps(vsum);
        for (; idx < kv_len; ++idx) {
          float p = expf(scores[idx] - max_s);
          scores[idx] = p;
          sum_p += p;
        }

        __m512 acc_v[8];
        for (int i = 0; i < 8; ++i) acc_v[i] = _mm512_setzero_ps();
        out_i = 0;
        for (int bi = b_start; bi <= b_end; ++bi) {
          int pb = sl->block_table[bi];
          size_t bidx = ink_kv_blk_idx(e, cache_idx, pb, kvh);
          const uint32_t* vp = e->kv_v_i8_pool + bidx * 512;
          const float* vs    = e->kv_v_scale_pool + bidx * 16;
          int t0 = (bi == b_start) ? (j_start & 15) : 0;
          int t1 = (bi == b_end)   ? (pos & 15)     : 15;
          __m512 vw;
          if (t0 == 0 && t1 == 15) {
            vw = _mm512_loadu_ps(scores + out_i);
            out_i += 16;
          } else {
            float pw[16] __attribute__((aligned(64)));
            memset(pw, 0, sizeof(pw));
            for (int t = t0; t <= t1; ++t) pw[t] = scores[out_i++];
            vw = _mm512_load_ps(pw);
          }
          ink_kv_i8_pv_1blk(vw, vp, vs, acc_v);
        }

        __m512 vinv = _mm512_set1_ps(1.0f / sum_p);
        float* dst_h = e->sc_aout + h * INK_HEAD_DIM;
        const float* gh = e->sc_gate + h * INK_HEAD_DIM;
        for (int i = 0; i < 8; ++i) {
          __m512 g = ink_fast_sigmoid_avx512(_mm512_loadu_ps(gh + i * 16));
          _mm512_storeu_ps(dst_h + i * 16, _mm512_mul_ps(_mm512_mul_ps(acc_v[i], vinv), g));
        }
      }
    }
  }
  e->t_attn += ink_now_s() - t_at;

  double t_d1 = ink_now_s();
  ink_so4_wo_ud(e, L, e->sc_aout, M, h_out);
  e->t_dense += ink_now_s() - t_d1;

  double t_m1 = ink_now_s();
  int fused_m1_add = 0;
  if (is_batch) {
    if (!is_boundary) {
      #pragma omp parallel for schedule(static) if(M >= 2)
      for (int m = 0; m < M; ++m)
        ink_static_sconv_1_add(h_out + (size_t)m * INK_H, h_in + (size_t)m * INK_H, h_out + (size_t)m * INK_H,
                               INK_H, L->attn_sconv_w_t, slot_conv_attn(e->slots[tok_slots[m]].conv_state, cache_idx));
      fused_m1_add = 1;
    } else {
      #pragma omp parallel for schedule(static) if(M >= 2)
      for (int m = 0; m < M; ++m)
        ink_static_sconv_1(h_out + (size_t)m * INK_H, INK_H, L->attn_sconv_w_t, slot_conv_attn(e->slots[tok_slots[m]].conv_state, cache_idx));
    }
  } else if (e->n_segs_cur > 1) {
    for (int si = 0; si < e->n_segs_cur; ++si) {
      int m0 = e->seg_m0_cur[si], slen = e->seg_len_cur[si];
      float* ca = slot_conv_attn(e->slots[e->seg_slot_cur[si]].conv_state, cache_idx);
      int n_sn = e->seg_n_snaps_cur[si];
      float* sa_arr[INK_MAX_SNAPS];
      for (int sn = 0; sn < n_sn; ++sn) sa_arr[sn] = slot_conv_attn(e->seg_snap_dst_cur[si][sn], cache_idx);
      if (slen >= 8) {
        if (!is_boundary)
          ink_static_sconv_seq_add(h_out + (size_t)m0 * INK_H, h_in + (size_t)m0 * INK_H, h_out + (size_t)m0 * INK_H,
                                   slen, INK_H, L->attn_sconv_w_t, ca, n_sn, e->seg_snap_m_cur[si], sa_arr);
        else
          ink_static_sconv_seq(h_out + (size_t)m0 * INK_H, slen, INK_H, L->attn_sconv_w_t, ca, n_sn, e->seg_snap_m_cur[si], sa_arr);
      } else {
        int next_sn = 0;
        for (int dm = 0; dm < slen; ++dm) {
          int m = m0 + dm;
          if (!is_boundary)
            ink_static_sconv_1_add(h_out + (size_t)m * INK_H, h_in + (size_t)m * INK_H, h_out + (size_t)m * INK_H,
                                   INK_H, L->attn_sconv_w_t, ca);
          else
            ink_static_sconv_1(h_out + (size_t)m * INK_H, INK_H, L->attn_sconv_w_t, ca);
          while (next_sn < n_sn && dm == e->seg_snap_m_cur[si][next_sn]) {
            memcpy(sa_arr[next_sn], ca, 3 * INK_H * sizeof(float));
            next_sn++;
          }
        }
      }
    }
    if (!is_boundary) fused_m1_add = 1;
  } else {
    float* ca = slot_conv_attn(e->slots[tok_slots[0]].conv_state, cache_idx);
    int n_sn = e->n_snaps_cur;
    float* sa_arr[INK_MAX_SNAPS];
    for (int si = 0; si < n_sn; ++si) sa_arr[si] = slot_conv_attn(e->snap_conv_dst[si], cache_idx);
    if (M >= 8 && !record_spec_hist) {
      if (!is_boundary) {
        ink_static_sconv_seq_add(h_out, h_in, h_out, M, INK_H, L->attn_sconv_w_t, ca, n_sn, e->snap_m_cur, sa_arr);
        fused_m1_add = 1;
      } else {
        ink_static_sconv_seq(h_out, M, INK_H, L->attn_sconv_w_t, ca, n_sn, e->snap_m_cur, sa_arr);
      }
    } else if (record_spec_hist && M >= 4 && M <= INK_MAX_SNAPS) {
      int spec_ms[INK_MAX_SNAPS];
      float* sa_sp[INK_MAX_SNAPS];
      for (int m = 0; m < M; ++m) { spec_ms[m] = m; sa_sp[m] = slot_conv_attn(e->spec_conv_hist[m], cache_idx); }
      if (!is_boundary) {
        ink_static_sconv_seq_add(h_out, h_in, h_out, M, INK_H, L->attn_sconv_w_t, ca, M, spec_ms, sa_sp);
        fused_m1_add = 1;
      } else {
        ink_static_sconv_seq(h_out, M, INK_H, L->attn_sconv_w_t, ca, M, spec_ms, sa_sp);
      }
    } else {
      int next_si = 0;
      for (int m = 0; m < M; ++m) {
        ink_static_sconv_1(h_out + (size_t)m * INK_H, INK_H, L->attn_sconv_w_t, ca);
        if (record_spec_hist) memcpy(slot_conv_attn(e->spec_conv_hist[m], cache_idx), ca, 3 * INK_H * sizeof(float));
        while (next_si < n_sn && m == e->snap_m_cur[next_si]) {
          memcpy(sa_arr[next_si], ca, 3 * INK_H * sizeof(float));
          next_si++;
        }
      }
    }
  }

  const uint16_t* mlp_blocks[16];
  int mlp_nb = nb;
  for (int i = 0; i < nb; ++i) mlp_blocks[i] = normed_block_states[i];
  if (is_boundary) {
    mlp_blocks[mlp_nb++] = normed_h_in;
  } else if (!fused_m1_add) {
    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int m = 0; m < M; ++m) {
      float* dst = h_out + (size_t)m * INK_H;
      const float* src = h_in + (size_t)m * INK_H;
      for (int i = 0; i < INK_H; i += 16)
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
  }

  {
    float* outs[1] = {e->sc_min};
    ink_block_attn_res_pn_bf16(mlp_blocks, mlp_nb, h_out, NULL, L->mlp_res_q_bf16, 1, M, outs);
  }
  if (is_loop_msg) {
    ink_message_gate_normed(&L->ctrl_mlp, e->sc_min, msg_m, L->mlp_norm, e->sc_min, M);
  } else {
    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int m = 0; m < M; ++m)
      rmsnorm_weighted(e->sc_min + (size_t)m * INK_H, L->mlp_norm, e->sc_min + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
  }
  e->t_misc += ink_now_s() - t_m1;

  // MoE Router + Expert Dispatch
  double t_moe0 = ink_now_s();
  if (M == 1 && L->moe_wsum) {
    float* cm = slot_conv_mlp(e->slots[tok_slots[0]].conv_state, cache_idx);
    ink_moe_m1_all_fused(e, L, cm, e->sc_min, h_out);
    if (record_spec_hist) memcpy(slot_conv_mlp(e->spec_conv_hist[0], cache_idx), cm, 3 * INK_H * sizeof(float));
    for (int si = 0; si < e->n_snaps_cur; ++si) {
      if (e->snap_m_cur[si] == 0) memcpy(slot_conv_mlp(e->snap_conv_dst[si], cache_idx), cm, 3 * INK_H * sizeof(float));
    }
    e->t_moe += ink_now_s() - t_moe0;
    return;
  }

  int*   top_idx_flat = e->moe_top_idx;
  float* top_w_flat   = e->moe_top_w;
  int*   exp_toks     = e->moe_exp_toks;
  int*   exp_ks       = e->moe_exp_ks;
  int*   tok_out_slot = e->moe_tok_out_slot;
  float* router_logits_all = e->ex_gu;
  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m) f32_to_bf16_vec(e->sc_min + (size_t)m * INK_H, e->q_in_bf16 + (size_t)m * INK_H, INK_H);
  bf16_gemm_4x4(e->q_in_bf16, L->router_w_bf16, router_logits_all, M, INK_N_EXPERTS, INK_H, INK_N_EXPERTS);

  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m) {
    const float* logits_r = router_logits_all + (size_t)m * INK_N_EXPERTS;
    float scores[INK_N_EXPERTS], biased[INK_N_EXPERTS];
    for (int ex = 0; ex < INK_N_EXPERTS; ++ex) {
      float s = 1.0f / (1.0f + expf(-logits_r[ex]));
      scores[ex] = s; biased[ex] = s + L->router_b[ex];
    }
    int used[INK_N_EXPERTS]; memset(used, 0, sizeof(used));
    float wsum = 0.0f;
    int*   ti_m = top_idx_flat + (size_t)m * INK_TOP_K;
    float* tw_m = top_w_flat   + (size_t)m * INK_TOP_K;
    for (int k = 0; k < INK_TOP_K; ++k) {
      int best = -1; float bv = -1e30f;
      for (int ex = 0; ex < INK_N_EXPERTS; ++ex)
        if (!used[ex] && biased[ex] > bv) { bv = biased[ex]; best = ex; }
      used[best] = 1; ti_m[k] = best; tw_m[k] = scores[best]; wsum += scores[best];
    }
    float inv_ws = INK_ROUTE_SCALE / (wsum + 1e-20f);
    for (int k = 0; k < INK_TOP_K; ++k) tw_m[k] *= inv_ws;
  }

  int exp_cnt[INK_N_EXPERTS]; memset(exp_cnt, 0, sizeof(exp_cnt));
  for (int m = 0; m < M; ++m) {
    const int* ti_m = top_idx_flat + (size_t)m * INK_TOP_K;
    for (int k = 0; k < INK_TOP_K; ++k) {
      int ex = ti_m[k];
      int idx = exp_cnt[ex]++;
      exp_toks[(size_t)ex * INK_MAX_CHUNK + idx] = m;
      exp_ks[(size_t)ex * INK_MAX_CHUNK + idx]   = k;
    }
  }

  int small_thr = e->moe_vnni_max_m;
  if (M >= 32) {
    // Wave 4C: L2-Resident Per-Expert Fused MoE + Fused Multi-Expert Huge Batching + Optional NPU Hub Offload!
    int ex_off[INK_N_EXPERTS];
    int all_ex[INK_N_EXPERTS], n_act_ex = 0;
    int cur_off = 0;
    for (int ex = 0; ex < INK_N_EXPERTS; ++ex) {
      int cnt = exp_cnt[ex];
      if (cnt == 0) continue;
      ex_off[ex] = cur_off;
      const int* toks = exp_toks + (size_t)ex * INK_MAX_CHUNK;
      const int* ks   = exp_ks   + (size_t)ex * INK_MAX_CHUNK;
      for (int i = 0; i < cnt; ++i) tok_out_slot[(size_t)toks[i] * INK_TOP_K + ks[i]] = cur_off + i;
      cur_off += cnt;
      all_ex[n_act_ex++] = ex;
    }
    // Sort ALL active experts descending by exp_cnt[ex]!
    for (int i = 1; i < n_act_ex; ++i) {
      int key = all_ex[i], kc = exp_cnt[key], j = i - 1;
      while (j >= 0 && exp_cnt[all_ex[j]] < kc) { all_ex[j + 1] = all_ex[j]; --j; }
      all_ex[j + 1] = key;
    }

    int npu_ex[INK_N_EXPERTS], n_npu = 0;
    int l2_ex[INK_N_EXPERTS], n_l2 = 0;
    int huge_ex[INK_N_EXPERTS], n_huge = 0;
    int huge_thr = (M * INK_TOP_K) / 32;
    if (huge_thr < 128) huge_thr = 128;
    if (huge_thr > INK_MOE_L2_MAX) huge_thr = INK_MOE_L2_MAX;
    int use_so4_npu = (e->npu_moe_mode && e->has_so4_pf && L->bo_moe != NULL) ? 1 : 0;
    int npu_m_floor = use_so4_npu ? 256 : 384;
    int eff_min_cnt = (e->npu_moe_min_cnt < 0) ? ((M < 512) ? 96 : 144) : e->npu_moe_min_cnt;
    int npu_min = ((use_so4_npu || e->has_i8_pf) && M >= npu_m_floor && eff_min_cnt > 0) ? eff_min_cnt : 999999;
    int npu_cap = (e->npu_moe_max_ex > 0) ? e->npu_moe_max_ex : 0;

    // Wave 6A Calibrated Cost-Model K-Core NPU-MoE Partition (0.000000 deterministic + zero feeder straggler!)
    int n_omp = omp_get_max_threads();
    if (n_omp < 1) n_omp = 1;
    int K_f = (e->npu_moe_feeders <= 0) ? ((M < 512) ? 1 : 2) : e->npu_moe_feeders;
    if (K_f < 1) K_f = 1;
    if (K_f > 4) K_f = 4;
    if (K_f >= n_omp) K_f = 1;
    int n_cpu_l2 = (n_omp > K_f) ? (n_omp - K_f) : 1;
    float base_npu  = use_so4_npu ? ((K_f == 1) ? 34.0f : (18.0f + 16.0f / (float)K_f))
                                  : ((K_f == 1) ? 28.0f : (12.0f + 18.0f / (float)K_f));
    float slope_npu = use_so4_npu ? ((K_f == 1) ? 0.36f : (0.08f + 0.28f / (float)K_f))
                                  : ((K_f == 1) ? 0.28f : (0.05f + 0.23f / (float)K_f));
    float budget_mul = use_so4_npu ? 0.85f : 0.88f;

    float rem_l2_cost = 0.0f;
    for (int i = 0; i < n_act_ex; ++i) {
      int cnt = exp_cnt[all_ex[i]];
      if (cnt <= huge_thr) rem_l2_cost += 24.0f + (float)cnt;
    }
    float npu_cost = 0.0f;
    for (int i = 0; i < n_act_ex; ++i) {
      int ex = all_ex[i], cnt = exp_cnt[ex];
      if (cnt >= npu_min && n_npu < npu_cap) {
        float c_npu = base_npu + slope_npu * (float)cnt;
        float rem_after = (cnt <= huge_thr) ? (rem_l2_cost - (24.0f + (float)cnt)) : rem_l2_cost;
        float budget = (rem_after / (float)n_cpu_l2) * budget_mul;
        if (npu_cost + c_npu <= budget) {
          npu_ex[n_npu++] = ex;
          npu_cost += c_npu;
          rem_l2_cost = rem_after;
          continue;
        }
      }
      if (cnt <= huge_thr) l2_ex[n_l2++]   = ex;
      else                 huge_ex[n_huge++] = ex;
    }
    int l2_small_thr = (small_thr > 4) ? 4 : small_thr;
    int use_nt_moe_out = (M >= 512) ? 1 : 0;

    if (n_l2 > 0 || n_npu > 0) {
      int next_l2 = 0;
      int active_k = (n_npu > 0) ? K_f : 0;
      ink_mini_barrier_t feeder_bar = {0, active_k, 0, {0}};
      float npu_sx1[2][INK_MAX_CHUNK], npu_sx2[INK_MAX_CHUNK];
      uint64_t npu_sig_shared = 0;
      #pragma omp parallel num_threads(n_omp)
      {
        int tid = omp_get_thread_num();
        int8_t*  w_loc = e->w_vnni_buf     + (size_t)tid * 196608;
        int32_t* y_loc = e->y_i32_pf       + (size_t)tid * ((size_t)INK_MAX_CHUNK * 128);
        float*   lgu   = e->moe_thr_gu     + (size_t)tid * ((size_t)INK_MOE_L2_MAX * INK_H);
        uint8_t* lx1   = e->moe_thr_x1     + (size_t)tid * ((size_t)INK_MOE_L2_MAX * INK_H);
        uint8_t* lx1_l = e->moe_thr_x1_lin + (size_t)tid * ((size_t)8 * INK_H);
        uint8_t* lx2   = e->moe_thr_x2     + (size_t)tid * ((size_t)INK_MOE_L2_MAX * INK_I_MOE_PAD);
        uint8_t* lx2_l = e->moe_thr_x2_lin + (size_t)tid * ((size_t)8 * INK_I_MOE_PAD);
        float sx1[INK_MOE_L2_MAX], sx2[INK_MOE_L2_MAX];
        float act_tmp[INK_I_MOE_PAD] __attribute__((aligned(64)));

        // K_f cooperative feeder cores (tid = 0..K_f-1) drive the 32-core XDNA2 NPU while tid = K_f..15 run l2_ex!
        if (tid < active_k) {
          int lsense = 0;
          for (int ni = 0; ni < n_npu; ++ni) {
            int ex = npu_ex[ni];
            if (use_so4_npu) {
              int nex = (ni + 1 < n_npu) ? npu_ex[ni + 1] : -1;
              const int* ntoks = (nex >= 0) ? (exp_toks + (size_t)nex * INK_MAX_CHUNK) : NULL;
              int ncnt = (nex >= 0) ? exp_cnt[nex] : 0;
              ink_moe_expert_npu_so4_kcore(
                  e, L, ex, exp_toks + (size_t)ex * INK_MAX_CHUNK, exp_cnt[ex],
                  nex, ntoks, ncnt, (ni > 0) ? 1 : 0,
                  e->moe_fused_out + (size_t)ex_off[ex] * INK_H,
                  e->moe_fused_gu, e->moe_x_slab,
                  npu_sx1[ni & 1], npu_sx2, npu_sx1[(ni + 1) & 1], &npu_sig_shared,
                  w_loc, y_loc, tid, active_k, &feeder_bar, &lsense);
            } else {
              ink_moe_expert_npu_kcore(
                  e, L, ex, exp_toks + (size_t)ex * INK_MAX_CHUNK, exp_cnt[ex],
                  e->moe_fused_out + (size_t)ex_off[ex] * INK_H,
                  e->moe_fused_gu, e->moe_x_slab,
                  npu_sx1[0], npu_sx2, &npu_sig_shared,
                  w_loc, y_loc, tid, active_k, &feeder_bar, &lsense);
            }
          }
        }

        // All cores (including Core 0 after finishing NPU hub experts!) pull dynamically from l2_ex!
        for (;;) {
          int li = __atomic_fetch_add(&next_l2, 1, __ATOMIC_RELAXED);
          if (li >= n_l2) break;
          int ex  = l2_ex[li];
          int cnt = exp_cnt[ex];
          int off = ex_off[ex];
          const int* toks = exp_toks + (size_t)ex * INK_MAX_CHUNK;
          const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
          const int32_t* ws13 = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS;
          const int32_t* ws2  = ws13 + 2304;
          const uint8_t* w13_top  = L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE;
          const uint8_t* w2_top   = w13_top + INK_MOE_W13_TOP_B;
          const uint8_t* w13_tail = L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE;
          const uint8_t* w2_tail  = w13_tail + INK_MOE_W13_TAIL_B;
          float* out_dst = e->moe_fused_out + (size_t)off * INK_H;

          if (cnt <= l2_small_thr) {
            for (int i = 0; i < cnt; ++i)
              ink_quant_x_vnni_1(e, e->sc_min + (size_t)toks[i] * INK_H, sc, INK_H,
                                 &sx1[i], lx1 + (size_t)i * INK_H, lx1_l + (size_t)i * INK_H);
            for (int b = 0; b < 16; ++b)
              ink_vnni_unified_b128_dispatch(e->cb_u32, w13_top, ws13, sc + 4608, sc + 2304,
                                             2048, INK_H, b, lx1, INK_H, sx1, cnt, INK_H, lgu);
            for (int tb = 0; tb < 2; ++tb)
              ink_vnni_tail_tr_b128_dispatch(e->cb_u32, w13_tail, ws13 + 2048, sc + 4608 + 2048, sc + 2304 + 2048,
                                             INK_H, tb, lx1_l, INK_H, sx1, cnt, INK_H, lgu + 2048);
            for (int i = 0; i < cnt; ++i) {
              float* gu_i = lgu + (size_t)i * INK_H;
              ink_softcapped_swiglu_vec(gu_i, gu_i + INK_I_MOE, act_tmp);
              ink_quant_x_vnni_1(e, act_tmp, sc + 6912, INK_I_MOE_PAD,
                                 &sx2[i], lx2 + (size_t)i * INK_I_MOE_PAD, lx2_l + (size_t)i * INK_I_MOE_PAD);
            }
            for (int b = 0; b < 16; ++b)
              ink_vnni_unified_b128_dispatch(e->cb_u32, w2_top, ws2, sc + 10496, sc + 8192,
                                             2048, INK_I_MOE_PAD, b, lx2, INK_I_MOE_PAD, sx2, cnt, INK_H, out_dst);
            for (int tb = 0; tb < 2; ++tb)
              ink_vnni_tail_tr_b128_dispatch(e->cb_u32, w2_tail, ws2 + 2048, sc + 10496 + 2048, sc + 8192 + 2048,
                                             INK_I_MOE_PAD, tb, lx2_l, INK_I_MOE_PAD, sx2, cnt, INK_H, out_dst + 2048);
          } else {
            for (int i = 0; i < cnt; ++i)
              ink_quant_x_vnni_1(e, e->sc_min + (size_t)toks[i] * INK_H, sc, INK_H,
                                 &sx1[i], lx1 + (size_t)i * INK_H, NULL);
            for (int b128 = 0; b128 < 18; ++b128)
              ink_l2_fused_b128(e, w13_top, w13_tail, 2048, INK_H, ws13, sc + 4608, sc + 2304,
                                b128, lx1, sx1, cnt, INK_H, lgu, w_loc, y_loc);
            for (int i = 0; i < cnt; ++i) {
              float* gu_i = lgu + (size_t)i * INK_H;
              ink_softcapped_swiglu_vec(gu_i, gu_i + INK_I_MOE, act_tmp);
              ink_quant_x_vnni_1(e, act_tmp, sc + 6912, INK_I_MOE_PAD,
                                 &sx2[i], lx2 + (size_t)i * INK_I_MOE_PAD, NULL);
            }
            for (int b128 = 0; b128 < 18; ++b128)
              ink_l2_fused_b128_ex(e, w2_top, w2_tail, 2048, INK_I_MOE_PAD, ws2, sc + 10496, sc + 8192,
                                   b128, lx2, sx2, cnt, INK_H, out_dst, w_loc, y_loc, use_nt_moe_out);
          }
        }
        if (use_nt_moe_out) _mm_sfence();

        // If no huge CPU experts remain, fuse canonical top-k reduction right into this parallel region!
        if (n_huge == 0) {
          #pragma omp barrier
          #pragma omp for schedule(static)
          for (int m = 0; m < M; ++m) {
            float* dst = e->sc_mout + (size_t)m * INK_H;
            const int* ts = tok_out_slot + (size_t)m * INK_TOP_K;
            const float* tw = top_w_flat + (size_t)m * INK_TOP_K;
            const float* s0 = e->moe_fused_out + (size_t)ts[0] * INK_H;
            const float* s1 = e->moe_fused_out + (size_t)ts[1] * INK_H;
            const float* s2 = e->moe_fused_out + (size_t)ts[2] * INK_H;
            const float* s3 = e->moe_fused_out + (size_t)ts[3] * INK_H;
            const float* s4 = e->moe_fused_out + (size_t)ts[4] * INK_H;
            const float* s5 = e->moe_fused_out + (size_t)ts[5] * INK_H;
            const float* s6 = e->moe_fused_out + (size_t)ts[6] * INK_H;
            const float* s7 = e->moe_fused_out + (size_t)ts[7] * INK_H;
            __m512 w0 = _mm512_set1_ps(tw[0]), w1 = _mm512_set1_ps(tw[1]);
            __m512 w2 = _mm512_set1_ps(tw[2]), w3 = _mm512_set1_ps(tw[3]);
            __m512 w4 = _mm512_set1_ps(tw[4]), w5 = _mm512_set1_ps(tw[5]);
            __m512 w6 = _mm512_set1_ps(tw[6]), w7 = _mm512_set1_ps(tw[7]);
            for (int j = 0; j < INK_H; j += 16) {
              __m512 acc = _mm512_mul_ps(w0, _mm512_load_ps(s0 + j));
              acc = _mm512_fmadd_ps(w1, _mm512_load_ps(s1 + j), acc);
              acc = _mm512_fmadd_ps(w2, _mm512_load_ps(s2 + j), acc);
              acc = _mm512_fmadd_ps(w3, _mm512_load_ps(s3 + j), acc);
              acc = _mm512_fmadd_ps(w4, _mm512_load_ps(s4 + j), acc);
              acc = _mm512_fmadd_ps(w5, _mm512_load_ps(s5 + j), acc);
              acc = _mm512_fmadd_ps(w6, _mm512_load_ps(s6 + j), acc);
              acc = _mm512_fmadd_ps(w7, _mm512_load_ps(s7 + j), acc);
              _mm512_store_ps(dst + j, acc);
            }
          }
        }
      }
    }

    // Fused Multi-Expert Huge Batching (up to INK_HUGE_BATCH=4096 toks per batch -> 54-108 b128 tasks on 16 cores, ZERO wave-2 idle!)
    if (n_huge > 0) {
      int hi = 0;
      while (hi < n_huge) {
        int b_ex[INK_N_EXPERTS], b_off[INK_N_EXPERTS], b_cnt[INK_N_EXPERTS];
        int b_n = 0, b_toks = 0;
        int tok_m[INK_HUGE_BATCH], tok_ex[INK_HUGE_BATCH];
        while (hi < n_huge && (b_n == 0 || b_toks + exp_cnt[huge_ex[hi]] <= INK_HUGE_BATCH)) {
          int ex = huge_ex[hi++], cnt = exp_cnt[ex];
          b_ex[b_n] = ex; b_off[b_n] = b_toks; b_cnt[b_n] = cnt;
          const int* toks = exp_toks + (size_t)ex * INK_MAX_CHUNK;
          for (int i = 0; i < cnt; ++i) { tok_m[b_toks + i] = toks[i]; tok_ex[b_toks + i] = ex; }
          b_toks += cnt; b_n++;
        }
        float sx1[INK_HUGE_BATCH], sx2[INK_HUGE_BATCH];
        int n_tasks = b_n * 18;
        #pragma omp parallel
        {
          int tid = omp_get_thread_num();
          int8_t*  w_loc = e->w_vnni_buf + (size_t)tid * 196608;
          int32_t* y_loc = e->y_i32_pf   + (size_t)tid * ((size_t)INK_MAX_CHUNK * 128);
          #pragma omp for schedule(static)
          for (int slot = 0; slot < b_toks; ++slot) {
            int ex = tok_ex[slot], m = tok_m[slot];
            ink_quant_x_vnni_1(e, e->sc_min + (size_t)m * INK_H, L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS, INK_H,
                               &sx1[slot], e->moe_x_slab + (size_t)slot * INK_H, NULL);
          }
          #pragma omp for schedule(dynamic, 1)
          for (int it = 0; it < n_tasks; ++it) {
            int bi = it / 18, b128 = it % 18, ex = b_ex[bi], bo = b_off[bi], cnt = b_cnt[bi];
            const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
            const int32_t* ws13 = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS;
            ink_l2_fused_b128(e, L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE, L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE,
                              2048, INK_H, ws13, sc + 4608, sc + 2304, b128,
                              e->moe_x_slab + (size_t)bo * INK_H, &sx1[bo], cnt, INK_H, e->moe_fused_gu + (size_t)bo * INK_H, w_loc, y_loc);
          }
          #pragma omp for schedule(static)
          for (int slot = 0; slot < b_toks; ++slot) {
            float act_tmp[INK_I_MOE_PAD] __attribute__((aligned(64)));
            float* gu_p = e->moe_fused_gu + (size_t)slot * INK_H;
            ink_softcapped_swiglu_vec(gu_p, gu_p + INK_I_MOE, act_tmp);
            int ex = tok_ex[slot];
            ink_quant_x_vnni_1(e, act_tmp, L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS + 6912, INK_I_MOE_PAD,
                               &sx2[slot], e->moe_x_slab + (size_t)slot * INK_I_MOE_PAD, NULL);
          }
          #pragma omp for schedule(dynamic, 1)
          for (int it = 0; it < n_tasks; ++it) {
            int bi = it / 18, b128 = it % 18, ex = b_ex[bi], bo = b_off[bi], cnt = b_cnt[bi];
            const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
            const int32_t* ws2 = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS + 2304;
            ink_l2_fused_b128_ex(e, L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE + INK_MOE_W13_TOP_B, L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE + INK_MOE_W13_TAIL_B,
                                 2048, INK_I_MOE_PAD, ws2, sc + 10496, sc + 8192, b128,
                                 e->moe_x_slab + (size_t)bo * INK_I_MOE_PAD, &sx2[bo], cnt, INK_H, e->moe_fused_out + (size_t)ex_off[ex] * INK_H, w_loc, y_loc, use_nt_moe_out);
          }
          if (use_nt_moe_out) _mm_sfence();
        }
      }
      #pragma omp parallel for schedule(static)
      for (int m = 0; m < M; ++m) {
        float* dst = e->sc_mout + (size_t)m * INK_H;
        const int* ts = tok_out_slot + (size_t)m * INK_TOP_K;
        const float* tw = top_w_flat + (size_t)m * INK_TOP_K;
        const float* s0 = e->moe_fused_out + (size_t)ts[0] * INK_H;
        const float* s1 = e->moe_fused_out + (size_t)ts[1] * INK_H;
        const float* s2 = e->moe_fused_out + (size_t)ts[2] * INK_H;
        const float* s3 = e->moe_fused_out + (size_t)ts[3] * INK_H;
        const float* s4 = e->moe_fused_out + (size_t)ts[4] * INK_H;
        const float* s5 = e->moe_fused_out + (size_t)ts[5] * INK_H;
        const float* s6 = e->moe_fused_out + (size_t)ts[6] * INK_H;
        const float* s7 = e->moe_fused_out + (size_t)ts[7] * INK_H;
        __m512 w0 = _mm512_set1_ps(tw[0]), w1 = _mm512_set1_ps(tw[1]);
        __m512 w2 = _mm512_set1_ps(tw[2]), w3 = _mm512_set1_ps(tw[3]);
        __m512 w4 = _mm512_set1_ps(tw[4]), w5 = _mm512_set1_ps(tw[5]);
        __m512 w6 = _mm512_set1_ps(tw[6]), w7 = _mm512_set1_ps(tw[7]);
        for (int j = 0; j < INK_H; j += 16) {
          __m512 acc = _mm512_mul_ps(w0, _mm512_load_ps(s0 + j));
          acc = _mm512_fmadd_ps(w1, _mm512_load_ps(s1 + j), acc);
          acc = _mm512_fmadd_ps(w2, _mm512_load_ps(s2 + j), acc);
          acc = _mm512_fmadd_ps(w3, _mm512_load_ps(s3 + j), acc);
          acc = _mm512_fmadd_ps(w4, _mm512_load_ps(s4 + j), acc);
          acc = _mm512_fmadd_ps(w5, _mm512_load_ps(s5 + j), acc);
          acc = _mm512_fmadd_ps(w6, _mm512_load_ps(s6 + j), acc);
          acc = _mm512_fmadd_ps(w7, _mm512_load_ps(s7 + j), acc);
          _mm512_store_ps(dst + j, acc);
        }
      }
    }
  } else {
    // Wave 5A: Unified SINGLE-REGION M=2..31 MoE!
    // Merges small_ex & large_ex into ONE descending-cnt dynamic b128 pool + canonical top-k reduction + fused mlp_sconv+resid_add!
    typedef struct { int ex, off, cnt, is_small; } ink_act_ex_t;
    ink_act_ex_t act_ex[INK_N_EXPERTS];
    int n_act = 0, total_toks = 0;
    for (int ex = 0; ex < INK_N_EXPERTS; ++ex) {
      int c = exp_cnt[ex];
      if (c == 0) continue;
      act_ex[n_act++] = (ink_act_ex_t){ex, 0, c, (c <= small_thr) ? 1 : 0};
    }
    // Sort descending by cnt so heaviest experts start FIRST (zero tail imbalance!)
    for (int i = 1; i < n_act; ++i) {
      ink_act_ex_t key = act_ex[i]; int j = i - 1;
      while (j >= 0 && act_ex[j].cnt < key.cnt) { act_ex[j + 1] = act_ex[j]; --j; }
      act_ex[j + 1] = key;
    }
    int tok_map[256], ex_of_slot[256], slot_is_small[256];
    float sx13_u[256], sx2_u[256];
    for (int s = 0; s < n_act; ++s) {
      act_ex[s].off = total_toks;
      int ex = act_ex[s].ex, cnt = act_ex[s].cnt, is_sm = act_ex[s].is_small;
      const int* toks = exp_toks + (size_t)ex * INK_MAX_CHUNK;
      const int* ks   = exp_ks   + (size_t)ex * INK_MAX_CHUNK;
      for (int i = 0; i < cnt; ++i) {
        int m = toks[i];
        tok_map[total_toks + i] = m;
        ex_of_slot[total_toks + i] = ex;
        slot_is_small[total_toks + i] = is_sm;
        tok_out_slot[(size_t)m * INK_TOP_K + ks[i]] = total_toks + i;
      }
      total_toks += cnt;
    }

    int n_tasks = n_act * 18;
    #pragma omp parallel
    {
      int tid = omp_get_thread_num();
      int8_t*  w_loc = e->w_vnni_buf + (size_t)tid * 196608;
      int32_t* y_loc = e->y_i32_pf   + (size_t)tid * ((size_t)INK_MAX_CHUNK * 128);

      #pragma omp for schedule(static)
      for (int slot = 0; slot < total_toks; ++slot) {
        int ex = ex_of_slot[slot], m = tok_map[slot];
        ink_quant_x_vnni_1(e, e->sc_min + (size_t)m * INK_H, L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS, INK_H,
                           &sx13_u[slot], e->moe_x_slab + (size_t)slot * INK_H,
                           slot_is_small[slot] ? (e->moe_x_lin + (size_t)slot * INK_H) : NULL);
      }

      #pragma omp for schedule(dynamic, 1)
      for (int it = 0; it < n_tasks; ++it) {
        int s = it / 18, b128 = it % 18;
        int ex = act_ex[s].ex, off = act_ex[s].off, cnt = act_ex[s].cnt;
        const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
        const int32_t* ws13 = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS;
        const uint8_t* w13_top  = L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE;
        const uint8_t* w13_tail = L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE;
        if (act_ex[s].is_small) {
          if (b128 < 16)
            ink_vnni_unified_b128_dispatch(e->cb_u32, w13_top, ws13, sc + 4608, sc + 2304,
                                           2048, INK_H, b128, e->moe_x_slab + (size_t)off * INK_H, INK_H, &sx13_u[off], cnt, INK_H, e->moe_fused_gu + (size_t)off * INK_H);
          else
            ink_vnni_tail_tr_b128_dispatch(e->cb_u32, w13_tail, ws13 + 2048, sc + 4608 + 2048, sc + 2304 + 2048,
                                           INK_H, b128 - 16, e->moe_x_lin + (size_t)off * INK_H, INK_H, &sx13_u[off], cnt, INK_H, e->moe_fused_gu + (size_t)off * INK_H + 2048);
        } else {
          ink_l2_fused_b128(e, w13_top, w13_tail, 2048, INK_H, ws13, sc + 4608, sc + 2304, b128,
                            e->moe_x_slab + (size_t)off * INK_H, &sx13_u[off], cnt, INK_H, e->moe_fused_gu + (size_t)off * INK_H, w_loc, y_loc);
        }
      }

      #pragma omp for schedule(static)
      for (int slot = 0; slot < total_toks; ++slot) {
        float* gu_p  = e->moe_fused_gu  + (size_t)slot * INK_H;
        float* act_p = e->moe_fused_act + (size_t)slot * INK_I_MOE_PAD;
        ink_softcapped_swiglu_vec(gu_p, gu_p + INK_I_MOE, act_p);
        int ex = ex_of_slot[slot];
        ink_quant_x_vnni_1(e, act_p, L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS + 6912, INK_I_MOE_PAD,
                           &sx2_u[slot], e->moe_x_slab + (size_t)slot * INK_I_MOE_PAD,
                           slot_is_small[slot] ? (e->moe_x_lin + (size_t)slot * INK_I_MOE_PAD) : NULL);
      }

      #pragma omp for schedule(dynamic, 1)
      for (int it = 0; it < n_tasks; ++it) {
        int s = it / 18, b128 = it % 18;
        int ex = act_ex[s].ex, off = act_ex[s].off, cnt = act_ex[s].cnt;
        const float* sc = L->moe_scales + (size_t)ex * INK_MOE_SC_FLOATS;
        const int32_t* ws2 = L->moe_wsum + (size_t)ex * INK_MOE_WSUM_INTS + 2304;
        const uint8_t* w2_top  = L->moe_top_ptr + (size_t)ex * INK_MOE_TOP_STRIDE + INK_MOE_W13_TOP_B;
        const uint8_t* w2_tail = L->moe_tail_tr + (size_t)ex * INK_MOE_TAIL_STRIDE + INK_MOE_W13_TAIL_B;
        if (act_ex[s].is_small) {
          if (b128 < 16)
            ink_vnni_unified_b128_dispatch(e->cb_u32, w2_top, ws2, sc + 10496, sc + 8192,
                                           2048, INK_I_MOE_PAD, b128, e->moe_x_slab + (size_t)off * INK_I_MOE_PAD, INK_I_MOE_PAD, &sx2_u[off], cnt, INK_H, e->moe_fused_out + (size_t)off * INK_H);
          else
            ink_vnni_tail_tr_b128_dispatch(e->cb_u32, w2_tail, ws2 + 2048, sc + 10496 + 2048, sc + 8192 + 2048,
                                           INK_I_MOE_PAD, b128 - 16, e->moe_x_lin + (size_t)off * INK_I_MOE_PAD, INK_I_MOE_PAD, &sx2_u[off], cnt, INK_H, e->moe_fused_out + (size_t)off * INK_H + 2048);
        } else {
          ink_l2_fused_b128(e, w2_top, w2_tail, 2048, INK_I_MOE_PAD, ws2, sc + 10496, sc + 8192, b128,
                            e->moe_x_slab + (size_t)off * INK_I_MOE_PAD, &sx2_u[off], cnt, INK_H, e->moe_fused_out + (size_t)off * INK_H, w_loc, y_loc);
        }
      }

      // Canonical top-k order reduction (+ fused mlp_sconv + resid_add for is_batch — ZERO extra OMP region!)
      #pragma omp for schedule(static)
      for (int m = 0; m < M; ++m) {
        float* dst = e->sc_mout + (size_t)m * INK_H;
        const int* ts = tok_out_slot + (size_t)m * INK_TOP_K;
        const float* tw = top_w_flat + (size_t)m * INK_TOP_K;
        const float* s0 = e->moe_fused_out + (size_t)ts[0] * INK_H;
        const float* s1 = e->moe_fused_out + (size_t)ts[1] * INK_H;
        const float* s2 = e->moe_fused_out + (size_t)ts[2] * INK_H;
        const float* s3 = e->moe_fused_out + (size_t)ts[3] * INK_H;
        const float* s4 = e->moe_fused_out + (size_t)ts[4] * INK_H;
        const float* s5 = e->moe_fused_out + (size_t)ts[5] * INK_H;
        const float* s6 = e->moe_fused_out + (size_t)ts[6] * INK_H;
        const float* s7 = e->moe_fused_out + (size_t)ts[7] * INK_H;
        __m512 w0 = _mm512_set1_ps(tw[0]), w1 = _mm512_set1_ps(tw[1]);
        __m512 w2 = _mm512_set1_ps(tw[2]), w3 = _mm512_set1_ps(tw[3]);
        __m512 w4 = _mm512_set1_ps(tw[4]), w5 = _mm512_set1_ps(tw[5]);
        __m512 w6 = _mm512_set1_ps(tw[6]), w7 = _mm512_set1_ps(tw[7]);
        if (is_batch) {
          const __m512 vinv_s = _mm512_set1_ps(1.0f / sqrtf(5.0f));
          float* cm = slot_conv_mlp(e->slots[tok_slots[m]].conv_state, cache_idx);
          float* cs0 = cm + 0 * INK_H;
          float* cs1 = cm + 1 * INK_H;
          float* cs2 = cm + 2 * INK_H;
          const float* sw0 = L->mlp_sconv_w_t + 0 * INK_H;
          const float* sw1 = L->mlp_sconv_w_t + 1 * INK_H;
          const float* sw2 = L->mlp_sconv_w_t + 2 * INK_H;
          const float* sw3 = L->mlp_sconv_w_t + 3 * INK_H;
          float* hm = h_out + (size_t)m * INK_H;
          for (int j = 0; j < INK_H; j += 16) {
            __m512 cur = _mm512_mul_ps(w0, _mm512_load_ps(s0 + j));
            cur = _mm512_fmadd_ps(w1, _mm512_load_ps(s1 + j), cur);
            cur = _mm512_fmadd_ps(w2, _mm512_load_ps(s2 + j), cur);
            cur = _mm512_fmadd_ps(w3, _mm512_load_ps(s3 + j), cur);
            cur = _mm512_fmadd_ps(w4, _mm512_load_ps(s4 + j), cur);
            cur = _mm512_fmadd_ps(w5, _mm512_load_ps(s5 + j), cur);
            cur = _mm512_fmadd_ps(w6, _mm512_load_ps(s6 + j), cur);
            cur = _mm512_fmadd_ps(w7, _mm512_load_ps(s7 + j), cur);
            __m512 vs0 = _mm512_loadu_ps(cs0 + j);
            __m512 vs1 = _mm512_loadu_ps(cs1 + j);
            __m512 vs2 = _mm512_loadu_ps(cs2 + j);
            __m512 y = _mm512_mul_ps(_mm512_load_ps(sw0 + j), vs0);
            y = _mm512_fmadd_ps(_mm512_load_ps(sw1 + j), vs1, y);
            y = _mm512_fmadd_ps(_mm512_load_ps(sw2 + j), vs2, y);
            y = _mm512_fmadd_ps(_mm512_load_ps(sw3 + j), cur, y);
            _mm512_storeu_ps(cs0 + j, vs1);
            _mm512_storeu_ps(cs1 + j, vs2);
            _mm512_storeu_ps(cs2 + j, cur);
            __m512 sconv_out = _mm512_mul_ps(_mm512_add_ps(y, cur), vinv_s);
            __asm__("" : "+x"(sconv_out));
            _mm512_storeu_ps(hm + j, _mm512_add_ps(_mm512_loadu_ps(hm + j), sconv_out));
          }
        } else {
          for (int j = 0; j < INK_H; j += 16) {
            __m512 acc = _mm512_mul_ps(w0, _mm512_load_ps(s0 + j));
            acc = _mm512_fmadd_ps(w1, _mm512_load_ps(s1 + j), acc);
            acc = _mm512_fmadd_ps(w2, _mm512_load_ps(s2 + j), acc);
            acc = _mm512_fmadd_ps(w3, _mm512_load_ps(s3 + j), acc);
            acc = _mm512_fmadd_ps(w4, _mm512_load_ps(s4 + j), acc);
            acc = _mm512_fmadd_ps(w5, _mm512_load_ps(s5 + j), acc);
            acc = _mm512_fmadd_ps(w6, _mm512_load_ps(s6 + j), acc);
            acc = _mm512_fmadd_ps(w7, _mm512_load_ps(s7 + j), acc);
            _mm512_store_ps(dst + j, acc);
          }
        }
      }
    }
    if (is_batch) {
      e->t_moe += ink_now_s() - t_moe0;
      return;
    }
  }
  e->t_moe += ink_now_s() - t_moe0;

  double t_m2 = ink_now_s();
  int fused_m2_add = 0;
  if (is_batch) {
    #pragma omp parallel for schedule(static) if(M >= 2)
    for (int m = 0; m < M; ++m)
      ink_static_sconv_1_add(e->sc_mout + (size_t)m * INK_H, h_out + (size_t)m * INK_H, h_out + (size_t)m * INK_H,
                             INK_H, L->mlp_sconv_w_t, slot_conv_mlp(e->slots[tok_slots[m]].conv_state, cache_idx));
    fused_m2_add = 1;
  } else if (e->n_segs_cur > 1) {
    for (int si = 0; si < e->n_segs_cur; ++si) {
      int m0 = e->seg_m0_cur[si], slen = e->seg_len_cur[si];
      float* cm = slot_conv_mlp(e->slots[e->seg_slot_cur[si]].conv_state, cache_idx);
      int n_sn = e->seg_n_snaps_cur[si];
      float* sm_arr[INK_MAX_SNAPS];
      for (int sn = 0; sn < n_sn; ++sn) sm_arr[sn] = slot_conv_mlp(e->seg_snap_dst_cur[si][sn], cache_idx);
      if (slen >= 8) {
        ink_static_sconv_seq_add(e->sc_mout + (size_t)m0 * INK_H, h_out + (size_t)m0 * INK_H, h_out + (size_t)m0 * INK_H,
                                 slen, INK_H, L->mlp_sconv_w_t, cm, n_sn, e->seg_snap_m_cur[si], sm_arr);
      } else {
        int next_sn = 0;
        for (int dm = 0; dm < slen; ++dm) {
          int m = m0 + dm;
          ink_static_sconv_1_add(e->sc_mout + (size_t)m * INK_H, h_out + (size_t)m * INK_H, h_out + (size_t)m * INK_H,
                                 INK_H, L->mlp_sconv_w_t, cm);
          while (next_sn < n_sn && dm == e->seg_snap_m_cur[si][next_sn]) {
            memcpy(sm_arr[next_sn], cm, 3 * INK_H * sizeof(float));
            next_sn++;
          }
        }
      }
    }
    fused_m2_add = 1;
  } else {
    float* cm = slot_conv_mlp(e->slots[tok_slots[0]].conv_state, cache_idx);
    int n_sn = e->n_snaps_cur;
    float* sm_arr[INK_MAX_SNAPS];
    for (int si = 0; si < n_sn; ++si) sm_arr[si] = slot_conv_mlp(e->snap_conv_dst[si], cache_idx);
    if (M >= 8 && !record_spec_hist) {
      ink_static_sconv_seq_add(e->sc_mout, h_out, h_out, M, INK_H, L->mlp_sconv_w_t, cm, n_sn, e->snap_m_cur, sm_arr);
      fused_m2_add = 1;
    } else if (record_spec_hist && M >= 4 && M <= INK_MAX_SNAPS) {
      int spec_ms[INK_MAX_SNAPS];
      float* sm_sp[INK_MAX_SNAPS];
      for (int m = 0; m < M; ++m) { spec_ms[m] = m; sm_sp[m] = slot_conv_mlp(e->spec_conv_hist[m], cache_idx); }
      ink_static_sconv_seq_add(e->sc_mout, h_out, h_out, M, INK_H, L->mlp_sconv_w_t, cm, M, spec_ms, sm_sp);
      fused_m2_add = 1;
    } else {
      int next_si = 0;
      for (int m = 0; m < M; ++m) {
        ink_static_sconv_1_add(e->sc_mout + (size_t)m * INK_H, h_out + (size_t)m * INK_H, h_out + (size_t)m * INK_H,
                               INK_H, L->mlp_sconv_w_t, cm);
        if (record_spec_hist) memcpy(slot_conv_mlp(e->spec_conv_hist[m], cache_idx), cm, 3 * INK_H * sizeof(float));
        while (next_si < n_sn && m == e->snap_m_cur[next_si]) {
          memcpy(sm_arr[next_si], cm, 3 * INK_H * sizeof(float));
          next_si++;
        }
      }
      fused_m2_add = 1;
    }
  }
  if (!fused_m2_add) {
    #pragma omp parallel for schedule(static) if(M >= 8)
    for (int m = 0; m < M; ++m) {
      float* dst = h_out + (size_t)m * INK_H;
      const float* src = e->sc_mout + (size_t)m * INK_H;
      for (int i = 0; i < INK_H; i += 16)
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
  }
  e->t_misc += ink_now_s() - t_m2;
}

// =========================================================================
// Concurrent NPU(lm_head_0) || Zen5(lm_head_1) + Batched LM Head (M = 1..8!)
// =========================================================================
static void ink_so4_dec_prep_x_2304(
    ink_engine_t* e, const float* x_in, const float* su, int M, float sx_out[8]
) {
  uint8_t* lx_ptr = (uint8_t*)xdna_buf_ptr(e->lx_2304);
  size_t row_b = e->lx_2304_row_b;
  const int K = INK_H;
  const int q = (K / 64) / 4; // 9
  const int K4 = K / 4;       // 576
  int8_t xq_tmp[8][INK_H] __attribute__((aligned(64)));
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);

  for (int m = 0; m < M; ++m) {
    float xrot[INK_H] __attribute__((aligned(64)));
    const float* xm = x_in + (size_t)m * K;
    __m512 vmax = _mm512_setzero_ps();
    for (int b = 0; b < K; b += 128) {
      __m512 v[8];
      for (int i = 0; i < 8; ++i)
        v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i * 16), _mm512_loadu_ps(su + b + i * 16));
      ink_fwht128_regs(v);
      for (int i = 0; i < 8; ++i) {
        _mm512_store_ps(xrot + b + i * 16, v[i]);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
      }
    }
    float amax = _mm512_reduce_max_ps(vmax);
    float sx = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    sx_out[m] = sx;
    __m512 vinv = _mm512_set1_ps(1.0f / sx);
    for (int k = 0; k < K; k += 16) {
      __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
      _mm_storeu_si128((__m128i*)(xq_tmp[m] + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
    }
  }
  int need_zero = (e->dirty_2304 > M);
  e->dirty_2304 = M;
  for (int m = M; m < 8; ++m) sx_out[m] = 0.0f;

  size_t flush_len = (size_t)q * 512;
  for (int r = 0; r < 4; ++r) {
    int8_t* dst = (int8_t*)(lx_ptr + (size_t)r * row_b + INK_LUT_BYTES);
    int k_row_base = r * K4;
    for (int qt = 0; qt < q; ++qt) {
      for (int kb = 0; kb < 8; ++kb) {
        int k0 = k_row_base + qt * 64 + kb * 8;
        int8_t* tile_d = dst + (size_t)(qt * 8 + kb) * 64;
        for (int m = 0; m < M; ++m) {
          uint64_t v8; memcpy(&v8, xq_tmp[m] + k0, 8);
          memcpy(tile_d + m * 8, &v8, 8);
        }
        if (need_zero) memset(tile_d + M * 8, 0, (size_t)(8 - M) * 8);
      }
    }
    for (size_t o = 0; o < flush_len; o += 64) _mm_clflushopt((void*)(dst + o));
  }
  _mm_sfence();
}

static void ink_run_lm_head_batch(
    ink_engine_t* e, const float* final_hs, int M,
    float* logits_out, int32_t* argmax_out
) {
  double t0 = ink_now_s();
  const uint8_t* base = e->dense_ram ? e->dense_ram : (const uint8_t*)xdna_buf_ptr(e->bo_dense);
  int nh = INK_LM_HALF_N / 128; // 784
  const uint8_t* s0 = base + e->lm_head_0.w_off;
  const uint8_t* s1 = base + e->lm_head_1.w_off;
  int full_v = 2 * INK_LM_HALF_N;
  float* all_l = e->all_logits;

  // Wave 5A Concurrent Hybrid LM Head: 32-core XDNA2 NPU (lm_head_0) || 16-core Zen 5 (lm_head_1)!
  // lm_mode == 3: active for M >= 4; lm_mode == 4: active for ALL M >= 1! (100% 0.000000 bit-exact int32!)
  int use_npu_lm = ((e->lm_mode == 3 && M >= 4) || (e->lm_mode == 4 && M >= 1)) ? 1 : 0;
  if (use_npu_lm && e->ex_100352x2304 && e->bo_dense) {
    float sx0[8], sx1[8];
    uint8_t x1[8 * INK_H] __attribute__((aligned(64)));
    ink_so4_dec_prep_x_2304(e, final_hs, e->lm_head_0.su, M, sx0);

    size_t y_bytes = (size_t)(INK_LM_HALF_N / 512) * 32768;
    void* bufs[3] = {e->lx_2304, e->bo_dense, e->y_dec};
    size_t offs[3] = {0, e->lm_head_0.w_off, 0};
    size_t lens[3] = {4 * e->lx_2304_row_b, e->lm_head_0.w_len, y_bytes};
    uint64_t sig = xdna_dispatch_async(e->ctx, e->ex_100352x2304, bufs, offs, lens, 3, 0);
    e->npu_dispatches++;

    float best_v[8]; int best_i[8];
    for (int m = 0; m < M; ++m) { best_v[m] = -1e30f; best_i[m] = 0; }

    // CONCURRENTLY compute lm_head_1 on all 16 Zen 5 cores while NPU runs lm_head_0!
    #pragma omp parallel
    {
      #pragma omp for schedule(static)
      for (int m = 0; m < M; ++m)
        ink_quant_x_vnni_1(e, final_hs + (size_t)m * INK_H, e->lm_head_1.su, INK_H, &sx1[m], x1 + (size_t)m * INK_H, NULL);

      if (M == 1 && !logits_out) {
        float lbv = -1e30f; int lbi = 0;
        #pragma omp for schedule(static) nowait
        for (int b = 0; b < nh; ++b)
          ink_vnni_unified_b128_m1(e->cb_u32, s1, e->lm_head_1.w_sum, e->lm_head_1.rs, e->lm_head_1.sv,
                                   INK_LM_HALF_N, INK_H, b, x1, sx1[0], NULL, INK_VOCAB, INK_LM_HALF_N, &lbv, &lbi);
        #pragma omp critical
        { if (lbv > best_v[0] || (lbv == best_v[0] && lbi < best_i[0])) { best_v[0] = lbv; best_i[0] = lbi; } }
      } else if (M <= 4) {
        #pragma omp for schedule(static)
        for (int b = 0; b < nh; ++b)
          ink_vnni_unified_b128_dispatch(e->cb_u32, s1, e->lm_head_1.w_sum, e->lm_head_1.rs, e->lm_head_1.sv,
                                         INK_LM_HALF_N, INK_H, b, x1, INK_H, sx1, M, full_v, all_l + INK_LM_HALF_N);
      } else {
        int tid = omp_get_thread_num();
        int8_t* w_loc = e->w_vnni_buf + (size_t)tid * 196608;
        int32_t* y_loc = e->y_i32_pf + (size_t)tid * ((size_t)INK_MAX_CHUNK * 128);
        #pragma omp for schedule(dynamic, 4)
        for (int b = 0; b < nh; ++b)
          ink_l2_fused_b128(e, s1, NULL, INK_LM_HALF_N, INK_H, e->lm_head_1.w_sum, e->lm_head_1.rs, e->lm_head_1.sv,
                            b, x1, sx1, M, full_v, all_l + INK_LM_HALF_N, w_loc, y_loc);
      }
    }

    xdna_wait(e->ctx, sig);
    ink_clflush_range(xdna_buf_ptr(e->y_dec), y_bytes);
    const int32_t* y_raw = (const int32_t*)xdna_buf_ptr(e->y_dec);
    const float inv32 = 1.0f / 32.0f;

    #pragma omp parallel
    {
      float lbv[8]; int lbi[8];
      for (int m = 0; m < M; ++m) { lbv[m] = -1e30f; lbi[m] = 0; }

      #pragma omp for schedule(static) nowait
      for (int b128 = 0; b128 < nh; ++b128) {
        int np_i = b128 >> 2;
        int cpair = b128 & 3;
        int n_base = b128 * 128;
        const float* rs_p = e->lm_head_0.rs + n_base;
        const float* sv_p = e->lm_head_0.sv + n_base;
        const int32_t* p_base = y_raw + (size_t)np_i * 8192;
        for (int m = 0; m < M; ++m) {
          __m512 vscm = _mm512_set1_ps(sx0[m] * inv32);
          __m512 v[8];
          for (int dc = 0; dc < 2; ++dc) {
            int col = cpair * 2 + dc;
            const int32_t* p0 = p_base + (size_t)(col * 2 + 0) * 512;
            const int32_t* p1 = p_base + (size_t)(col * 2 + 1) * 512;
            for (int nh_i = 0; nh_i < 2; ++nh_i) {
              for (int g = 0; g < 2; ++g) {
                int off0 = (nh_i * 4 + g * 2) * 64 + m * 8;
                int off1 = (nh_i * 4 + g * 2 + 1) * 64 + m * 8;
                __m256i a0 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(p0 + off0)),
                                              _mm256_loadu_si256((const __m256i*)(p1 + off0)));
                __m256i a1 = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(p0 + off1)),
                                              _mm256_loadu_si256((const __m256i*)(p1 + off1)));
                __m512i a16 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
                int vi = dc * 4 + nh_i * 2 + g;
                __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vscm);
                v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(a16), vrs);
              }
            }
          }
          ink_fwht128_regs(v);
          if (!logits_out && M == 1) {
            float tmp[128] __attribute__((aligned(64)));
            __m512 vmax = _mm512_set1_ps(-1e30f);
            for (int i = 0; i < 8; ++i) {
              __m512 yv = _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16));
              _mm512_store_ps(tmp + i * 16, yv);
              vmax = _mm512_max_ps(vmax, yv);
            }
            if (_mm512_reduce_max_ps(vmax) > lbv[0]) {
              for (int k = 0; k < 128; ++k) if (tmp[k] > lbv[0]) { lbv[0] = tmp[k]; lbi[0] = n_base + k; }
            }
          } else {
            float* dst = all_l + (size_t)m * full_v + n_base;
            for (int i = 0; i < 8; ++i)
              _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
          }
        }
      }
      if (!logits_out && M == 1) {
        #pragma omp critical
        { if (lbv[0] > best_v[0] || (lbv[0] == best_v[0] && lbi[0] < best_i[0])) { best_v[0] = lbv[0]; best_i[0] = lbi[0]; } }
      }
    }

    if (!logits_out && M == 1) {
      argmax_out[0] = best_i[0];
      e->t_lm += ink_now_s() - t0;
      return;
    }

    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
      const float* src_m = all_l + (size_t)m * full_v;
      int bi = 0; float bv = -1e30f;
      if (logits_out) {
        float* dst_m = logits_out + (size_t)m * INK_VOCAB;
        const __m512 inv_cap = _mm512_set1_ps(1.0f / INK_LOGIT_CAP);
        const __m512 cap = _mm512_set1_ps(INK_LOGIT_CAP);
        int v = 0;
        for (; v + 16 <= INK_VOCAB; v += 16)
          _mm512_storeu_ps(dst_m + v, _mm512_mul_ps(ink_fast_tanh_avx512(_mm512_mul_ps(_mm512_loadu_ps(src_m + v), inv_cap)), cap));
        for (; v < INK_VOCAB; ++v) dst_m[v] = tanhf(src_m[v] * (1.0f / INK_LOGIT_CAP)) * INK_LOGIT_CAP;
        for (int i = 0; i < INK_VOCAB; ++i) if (dst_m[i] > bv) { bv = dst_m[i]; bi = i; }
      } else {
        for (int i = 0; i < INK_VOCAB; ++i) if (src_m[i] > bv) { bv = src_m[i]; bi = i; }
      }
      argmax_out[m] = bi;
    }
    e->t_lm += ink_now_s() - t0;
    return;
  }

  if (M == 1) {
    float sx0, sx1;
    uint8_t x0[3072] __attribute__((aligned(64))), x1[3072] __attribute__((aligned(64)));
    ink_quant_x_vnni_1(e, final_hs, e->lm_head_0.su, INK_H, &sx0, x0, NULL);
    ink_quant_x_vnni_1(e, final_hs, e->lm_head_1.su, INK_H, &sx1, x1, NULL);

    if (!logits_out) {
      int best_i = 0; float best_v = -1e30f;
      #pragma omp parallel
      {
        float lbv = -1e30f; int lbi = 0;
        #pragma omp for schedule(static) nowait
        for (int b = 0; b < 2 * nh; ++b) {
          if (b < nh) ink_vnni_unified_b128_m1(e->cb_u32, s0, e->lm_head_0.w_sum, e->lm_head_0.rs, e->lm_head_0.sv, INK_LM_HALF_N, INK_H, b, x0, sx0, NULL, INK_VOCAB, 0, &lbv, &lbi);
          else        ink_vnni_unified_b128_m1(e->cb_u32, s1, e->lm_head_1.w_sum, e->lm_head_1.rs, e->lm_head_1.sv, INK_LM_HALF_N, INK_H, b - nh, x1, sx1, NULL, INK_VOCAB, INK_LM_HALF_N, &lbv, &lbi);
        }
        #pragma omp critical
        { if (lbv > best_v) { best_v = lbv; best_i = lbi; } }
      }
      argmax_out[0] = best_i;
      e->t_lm += ink_now_s() - t0;
      return;
    }

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < 2 * nh; ++b) {
      if (b < nh) ink_vnni_unified_b128_m1(e->cb_u32, s0, e->lm_head_0.w_sum, e->lm_head_0.rs, e->lm_head_0.sv, INK_LM_HALF_N, INK_H, b, x0, sx0, all_l, 0, 0, NULL, NULL);
      else        ink_vnni_unified_b128_m1(e->cb_u32, s1, e->lm_head_1.w_sum, e->lm_head_1.rs, e->lm_head_1.sv, INK_LM_HALF_N, INK_H, b - nh, x1, sx1, all_l + INK_LM_HALF_N, 0, 0, NULL, NULL);
    }
    const __m512 inv_cap = _mm512_set1_ps(1.0f / INK_LOGIT_CAP);
    const __m512 cap = _mm512_set1_ps(INK_LOGIT_CAP);
    int v = 0;
    for (; v + 16 <= INK_VOCAB; v += 16)
      _mm512_storeu_ps(logits_out + v, _mm512_mul_ps(ink_fast_tanh_avx512(_mm512_mul_ps(_mm512_load_ps(all_l + v), inv_cap)), cap));
    for (; v < INK_VOCAB; ++v) logits_out[v] = tanhf(all_l[v] * (1.0f / INK_LOGIT_CAP)) * INK_LOGIT_CAP;
    int best_i = 0; float best_v = -1e30f;
    for (int i = 0; i < INK_VOCAB; ++i) if (logits_out[i] > best_v) { best_v = logits_out[i]; best_i = i; }
    argmax_out[0] = best_i;
    e->t_lm += ink_now_s() - t0;
    return;
  }

  // Batched M = 2..8: ONE read of lm_head computes all M users/draft positions simultaneously!
  float sx0[8], sx1[8];
  uint8_t x0[8 * INK_H] __attribute__((aligned(64)));
  uint8_t x1[8 * INK_H] __attribute__((aligned(64)));

  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for (int tm = 0; tm < 2 * M; ++tm) {
      int which = tm / M, m = tm % M;
      if (which == 0) ink_quant_x_vnni_1(e, final_hs + (size_t)m * INK_H, e->lm_head_0.su, INK_H, &sx0[m], x0 + (size_t)m * INK_H, NULL);
      else            ink_quant_x_vnni_1(e, final_hs + (size_t)m * INK_H, e->lm_head_1.su, INK_H, &sx1[m], x1 + (size_t)m * INK_H, NULL);
    }

    if (M <= 4) {
      #pragma omp for schedule(static)
      for (int b = 0; b < 2 * nh; ++b) {
        if (b < nh) ink_vnni_unified_b128_dispatch(e->cb_u32, s0, e->lm_head_0.w_sum, e->lm_head_0.rs, e->lm_head_0.sv, INK_LM_HALF_N, INK_H, b, x0, INK_H, sx0, M, full_v, all_l);
        else        ink_vnni_unified_b128_dispatch(e->cb_u32, s1, e->lm_head_1.w_sum, e->lm_head_1.rs, e->lm_head_1.sv, INK_LM_HALF_N, INK_H, b - nh, x1, INK_H, sx1, M, full_v, all_l + INK_LM_HALF_N);
      }
    } else {
      // M = 5..8: L2-fused b128 reads 173 MB lm_head ONCE (instead of twice!) and runs 6x4 inline-ASM VNNI!
      int tid = omp_get_thread_num();
      int8_t* w_loc = e->w_vnni_buf + (size_t)tid * 196608;
      int32_t* y_loc = e->y_i32_pf + (size_t)tid * (INK_MAX_CHUNK * 128);
      #pragma omp for schedule(dynamic, 4)
      for (int b = 0; b < 2 * nh; ++b) {
        if (b < nh) ink_l2_fused_b128(e, s0, NULL, INK_LM_HALF_N, INK_H, e->lm_head_0.w_sum, e->lm_head_0.rs, e->lm_head_0.sv, b,      x0, sx0, M, full_v, all_l, w_loc, y_loc);
        else        ink_l2_fused_b128(e, s1, NULL, INK_LM_HALF_N, INK_H, e->lm_head_1.w_sum, e->lm_head_1.rs, e->lm_head_1.sv, b - nh, x1, sx1, M, full_v, all_l + INK_LM_HALF_N, w_loc, y_loc);
      }
    }

    #pragma omp for schedule(static)
    for (int m = 0; m < M; ++m) {
      const float* src_m = all_l + (size_t)m * full_v;
      int best_i = 0; float best_v = -1e30f;
      if (logits_out) {
        float* dst_m = logits_out + (size_t)m * INK_VOCAB;
        const __m512 inv_cap = _mm512_set1_ps(1.0f / INK_LOGIT_CAP);
        const __m512 cap = _mm512_set1_ps(INK_LOGIT_CAP);
        int v = 0;
        for (; v + 16 <= INK_VOCAB; v += 16)
          _mm512_storeu_ps(dst_m + v, _mm512_mul_ps(ink_fast_tanh_avx512(_mm512_mul_ps(_mm512_loadu_ps(src_m + v), inv_cap)), cap));
        for (; v < INK_VOCAB; ++v) dst_m[v] = tanhf(src_m[v] * (1.0f / INK_LOGIT_CAP)) * INK_LOGIT_CAP;
        for (int i = 0; i < INK_VOCAB; ++i) if (dst_m[i] > best_v) { best_v = dst_m[i]; best_i = i; }
      } else {
        for (int i = 0; i < INK_VOCAB; ++i) if (src_m[i] > best_v) { best_v = src_m[i]; best_i = i; }
      }
      argmax_out[m] = best_i;
    }
  }
  e->t_lm += ink_now_s() - t0;
}

// =========================================================================
// Core 48-Logical-Layer Backbone Runner
// =========================================================================
static void ink_run_backbone(
    ink_engine_t* e, const int32_t* token_ids, int mc,
    const int* tok_slots, const int* tok_pos, int is_batch, int record_spec_hist,
    int compute_all_outputs, // 0 = only last token (mc-1), 1 = all mc tokens!
    float* final_hs_out
) {
  float* h_cur = e->h_cur;
  float* h_nxt = e->h_nxt;
  const uint16_t* block_states[8];
  int nb = 0;

  #pragma omp parallel for schedule(static) if(mc >= 8)
  for (int m = 0; m < mc; ++m) {
    int tid = token_ids[m];
    const uint16_t* row = e->embed_bf16 + (size_t)tid * INK_H;
    float tmp[INK_H] __attribute__((aligned(64)));
    for (int i = 0; i < INK_H; i += 16) {
      __m256i bv = _mm256_loadu_si256((const __m256i*)(row + i));
      _mm512_store_ps(tmp + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16)));
    }
    rmsnorm_weighted(tmp, e->embed_norm, h_cur + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
  }

  // Pre-norm helper: norms block_states ONCE into BF16 when saved (2x less BlockAttnRes DRAM traffic!)
  #define RUN_L(l_idx, c_idx, p_blks, n_pb, p_h, has_msg) do { \
    const uint16_t* _nh_in = NULL; \
    if ((l_idx) % INK_BLOCK_SZ == 0) { \
      uint16_t* _dst_b = e->blk_pool[nb]; \
      _Pragma("omp parallel for schedule(static) if(mc >= 4)") \
      for (int _m = 0; _m < mc; ++_m) \
        unweighted_rmsnorm_bf16(h_cur + (size_t)_m * INK_H, _dst_b + (size_t)_m * INK_H, INK_H, INK_RMS_EPS); \
      _nh_in = _dst_b; \
    } \
    ink_run_layer_ex(e, (l_idx), (c_idx), mc, tok_slots, tok_pos, is_batch, record_spec_hist, \
                     h_cur, _nh_in, block_states, nb, (p_blks), (n_pb), (p_h), (has_msg), h_nxt); \
    if ((l_idx) % INK_BLOCK_SZ == 0) { \
      block_states[nb] = e->blk_pool[nb]; \
      nb++; \
    } \
    float* _sw = h_cur; h_cur = h_nxt; h_nxt = _sw; \
  } while(0)

  for (int l = 0; l < INK_LOOP_START; ++l) RUN_L(l, l, NULL, 0, NULL, 0);
  #pragma omp parallel for schedule(static) if(mc >= 32)
  for (int m = 0; m < mc; ++m) memcpy(e->pre_loop_h + (size_t)m * INK_H, h_cur + (size_t)m * INK_H, INK_H * sizeof(float));
  int pre_loop_nb = nb;

  for (int l = INK_LOOP_START; l < INK_LOOP_END; ++l) RUN_L(l, l, NULL, 0, NULL, 0);

  for (int pass = 1; pass < INK_LOOP_PASSES; ++pass) {
    int n_pb = nb - (pre_loop_nb + 1);
    #pragma omp parallel for schedule(static) if(mc >= 8)
    for (int m = 0; m < mc; ++m) {
      if (n_pb > 0) memcpy(e->prev_pass_blk + (size_t)m * INK_H, block_states[pre_loop_nb + 1] + (size_t)m * INK_H, INK_H * sizeof(uint16_t));
      unweighted_rmsnorm_bf16(h_cur + (size_t)m * INK_H, e->prev_pass_h + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
      memcpy(h_cur + (size_t)m * INK_H, e->pre_loop_h + (size_t)m * INK_H, INK_H * sizeof(float));
    }
    nb = pre_loop_nb;
    const uint16_t* p_blks[1] = { e->prev_pass_blk };
    int cache_base = INK_N_LAYERS + (pass - 1) * (INK_LOOP_END - INK_LOOP_START);
    for (int l = INK_LOOP_START; l < INK_LOOP_END; ++l)
      RUN_L(l, cache_base + (l - INK_LOOP_START), p_blks, n_pb, e->prev_pass_h, 1);
  }

  for (int l = INK_LOOP_END; l < INK_N_LAYERS; ++l) RUN_L(l, l, NULL, 0, NULL, 0);
  #undef RUN_L

  if (final_hs_out) {
    if (e->n_segs_cur > 1) {
      for (int si = 0; si < e->n_segs_cur; ++si) {
        int m_last = e->seg_m0_cur[si] + e->seg_len_cur[si] - 1;
        const uint16_t* last_blks[8];
        for (int b = 0; b < nb; ++b) last_blks[b] = block_states[b] + (size_t)m_last * INK_H;
        float* fouts[1] = { final_hs_out + (size_t)si * INK_H };
        ink_block_attn_res_pn_bf16(last_blks, nb, h_cur + (size_t)m_last * INK_H, NULL, e->output_query_bf16, 1, 1, fouts);
        rmsnorm_weighted(fouts[0], e->final_norm, fouts[0], INK_H, INK_RMS_EPS);
      }
    } else if (compute_all_outputs) {
      float* fouts[1] = { final_hs_out };
      ink_block_attn_res_pn_bf16(block_states, nb, h_cur, NULL, e->output_query_bf16, 1, mc, fouts);
      for (int m = 0; m < mc; ++m)
        rmsnorm_weighted(final_hs_out + (size_t)m * INK_H, e->final_norm, final_hs_out + (size_t)m * INK_H, INK_H, INK_RMS_EPS);
    } else {
      const uint16_t* last_blks[8];
      for (int b = 0; b < nb; ++b) last_blks[b] = block_states[b] + (size_t)(mc - 1) * INK_H;
      float* fouts[1] = { final_hs_out };
      ink_block_attn_res_pn_bf16(last_blks, nb, h_cur + (size_t)(mc - 1) * INK_H, NULL, e->output_query_bf16, 1, 1, fouts);
      rmsnorm_weighted(final_hs_out, e->final_norm, final_hs_out, INK_H, INK_RMS_EPS);
    }
  }
}

// =========================================================================
// Public Inference Entry Points: Prefill Slot, Continuous Batch B=1..8, Spec M=8!
// =========================================================================
// Prefill with up to INK_MAX_SNAPS=8 simultaneous zero-overhead mid-chunk ShortConv snapshots!
// Caller provides sorted ascending snap_rel_pos[0..n_snaps-1] (each 1..M tokens processed) and snap_conv_out[0..n_snaps-1]!
int ink_engine_prefill_slot_snaps(
    void* handle, int slot, const int32_t* token_ids, int M,
    int compute_logits, float* logits_out, float* final_h_out,
    int n_snaps, const int32_t* snap_rel_pos, void* const* snap_conv_out
) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (!e || slot < 0 || slot >= INK_MAX_SLOTS || M <= 0) return -1;
  ink_slot_t* sl = &e->slots[slot];
  if (sl->pos + M > e->max_seq) return -1;
  if (n_snaps < 0) n_snaps = 0;
  if (n_snaps > INK_MAX_SNAPS) n_snaps = INK_MAX_SNAPS;

  int32_t argmax_last = 0;
  int tok_slots[INK_MAX_CHUNK], tok_pos[INK_MAX_CHUNK];
  for (int off = 0; off < M; off += INK_MAX_CHUNK) {
    int mc = M - off; if (mc > INK_MAX_CHUNK) mc = INK_MAX_CHUNK;
    int start_pos = sl->pos;
    int is_final = (off + mc == M);
    for (int m = 0; m < mc; ++m) { tok_slots[m] = slot; tok_pos[m] = start_pos + m; }

    int nc = 0;
    if (n_snaps > 0 && snap_rel_pos && snap_conv_out) {
      for (int si = 0; si < n_snaps && nc < INK_MAX_SNAPS; ++si) {
        int rp = snap_rel_pos[si];
        if (snap_conv_out[si] && rp > off && rp <= off + mc) {
          e->snap_m_cur[nc] = (rp - off) - 1;
          e->snap_conv_dst[nc] = (float*)snap_conv_out[si];
          nc++;
        }
      }
    }
    e->n_snaps_cur = nc;
    e->n_segs_cur = 0;

    float final_h[INK_H] __attribute__((aligned(64)));
    int need_out = (is_final && (compute_logits || logits_out || final_h_out)) ? 1 : 0;
    ink_run_backbone(e, token_ids + off, mc, tok_slots, tok_pos, 0, 0, 0, need_out ? final_h : NULL);
    e->n_snaps_cur = 0;
    sl->pos += mc;

    if (is_final) {
      if (final_h_out) memcpy(final_h_out, final_h, INK_H * sizeof(float));
      if (compute_logits || logits_out)
        ink_run_lm_head_batch(e, final_h, 1, logits_out, &argmax_last);
    }
  }
  return argmax_last;
}

// Wave 6C-1: True Multi-Slot Batched Prefill!
// Packs 2..8 independent pending requests (sum(seg_lens) <= INK_MAX_CHUNK=2048) into ONE forward pass,
// reading all dense weights, all 128 MoE experts, and the 173 MB LM head ONCE for the whole burst!
// 0.000000 bit-exact with independent single-slot prefills (per-segment ShortConv, paged INT8 KV, and snapshots)!
int ink_engine_prefill_multi_slot(
    void* handle, int n_segs, const int32_t* seg_slots, const int32_t* seg_lens,
    const int32_t* token_ids_flat, int compute_logits, float* logits_out, int32_t* argmax_out,
    const int32_t* seg_n_snaps, const int32_t* snap_rel_pos_flat, void* const* snap_conv_out_flat
) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (!e || n_segs <= 0 || n_segs > INK_MAX_SLOTS || !seg_slots || !seg_lens || !token_ids_flat) return -1;
  if (n_segs == 1) {
    int n_sn = seg_n_snaps ? seg_n_snaps[0] : 0;
    int am = ink_engine_prefill_slot_snaps(
        handle, seg_slots[0], token_ids_flat, seg_lens[0], compute_logits, logits_out, NULL,
        n_sn, snap_rel_pos_flat, snap_conv_out_flat);
    if (am < 0) return -1;
    if (argmax_out) argmax_out[0] = am;
    return 0;
  }

  int total_M = 0;
  int seen_slot[INK_MAX_SLOTS]; memset(seen_slot, 0, sizeof(seen_slot));
  int tok_slots[INK_MAX_CHUNK], tok_pos[INK_MAX_CHUNK];
  int snap_cursor = 0;

  for (int si = 0; si < n_segs; ++si) {
    int s = seg_slots[si], slen = seg_lens[si];
    if (s < 0 || s >= INK_MAX_SLOTS || seen_slot[s] || slen <= 0) return -1;
    if (total_M + slen > INK_MAX_CHUNK) return -1;
    ink_slot_t* sl = &e->slots[s];
    if (sl->pos + slen > e->max_seq) return -1;
    seen_slot[s] = 1;

    e->seg_slot_cur[si] = s;
    e->seg_m0_cur[si]   = total_M;
    e->seg_len_cur[si]  = slen;
    for (int dm = 0; dm < slen; ++dm) {
      tok_slots[total_M + dm] = s;
      tok_pos[total_M + dm]   = sl->pos + dm;
    }

    int n_req_sn = seg_n_snaps ? seg_n_snaps[si] : 0;
    if (n_req_sn < 0) n_req_sn = 0;
    int nc = 0;
    if (n_req_sn > 0 && snap_rel_pos_flat && snap_conv_out_flat) {
      for (int k = 0; k < n_req_sn; ++k) {
        int rp = snap_rel_pos_flat[snap_cursor + k];
        void* dst = snap_conv_out_flat[snap_cursor + k];
        if (dst && rp > 0 && rp <= slen && nc < INK_MAX_SNAPS) {
          e->seg_snap_m_cur[si][nc]   = rp - 1;
          e->seg_snap_dst_cur[si][nc] = (float*)dst;
          nc++;
        }
      }
    }
    snap_cursor += n_req_sn;
    e->seg_n_snaps_cur[si] = nc;
    total_M += slen;
  }

  e->n_snaps_cur = 0;
  e->n_segs_cur  = n_segs;
  float final_hs[INK_MAX_SLOTS * INK_H] __attribute__((aligned(64)));
  int need_out = (compute_logits || logits_out || argmax_out) ? 1 : 0;
  ink_run_backbone(e, token_ids_flat, total_M, tok_slots, tok_pos, 0, 0, 0, need_out ? final_hs : NULL);
  e->n_segs_cur = 0;

  for (int si = 0; si < n_segs; ++si) e->slots[seg_slots[si]].pos += seg_lens[si];

  if (compute_logits || logits_out) {
    int32_t am_tmp[INK_MAX_SLOTS];
    ink_run_lm_head_batch(e, final_hs, n_segs, logits_out, argmax_out ? argmax_out : am_tmp);
  }
  return 0;
}

int ink_engine_prefill_slot_snap(
    void* handle, int slot, const int32_t* token_ids, int M,
    int compute_logits, float* logits_out, float* final_h_out,
    int snap_rel_pos, void* snap_conv_out
) {
  if (snap_conv_out && snap_rel_pos > 0) {
    int32_t rp[1] = { snap_rel_pos };
    void* dst[1] = { snap_conv_out };
    return ink_engine_prefill_slot_snaps(handle, slot, token_ids, M, compute_logits, logits_out, final_h_out, 1, rp, dst);
  }
  return ink_engine_prefill_slot_snaps(handle, slot, token_ids, M, compute_logits, logits_out, final_h_out, 0, NULL, NULL);
}

int ink_engine_prefill_slot(
    void* handle, int slot, const int32_t* token_ids, int M,
    int compute_logits, float* logits_out, float* final_h_out
) {
  return ink_engine_prefill_slot_snap(handle, slot, token_ids, M, compute_logits, logits_out, final_h_out, 0, NULL);
}

// True Continuous Batching: steps B=1..8 independent slots in ONE forward pass!
int ink_engine_step_batch(
    void* handle, const int32_t* slot_ids, const int32_t* token_ids, int B,
    float* logits_out, int32_t* argmax_out
) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (!e || B <= 0 || B > INK_MAX_SLOTS) return -1;
  int tok_slots[8], tok_pos[8];
  for (int b = 0; b < B; ++b) {
    int s = slot_ids[b];
    if (s < 0 || s >= INK_MAX_SLOTS || e->slots[s].pos >= e->max_seq) return -1;
    tok_slots[b] = s;
    tok_pos[b] = e->slots[s].pos;
  }
  e->n_snaps_cur = 0;
  e->n_segs_cur  = 0;
  float final_hs[8 * INK_H] __attribute__((aligned(64)));
  ink_run_backbone(e, token_ids, B, tok_slots, tok_pos, 1, 0, 1, final_hs);
  for (int b = 0; b < B; ++b) e->slots[slot_ids[b]].pos += 1;
  ink_run_lm_head_batch(e, final_hs, B, logits_out, argmax_out);
  return 0;
}

// Lossless M=1..8 Speculative Verify on a single slot with exact ShortConv rollback history!
int ink_engine_step_slot_m8(
    void* handle, int slot, const int32_t* token_ids, int K,
    float* logits_out, int32_t* argmax_out
) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (!e || slot < 0 || slot >= INK_MAX_SLOTS || K <= 0 || K > 8) return -1;
  ink_slot_t* sl = &e->slots[slot];
  if (sl->pos + K > e->max_seq) return -1;
  e->n_snaps_cur = 0;
  e->n_segs_cur  = 0;
  e->spec_slot = slot;
  e->spec_old_pos = sl->pos;

  int tok_slots[8], tok_pos[8];
  for (int k = 0; k < K; ++k) { tok_slots[k] = slot; tok_pos[k] = sl->pos + k; }

  float final_hs[8 * INK_H] __attribute__((aligned(64)));
  ink_run_backbone(e, token_ids, K, tok_slots, tok_pos, 0, 1, 1, final_hs);
  sl->pos += K; // caller will call ink_engine_spec_commit(e, slot, n_accept) to finalize!
  ink_run_lm_head_batch(e, final_hs, K, logits_out, argmax_out);
  return 0;
}

// Legacy single-sequence wrapper (uses slot 0)
int ink_engine_forward(
    void* handle, const int32_t* token_ids, int M,
    float* logits_out, float* final_h_out
) {
  return ink_engine_prefill_slot(handle, 0, token_ids, M, 1, logits_out, final_h_out);
}

void ink_engine_get_stats_ex(
    void* handle, double* t_dense, double* t_attn, double* t_moe,
    double* t_lm, double* t_misc, double* t_npu, long long* dispatches
) {
  ink_engine_t* e = (ink_engine_t*)handle;
  if (t_dense) *t_dense = e->t_dense;
  if (t_attn)  *t_attn  = e->t_attn;
  if (t_moe)   *t_moe   = e->t_moe;
  if (t_lm)    *t_lm    = e->t_lm;
  if (t_misc)  *t_misc  = e->t_misc;
  if (t_npu)   *t_npu   = e->t_npu;
  if (dispatches) *dispatches = e->npu_dispatches;
}
