#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <immintrin.h>
#include <omp.h>

// Precompute exact sum_k W_i8[n,k] for unified AIE2P SO4-3.00 slab [N, K]
void wsum_unified_c(const uint8_t* slab, const uint32_t* cb_u32, int32_t* w_sum, int N, int K) {
  int n_passes = N / 512;
  int k_tiles = K / 64;
  const __m512i vzero = _mm512_setzero_si512();

  #pragma omp parallel for schedule(static)
  for (int blk = 0; blk < 16 * n_passes; ++blk) {
    int col_i = blk >> 1;
    int nh = blk & 1;
    int col = col_i / n_passes;
    int np = col_i % n_passes;
    int col_np = col * n_passes + np;
    int n_base = (np * 8 + col) * 64 + nh * 32;
    const uint8_t* p_col_np = slab + (size_t)col_np * (size_t)k_tiles * 1536;
    int32_t sums[32];
    memset(sums, 0, sizeof(sums));
    for (int io = 0; io < k_tiles; ++io) {
      const uint8_t* p_nh = p_col_np + ((size_t)io * 2 + (size_t)nh) * 768;
      for (int kp = 0; kp < 4; ++kp) {
        const uint8_t* p = p_nh + (size_t)kp * 192;
        for (int hi = 0; hi < 2; ++hi) {
          const uint8_t* b64 = p + hi * 64;
          const uint8_t* sgn32 = p + 128 + hi * 32;
          uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
          for (int ns = 0; ns < 4; ++ns) {
            uint32_t tmp[16] __attribute__((aligned(64)));
            const uint8_t* bp = b64 + ns * 16;
            for (int t = 0; t < 16; ++t) {
              uint32_t cur = (uint32_t)bp[t];
              tmp[t] = cb_u32[prev | cur];
              prev = (cur & 7u) << 8;
            }
            uint64_t m64; memcpy(&m64, sgn32 + ns * 8, 8);
            __m512i w = _mm512_mask_sub_epi8(_mm512_load_si512((const void*)tmp), (__mmask64)m64, vzero, _mm512_load_si512((const void*)tmp));
            int8_t wb[64] __attribute__((aligned(64)));
            _mm512_store_si512((void*)wb, w);
            for (int k8 = 0; k8 < 8; ++k8)
              for (int n8 = 0; n8 < 8; ++n8)
                sums[ns * 8 + n8] += (int32_t)wb[k8 * 8 + n8];
          }
        }
      }
    }
    memcpy(w_sum + n_base, sums, 32 * sizeof(int32_t));
  }
}

// Precompute exact sum_k W_i8[n,k] for compact 256-row tail [nb8, 8, 96B]
void wsum_tail256_c(const uint8_t* tail, const uint32_t* cb_u32, int32_t* w_sum, int K) {
  int nb8 = K / 8;
  const __m512i vzero = _mm512_setzero_si512();
  #pragma omp parallel for schedule(static)
  for (int ni = 0; ni < 8; ++ni) {
    int32_t sums[32];
    memset(sums, 0, sizeof(sums));
    for (int kb = 0; kb < nb8; ++kb) {
      const uint8_t* blk = tail + ((size_t)kb * 8 + ni) * 96;
      const uint8_t* b64 = blk;
      const uint8_t* sgn32 = blk + 64;
      uint32_t prev = (uint32_t)(b64[63] & 7u) << 8;
      for (int ns = 0; ns < 4; ++ns) {
        uint32_t tmp[16] __attribute__((aligned(64)));
        const uint8_t* bp = b64 + ns * 16;
        for (int t = 0; t < 16; ++t) {
          uint32_t cur = (uint32_t)bp[t];
          tmp[t] = cb_u32[prev | cur];
          prev = (cur & 7u) << 8;
        }
        uint64_t m64; memcpy(&m64, sgn32 + ns * 8, 8);
        __m512i w0 = _mm512_load_si512((const void*)tmp);
        __m512i w = _mm512_mask_sub_epi8(w0, (__mmask64)m64, vzero, w0);
        int8_t wb[64] __attribute__((aligned(64)));
        _mm512_store_si512((void*)wb, w);
        for (int k8 = 0; k8 < 8; ++k8)
          for (int n8 = 0; n8 < 8; ++n8)
            sums[ns * 8 + n8] += (int32_t)wb[k8 * 8 + n8];
      }
    }
    memcpy(w_sum + ni * 32, sums, 32 * sizeof(int32_t));
  }
}
