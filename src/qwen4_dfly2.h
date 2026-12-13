#pragma once
// Q5.2: Pure-C Zen 5 AVX-512 DFly2 Speculative Drafter (HFD2 v2, Q4_g32 native, 116.14 MiB, 0 B draft KV)
// Single-stream 144-byte 4-row-tiled packed Q4_g32 layout + single persistent 16-thread OMP region across all K steps.
// Cross-attends directly to target Qwen4-35B-SO4 INT8 QSA KV at src_qsa_ords = [3, 6, 9] (L15, L27, L39).
// Hard guardrails (#42/#43):
//   1. Do NOT add +1.0 to .hfd q_norm (already folded in weights).
//   2. Keep native Q4_g32 (never re-quantize to Q4_g128).
//   3. Feed post-final_hc collapsed [2048] (e->sc_in -> sl->dfly2_last_h) + target embed_tokens.
//   4. Cap cross-attention window to 64 sinks + last 2048 tokens (6.28 MiB L3-resident).

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q4_DFLY2_MAX_LAYERS 4
#define Q4_DFLY2_SINK       64
#define Q4_DFLY2_RECENT     2048
#define Q4_DFLY2_WIN        (Q4_DFLY2_SINK + Q4_DFLY2_RECENT)
#define Q4_DFLY2_TILE_BYTES 144  // 16 B (8 x fp16 scales for 4 rows x 2 groups) + 128 B (4 rows x 32 B nibbles)

typedef struct {
  int in_f;
  int out_f;
  // Single contiguous stream: [out_f / 4][in_f / 64][144 B]
  uint8_t* packed;
} q4_dfly2_mat_t;

typedef struct {
  float* attn_norm;  // [H]
  float* q_norm;     // [head_dim] (NO +1.0! already folded)
  float* ffn_norm;   // [H]
  q4_dfly2_mat_t q_proj;     // [q_heads*head_dim, H]
  q4_dfly2_mat_t o_proj;     // [H, q_heads*head_dim]
  q4_dfly2_mat_t gate_proj;  // [F, H]
  q4_dfly2_mat_t up_proj;    // [F, H]
  q4_dfly2_mat_t down_proj;  // [H, F]
} q4_dfly2_layer_t;

typedef struct {
  int loaded;
  int enabled;
  int H;
  int n_layers;
  int q_heads;
  int kv_heads;
  int head_dim;
  int ffn_dim;
  int sub_vocab;
  int q_grp;
  int src_ords[4];
  int32_t* sub_to_full;   // [sub_vocab]
  float* pre_fc_norm_h;   // [H]
  float* pre_fc_norm_e;   // [H]
  q4_dfly2_mat_t fc_hidden;  // [H, H]
  q4_dfly2_mat_t fc_embed;   // [H, H]
  q4_dfly2_layer_t layers[Q4_DFLY2_MAX_LAYERS];
  float* final_norm;      // [H]
  q4_dfly2_mat_t flash_head; // [sub_vocab, H]
  // Reusable 64B-aligned scratch buffers (allocated once at load)
  float*  sc_x;           // [H]
  float*  sc_xn;          // [H]
  float*  sc_emb;         // [H]
  float*  sc_q;           // [q_heads * head_dim] (4096)
  float*  sc_ao;          // [q_heads * head_dim] (4096)
  float*  sc_gate;        // [ffn_dim] (3072)
  int8_t* sc_xq;          // [4096]
  float*  sc_xsc;         // [128]
  float*  sc_xcorr;       // [128]
  double prof[4];         // 0=fc_s, 1=attn_s, 2=ffn_s, 3=head_s
} q4_dfly2_t;

static int q4_dfly2_read_f32(FILE* f, float** dst, int n) {
  float* p = (float*)aligned_alloc(64, (((size_t)n * sizeof(float)) + 63) & ~(size_t)63);
  if (!p) return -1;
  if (fread(p, sizeof(float), (size_t)n, f) != (size_t)n) { free(p); return -2; }
  *dst = p;
  return 0;
}

static int q4_dfly2_read_q4(FILE* f, q4_dfly2_mat_t* m, int in_f, int out_f) {
  if ((in_f & 63) != 0 || (out_f & 3) != 0) return -10;
  m->in_f = in_f;
  m->out_f = out_f;
  const size_t qw_b = (size_t)out_f * (size_t)(in_f / 2);
  const size_t sc_b = (size_t)out_f * (size_t)(in_f / 32) * sizeof(uint16_t);
  uint8_t*  raw_qw = (uint8_t*)malloc(qw_b);
  uint16_t* raw_sc = (uint16_t*)malloc(sc_b);
  if (!raw_qw || !raw_sc) { free(raw_qw); free(raw_sc); return -11; }
  if (fread(raw_qw, 1, qw_b, f) != qw_b || fread(raw_sc, 1, sc_b, f) != sc_b) {
    free(raw_qw); free(raw_sc); return -12;
  }

  const int n4 = out_f / 4;
  const int n64 = in_f / 64;
  const size_t tot_b = (size_t)n4 * (size_t)n64 * Q4_DFLY2_TILE_BYTES;
  m->packed = (uint8_t*)((tot_b >= (2u << 20)) ? q4_alloc_huge(tot_b) : aligned_alloc(64, (tot_b + 63) & ~(size_t)63));
  if (!m->packed) { free(raw_qw); free(raw_sc); return -13; }

  const size_t qw_stride = (size_t)(in_f / 2);
  const size_t sc_stride = (size_t)(in_f / 32);
  #pragma omp parallel for schedule(static)
  for (int b = 0; b < n4; ++b) {
    uint8_t* dst_b = m->packed + (size_t)b * (size_t)n64 * Q4_DFLY2_TILE_BYTES;
    for (int g = 0; g < n64; ++g) {
      uint8_t* tp = dst_b + (size_t)g * Q4_DFLY2_TILE_BYTES;
      uint16_t* sp_out = (uint16_t*)tp;
      uint8_t*  qp_out = tp + 16;
      for (int rr = 0; rr < 4; ++rr) {
        const int r = b * 4 + rr;
        const uint16_t* sc_r = raw_sc + (size_t)r * sc_stride + (size_t)g * 2;
        sp_out[2 * rr + 0] = sc_r[0];
        sp_out[2 * rr + 1] = sc_r[1];
        const uint8_t* src_g = raw_qw + (size_t)r * qw_stride + (size_t)g * 32;
        uint8_t u[64];
        for (int j = 0; j < 32; ++j) {
          uint8_t bv = src_g[j];
          u[2 * j]     = (uint8_t)(bv & 0x0Fu);
          u[2 * j + 1] = (uint8_t)(bv >> 4);
        }
        uint8_t* dp = qp_out + rr * 32;
        for (int k = 0; k < 32; ++k) {
          dp[k] = (uint8_t)(u[k] | (uint8_t)(u[k + 32] << 4));
        }
      }
    }
  }
  free(raw_qw);
  free(raw_sc);
  return 0;
}

static void q4_dfly2_free_mat(q4_dfly2_mat_t* m) {
  free(m->packed); m->packed = NULL;
}

static void q4_dfly2_free(q4_dfly2_t* df) {
  if (!df) return;
  free(df->sub_to_full);
  free(df->pre_fc_norm_h);
  free(df->pre_fc_norm_e);
  q4_dfly2_free_mat(&df->fc_hidden);
  q4_dfly2_free_mat(&df->fc_embed);
  for (int l = 0; l < Q4_DFLY2_MAX_LAYERS; ++l) {
    free(df->layers[l].attn_norm);
    free(df->layers[l].q_norm);
    free(df->layers[l].ffn_norm);
    q4_dfly2_free_mat(&df->layers[l].q_proj);
    q4_dfly2_free_mat(&df->layers[l].o_proj);
    q4_dfly2_free_mat(&df->layers[l].gate_proj);
    q4_dfly2_free_mat(&df->layers[l].up_proj);
    q4_dfly2_free_mat(&df->layers[l].down_proj);
  }
  free(df->final_norm);
  q4_dfly2_free_mat(&df->flash_head);
  free(df->sc_x); free(df->sc_xn); free(df->sc_emb);
  free(df->sc_q); free(df->sc_ao); free(df->sc_gate);
  free(df->sc_xq); free(df->sc_xsc); free(df->sc_xcorr);
  memset(df, 0, sizeof(*df));
}

// Plain RMSNorm (NO +1.0! Used for all DFly2 .hfd norms including q_norm per Guardrail #42)
static inline void q4_dfly2_rmsnorm(const float* x, const float* w, float* out, int n) {
  __m512 vss = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    __m512 vx = _mm512_loadu_ps(x + i);
    vss = _mm512_fmadd_ps(vx, vx, vss);
  }
  float inv = 1.0f / sqrtf(_mm512_reduce_add_ps(vss) / (float)n + 1e-6f);
  __m512 vinv = _mm512_set1_ps(inv);
  for (int i = 0; i < n; i += 16) {
    __m512 vx = _mm512_loadu_ps(x + i);
    __m512 vw = _mm512_loadu_ps(w + i);
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
  }
}

// Quantize x[in_f] per 32-element group into int8 [-127, 127], xsc[g], and xcorr[g] = -8 * xsc[g] * sum(xq)
static inline void q4_dfly2_quant_x(const float* x, int in_f, int8_t* xq, float* xsc, float* xcorr) {
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const int ng = in_f / 32;
  for (int g = 0; g < ng; ++g) {
    const float* xg = x + g * 32;
    __m512 v0 = _mm512_loadu_ps(xg);
    __m512 v1 = _mm512_loadu_ps(xg + 16);
    float am = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(v0, absm), _mm512_and_ps(v1, absm)));
    float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    __m512 vinv = _mm512_set1_ps(inv);
    __m512i i0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vinv), vlo), vhi));
    __m512i i1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vinv), vlo), vhi));
    _mm_storeu_si128((__m128i*)(xq + g * 32),      _mm512_cvtepi32_epi8(i0));
    _mm_storeu_si128((__m128i*)(xq + g * 32 + 16), _mm512_cvtepi32_epi8(i1));
    int sum = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
    xsc[g] = sc;
    xcorr[g] = -8.0f * sc * (float)sum;
  }
}

// Single-stream 144B/tile AVX-512 VNNI Q4_g32 4-row matvec (1 DRAM stream per core, 8 fp16 scales in 1 vcvtph2ps!)
static inline void q4_dfly2_matvec_tile4(
    const q4_dfly2_mat_t* m, const int8_t* xq, const float* xsc, const float* xcorr,
    int b4, float out4[4]
) {
  const int n64 = m->in_f / 64;
  const uint8_t* tp = m->packed + (size_t)b4 * (size_t)n64 * Q4_DFLY2_TILE_BYTES;
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  const __m512i z512 = _mm512_setzero_si512();
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

  for (int g = 0; g < n64; ++g, tp += Q4_DFLY2_TILE_BYTES) {
    _mm_prefetch((const char*)(tp + 4 * Q4_DFLY2_TILE_BYTES), _MM_HINT_T0);
    const __m512i vx = _mm512_load_si512((const void*)(xq + g * 64));
    const float xs_a = xsc[2 * g], xs_b = xsc[2 * g + 1];
    const float xc_a = xcorr[2 * g], xc_b = xcorr[2 * g + 1];

    float ws[8] __attribute__((aligned(32)));
    _mm256_store_ps(ws, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)tp)));
    const uint8_t* qp = tp + 16;

    #define DFLY2_T4_ROW(RR, ACC, BIAS) do { \
      __m256i pk = _mm256_loadu_si256((const __m256i*)(qp + (RR) * 32)); \
      __m256i lo = _mm256_and_si256(pk, mask0f); \
      __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f); \
      __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1); \
      __m512i dp = _mm512_dpbusd_epi32(z512, wu, vx); \
      float wsa = ws[2 * (RR) + 0], wsb = ws[2 * (RR) + 1]; \
      __m512 vsc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(wsa * xs_a)), \
                                      _mm256_set1_ps(wsb * xs_b), 1); \
      (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), vsc, (ACC)); \
      (BIAS) += wsa * xc_a + wsb * xc_b; \
    } while (0)

    DFLY2_T4_ROW(0, a0, b0);
    DFLY2_T4_ROW(1, a1, b1);
    DFLY2_T4_ROW(2, a2, b2);
    DFLY2_T4_ROW(3, a3, b3);
    #undef DFLY2_T4_ROW
  }
  out4[0] = _mm512_reduce_add_ps(a0) + b0;
  out4[1] = _mm512_reduce_add_ps(a1) + b1;
  out4[2] = _mm512_reduce_add_ps(a2) + b2;
  out4[3] = _mm512_reduce_add_ps(a3) + b3;
}

// Helper: online softmax accumulation over a contiguous KV range [t0, t1)
static inline void q4_dfly2_attn_range(
    const __m512i q0, const __m512i q1, const __m512i q2, const __m512i q3,
    const float q_sc_s, const __m512 vqsc, const q4_kv_head_view_t* kv,
    int t0, int t1, __m512 out_r[16], float* m_max_p, float* l_sum_p
) {
  float m_max = *m_max_p, l_sum = *l_sum_p;
  int t = t0;
  for (; t + 16 <= t1; t += 16) {
    __m512 vsc = q4_kv_scores16_vnni(q0, q1, q2, q3, vqsc,
                                     kv->kq + (size_t)t * Q4_QSA_D, kv->ksc + t, kv->ksum + t);
    float blk_max = _mm512_reduce_max_ps(vsc);
    if (blk_max > m_max) {
      float corr = expf(m_max - blk_max);
      l_sum *= corr;
      __m512 vc = _mm512_set1_ps(corr);
      for (int i = 0; i < 16; ++i) out_r[i] = _mm512_mul_ps(out_r[i], vc);
      m_max = blk_max;
    }
    __m512 vw16 = q4_fast_exp_avx512(_mm512_sub_ps(vsc, _mm512_set1_ps(m_max)));
    l_sum += _mm512_reduce_add_ps(vw16);
    float w16[16] __attribute__((aligned(64)));
    _mm512_store_ps(w16, _mm512_mul_ps(vw16, _mm512_loadu_ps(kv->vsc + t)));
    for (int j = 0; j < 16; ++j) {
      const int8_t* vt = kv->vq + (size_t)(t + j) * Q4_QSA_D;
      __m512 vw = _mm512_set1_ps(w16[j]);
      for (int i = 0; i < 16; ++i) {
        out_r[i] = _mm512_fmadd_ps(
            vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vt + i * 16)))), out_r[i]);
      }
    }
  }
  for (; t < t1; ++t) {
    const int8_t* vt = kv->vq + (size_t)t * Q4_QSA_D;
    float sc = q4_kv_dot1_vnni(q0, q1, q2, q3, q_sc_s,
                               kv->kq + (size_t)t * Q4_QSA_D, kv->ksc[t], kv->ksum[t]);
    if (sc > m_max) {
      float corr = expf(m_max - sc);
      l_sum = l_sum * corr + 1.0f;
      __m512 vc = _mm512_set1_ps(corr);
      __m512 vvsc = _mm512_set1_ps(kv->vsc[t]);
      for (int i = 0; i < 16; ++i) {
        out_r[i] = _mm512_fmadd_ps(
            vvsc, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vt + i * 16)))),
            _mm512_mul_ps(out_r[i], vc));
      }
      m_max = sc;
    } else {
      float w = expf(sc - m_max);
      l_sum += w;
      __m512 vw = _mm512_set1_ps(w * kv->vsc[t]);
      for (int i = 0; i < 16; ++i) {
        out_r[i] = _mm512_fmadd_ps(
            vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vt + i * 16)))), out_r[i]);
      }
    }
  }
  *m_max_p = m_max;
  *l_sum_p = l_sum;
}

// Persistent single-OMP K-step DFly2 drafter (ZERO OpenMP fork/join overhead between layers or K steps!)
static int q4_dfly2_draft_fused(
    q4_engine_t* e, q4_slot_t* sl, const float* h_init, int64_t tok_init, int pos0, int K,
    float min_margin, int64_t* draft_out, float* h_last_out, float* logits48_out
) {
  q4_dfly2_t* df = (q4_dfly2_t*)e->dfly2_ctx;
  const int H = df->H;
  const int kv_len = sl->seq_len;
  const int n_t = omp_get_max_threads();
  const int n_thr = (n_t > 16) ? 16 : n_t;

  float h_cur[Q4_H] __attribute__((aligned(64)));
  memcpy(h_cur, h_init, (size_t)H * sizeof(float));

  int8_t  xq_e[Q4_H] __attribute__((aligned(64)));
  float   xsc_e[64]  __attribute__((aligned(64)));
  float   xcr_e[64]  __attribute__((aligned(64)));

  float t_best1[16], t_best2[16];
  int   t_idx1[16];
  int64_t tok_cur = tok_init;
  int n_draft = 0;
  int stop_flag = 0;

  #pragma omp parallel num_threads(n_thr)
  {
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();

    for (int k = 0; k < K; ++k) {
      if (stop_flag) break;
      const float *rc = NULL, *rs = NULL;
      q4_get_rope(e, sl, pos0 + k, &rc, &rs);

      double t0 = 0.0;
      if (tid == 0) {
        t0 = q4_now_s();
        int64_t tc = (tok_cur >= 0 && tok_cur < Q4_VOCAB) ? tok_cur : 0;
        bf16_to_f32_vec(e->embed_bf16 + (size_t)tc * Q4_H, df->sc_emb, H);
        q4_dfly2_rmsnorm(h_cur, df->pre_fc_norm_h, df->sc_xn, H);
        q4_dfly2_quant_x(df->sc_xn, H, df->sc_xq, df->sc_xsc, df->sc_xcorr);
      }
      if (tid == (nth > 1 ? 1 : 0)) {
        // Note: tid==0 already wrote df->sc_emb only if nth==1, so do emb norm+quant after barrier if nth>1
      }
      #pragma omp barrier
      if (tid == 0) {
        q4_dfly2_rmsnorm(df->sc_emb, df->pre_fc_norm_e, df->sc_xn, H);
        q4_dfly2_quant_x(df->sc_xn, H, xq_e, xsc_e, xcr_e);
      }
      #pragma omp barrier

      // 1) Fused fc_hidden(h) + fc_embed(e) in ONE pass (512 4-row tiles)
      {
        const int n4 = H / 4;
        const int b0 = (n4 * tid) / nth, b1 = (n4 * (tid + 1)) / nth;
        for (int b = b0; b < b1; ++b) {
          float oh[4], oe[4];
          q4_dfly2_matvec_tile4(&df->fc_hidden, df->sc_xq, df->sc_xsc, df->sc_xcorr, b, oh);
          q4_dfly2_matvec_tile4(&df->fc_embed,  xq_e,      xsc_e,      xcr_e,      b, oe);
          df->sc_x[b * 4 + 0] = oh[0] + oe[0];
          df->sc_x[b * 4 + 1] = oh[1] + oe[1];
          df->sc_x[b * 4 + 2] = oh[2] + oe[2];
          df->sc_x[b * 4 + 3] = oh[3] + oe[3];
        }
      }
      #pragma omp barrier
      if (tid == 0) df->prof[0] += (q4_now_s() - t0);

      // 2) 3 Dense Cross-QSA Layers
      for (int l = 0; l < df->n_layers; ++l) {
        const q4_dfly2_layer_t* L = &df->layers[l];
        const int qidx = df->src_ords[l];
        double ta0 = 0.0;
        if (tid == 0) {
          ta0 = q4_now_s();
          q4_dfly2_rmsnorm(df->sc_x, L->attn_norm, df->sc_xn, H);
          q4_dfly2_quant_x(df->sc_xn, H, df->sc_xq, df->sc_xsc, df->sc_xcorr);
        }
        #pragma omp barrier

        // q_proj (1024 4-row tiles)
        {
          const int n4 = (df->q_heads * df->head_dim) / 4;
          const int b0 = (n4 * tid) / nth, b1 = (n4 * (tid + 1)) / nth;
          for (int b = b0; b < b1; ++b) {
            float o[4];
            q4_dfly2_matvec_tile4(&L->q_proj, df->sc_xq, df->sc_xsc, df->sc_xcorr, b, o);
            df->sc_q[b * 4 + 0] = o[0]; df->sc_q[b * 4 + 1] = o[1];
            df->sc_q[b * 4 + 2] = o[2]; df->sc_q[b * 4 + 3] = o[3];
          }
        }
        #pragma omp barrier

        // 16-head Cross-QSA directly against target SO4 INT8 KV (1.00 head/core on 16 threads!)
        for (int h = tid; h < df->q_heads; h += nth) {
          float qh[Q4_QSA_D] __attribute__((aligned(64)));
          q4_dfly2_rmsnorm(df->sc_q + (size_t)h * Q4_QSA_D, L->q_norm, qh, Q4_QSA_D);
          q4_apply_neox_rope(qh, rc, rs);
          uint8_t q_u8[Q4_QSA_D] __attribute__((aligned(64)));
          float q_sc_s = 0.0f;
          q4_kv_quant_q_u8_256(qh, 0.0625f, q_u8, &q_sc_s);
          __m512i q0 = _mm512_load_si512((const void*)(q_u8 +   0));
          __m512i q1 = _mm512_load_si512((const void*)(q_u8 +  64));
          __m512i q2 = _mm512_load_si512((const void*)(q_u8 + 128));
          __m512i q3 = _mm512_load_si512((const void*)(q_u8 + 192));
          __m512 vqsc = _mm512_set1_ps(q_sc_s);
          q4_kv_head_view_t kv = q4_slot_kv_view(sl, e->max_seq, qidx, h >> 3);

          __m512 out_r[16];
          for (int i = 0; i < 16; ++i) out_r[i] = _mm512_setzero_ps();
          float m_max = -1e30f, l_sum = 0.0f;
          if (kv_len <= Q4_DFLY2_WIN) {
            q4_dfly2_attn_range(q0, q1, q2, q3, q_sc_s, vqsc, &kv, 0, kv_len, out_r, &m_max, &l_sum);
          } else {
            q4_dfly2_attn_range(q0, q1, q2, q3, q_sc_s, vqsc, &kv, 0, Q4_DFLY2_SINK, out_r, &m_max, &l_sum);
            q4_dfly2_attn_range(q0, q1, q2, q3, q_sc_s, vqsc, &kv, kv_len - Q4_DFLY2_RECENT, kv_len, out_r, &m_max, &l_sum);
          }
          __m512 vinv = _mm512_set1_ps(1.0f / (l_sum + 1e-12f));
          float* dst = df->sc_ao + (size_t)h * Q4_QSA_D;
          for (int i = 0; i < 16; ++i) _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(out_r[i], vinv));
          // Quantize this head's 8 groups of 32 directly in L1 -> ZERO serial quant_x before o_proj!
          q4_dfly2_quant_x(dst, Q4_QSA_D, df->sc_xq + h * Q4_QSA_D, df->sc_xsc + h * 8, df->sc_xcorr + h * 8);
        }
        #pragma omp barrier

        // o_proj residual add (512 4-row tiles)
        {
          const int n4 = H / 4;
          const int b0 = (n4 * tid) / nth, b1 = (n4 * (tid + 1)) / nth;
          for (int b = b0; b < b1; ++b) {
            float o[4];
            q4_dfly2_matvec_tile4(&L->o_proj, df->sc_xq, df->sc_xsc, df->sc_xcorr, b, o);
            df->sc_x[b * 4 + 0] += o[0]; df->sc_x[b * 4 + 1] += o[1];
            df->sc_x[b * 4 + 2] += o[2]; df->sc_x[b * 4 + 3] += o[3];
          }
        }
        #pragma omp barrier
        double ta1 = 0.0;
        if (tid == 0) {
          ta1 = q4_now_s();
          df->prof[1] += (ta1 - ta0);
          q4_dfly2_rmsnorm(df->sc_x, L->ffn_norm, df->sc_xn, H);
          q4_dfly2_quant_x(df->sc_xn, H, df->sc_xq, df->sc_xsc, df->sc_xcorr);
        }
        #pragma omp barrier

        // Fused gate + up + SwiGLU (768 4-row tiles)
        {
          const int n4 = df->ffn_dim / 4;
          const int b0 = (n4 * tid) / nth, b1 = (n4 * (tid + 1)) / nth;
          for (int b = b0; b < b1; ++b) {
            float og[4], ou[4];
            q4_dfly2_matvec_tile4(&L->gate_proj, df->sc_xq, df->sc_xsc, df->sc_xcorr, b, og);
            q4_dfly2_matvec_tile4(&L->up_proj,   df->sc_xq, df->sc_xsc, df->sc_xcorr, b, ou);
            for (int j = 0; j < 4; ++j) {
              float g = og[j];
              df->sc_gate[b * 4 + j] = (g / (1.0f + expf(-g))) * ou[j];
            }
          }
        }
        #pragma omp barrier
        if (tid == 0) {
          q4_dfly2_quant_x(df->sc_gate, df->ffn_dim, df->sc_xq, df->sc_xsc, df->sc_xcorr);
        }
        #pragma omp barrier

        // down_proj residual add (512 4-row tiles)
        {
          const int n4 = H / 4;
          const int b0 = (n4 * tid) / nth, b1 = (n4 * (tid + 1)) / nth;
          for (int b = b0; b < b1; ++b) {
            float o[4];
            q4_dfly2_matvec_tile4(&L->down_proj, df->sc_xq, df->sc_xsc, df->sc_xcorr, b, o);
            df->sc_x[b * 4 + 0] += o[0]; df->sc_x[b * 4 + 1] += o[1];
            df->sc_x[b * 4 + 2] += o[2]; df->sc_x[b * 4 + 3] += o[3];
          }
        }
        #pragma omp barrier
        if (tid == 0) df->prof[2] += (q4_now_s() - ta1);
      }

      // 3) Final norm + fused FlashHead-48K argmax
      double th0 = 0.0;
      if (tid == 0) {
        th0 = q4_now_s();
        memcpy(h_cur, df->sc_x, (size_t)H * sizeof(float));
        q4_dfly2_rmsnorm(h_cur, df->final_norm, df->sc_xn, H);
        q4_dfly2_quant_x(df->sc_xn, H, df->sc_xq, df->sc_xsc, df->sc_xcorr);
      }
      #pragma omp barrier
      {
        const int n4 = df->sub_vocab / 4;
        const int b0 = (n4 * tid) / nth, b1 = (n4 * (tid + 1)) / nth;
        float lb1 = -1e30f, lb2 = -1e30f;
        int   li1 = 0;
        for (int b = b0; b < b1; ++b) {
          float o[4];
          q4_dfly2_matvec_tile4(&df->flash_head, df->sc_xq, df->sc_xsc, df->sc_xcorr, b, o);
          if (logits48_out && k == K - 1) {
            logits48_out[b * 4 + 0] = o[0]; logits48_out[b * 4 + 1] = o[1];
            logits48_out[b * 4 + 2] = o[2]; logits48_out[b * 4 + 3] = o[3];
          }
          for (int j = 0; j < 4; ++j) {
            if (o[j] > lb1) { lb2 = lb1; lb1 = o[j]; li1 = b * 4 + j; }
            else if (o[j] > lb2) { lb2 = o[j]; }
          }
        }
        t_best1[tid] = lb1; t_best2[tid] = lb2; t_idx1[tid] = li1;
      }
      #pragma omp barrier
      if (tid == 0) {
        float g1 = -1e30f, g2 = -1e30f;
        int gi = 0;
        for (int i = 0; i < nth; ++i) {
          if (t_best1[i] > g1) { g2 = (g1 > t_best2[i]) ? g1 : t_best2[i]; g1 = t_best1[i]; gi = t_idx1[i]; }
          else if (t_best1[i] > g2) { g2 = t_best1[i]; }
        }
        int32_t pred = df->sub_to_full[gi];
        if (draft_out) draft_out[n_draft] = (int64_t)pred;
        n_draft++;
        tok_cur = (int64_t)pred;
        df->prof[3] += (q4_now_s() - th0);
        if (min_margin > 0.0f && (g1 - g2) < min_margin) stop_flag = 1;
      }
      #pragma omp barrier
    }
  }

  if (h_last_out) memcpy(h_last_out, h_cur, (size_t)H * sizeof(float));
  return n_draft;
}

static int32_t q4_dfly2_step_core(
    q4_engine_t* e, q4_slot_t* sl, const float* h_in, int64_t tok_id, int pos,
    float* h_out, float* logits48_out, float* out_margin
) {
  (void)out_margin;
  int64_t d1 = 0;
  q4_dfly2_draft_fused(e, sl, h_in, tok_id, pos, 1, 0.0f, &d1, h_out, logits48_out);
  return (int32_t)d1;
}

static int q4_dfly2_load_file(q4_dfly2_t* df, const char* path) {
  if (!df || !path) return -1;
  q4_dfly2_free(df);
  FILE* f = fopen(path, "rb");
  if (!f) return -2;

  struct {
    char magic[4];
    uint32_t ver, H, n_layers, q_heads, kv_heads, head_dim, ffn_dim, sub_vocab, q_grp;
    int32_t s0, s1, s2, s3;
  } hdr;
  if (fread(&hdr, sizeof(hdr), 1, f) != 1) { fclose(f); return -3; }
  if (memcmp(hdr.magic, "HFD2", 4) != 0 || hdr.ver != 2 || hdr.H != Q4_H ||
      hdr.n_layers == 0 || hdr.n_layers > Q4_DFLY2_MAX_LAYERS ||
      hdr.q_heads != Q4_QSA_NQ || hdr.kv_heads != Q4_QSA_NKV ||
      hdr.head_dim != Q4_QSA_D || hdr.q_grp != 32) {
    fclose(f);
    return -4;
  }

  df->H = (int)hdr.H;
  df->n_layers = (int)hdr.n_layers;
  df->q_heads = (int)hdr.q_heads;
  df->kv_heads = (int)hdr.kv_heads;
  df->head_dim = (int)hdr.head_dim;
  df->ffn_dim = (int)hdr.ffn_dim;
  df->sub_vocab = (int)hdr.sub_vocab;
  df->q_grp = (int)hdr.q_grp;
  df->src_ords[0] = hdr.s0; df->src_ords[1] = hdr.s1;
  df->src_ords[2] = hdr.s2; df->src_ords[3] = hdr.s3;

  df->sub_to_full = (int32_t*)aligned_alloc(64, (((size_t)df->sub_vocab * sizeof(int32_t)) + 63) & ~(size_t)63);
  if (!df->sub_to_full || fread(df->sub_to_full, sizeof(int32_t), (size_t)df->sub_vocab, f) != (size_t)df->sub_vocab) {
    fclose(f); q4_dfly2_free(df); return -5;
  }

  int rc = 0;
  rc |= q4_dfly2_read_f32(f, &df->pre_fc_norm_h, df->H);
  rc |= q4_dfly2_read_f32(f, &df->pre_fc_norm_e, df->H);
  rc |= q4_dfly2_read_q4(f, &df->fc_hidden, df->H, df->H);
  rc |= q4_dfly2_read_q4(f, &df->fc_embed,  df->H, df->H);
  for (int l = 0; l < df->n_layers && rc == 0; ++l) {
    q4_dfly2_layer_t* L = &df->layers[l];
    const int qdim = df->q_heads * df->head_dim;
    rc |= q4_dfly2_read_f32(f, &L->attn_norm, df->H);
    rc |= q4_dfly2_read_f32(f, &L->q_norm,    df->head_dim);
    rc |= q4_dfly2_read_f32(f, &L->ffn_norm,  df->H);
    rc |= q4_dfly2_read_q4(f, &L->q_proj,    df->H, qdim);
    rc |= q4_dfly2_read_q4(f, &L->o_proj,    qdim, df->H);
    rc |= q4_dfly2_read_q4(f, &L->gate_proj, df->H, df->ffn_dim);
    rc |= q4_dfly2_read_q4(f, &L->up_proj,   df->H, df->ffn_dim);
    rc |= q4_dfly2_read_q4(f, &L->down_proj, df->ffn_dim, df->H);
  }
  rc |= q4_dfly2_read_f32(f, &df->final_norm, df->H);
  rc |= q4_dfly2_read_q4(f, &df->flash_head, df->H, df->sub_vocab);
  fclose(f);
  if (rc != 0) { q4_dfly2_free(df); return -6; }

  df->sc_x     = (float*) aligned_alloc(64, (size_t)df->H * 4);
  df->sc_xn    = (float*) aligned_alloc(64, (size_t)df->H * 4);
  df->sc_emb   = (float*) aligned_alloc(64, (size_t)df->H * 4);
  df->sc_q     = (float*) aligned_alloc(64, (size_t)(df->q_heads * df->head_dim) * 4);
  df->sc_ao    = (float*) aligned_alloc(64, (size_t)(df->q_heads * df->head_dim) * 4);
  df->sc_gate  = (float*) aligned_alloc(64, (size_t)df->ffn_dim * 4);
  df->sc_xq    = (int8_t*)aligned_alloc(64, 4096);
  df->sc_xsc   = (float*) aligned_alloc(64, 128 * 4);
  df->sc_xcorr = (float*) aligned_alloc(64, 128 * 4);
  df->loaded = 1;
  df->enabled = 1;
  return 0;
}
