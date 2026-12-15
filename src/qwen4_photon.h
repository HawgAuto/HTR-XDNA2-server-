#pragma once
// Q6.2: Pure-C Zen 5 AVX-512 PHOTON v3 (HFP5) Mode-A + PHOTON-DSA Prefill Accelerator
// Strictly opt-in (--photon-adapter / HTR_PHOTON_ADAPTER); zero impact on exact 1x prefill when disabled.
// Preserves FP32 GDN SSM state (#14/#26/#38) and writes directly into SO4's INT8 QSA KV + idx_comp_k!

#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

#define Q4_PHOTON_H         2048
#define Q4_PHOTON_S         4
#define Q4_PHOTON_C         8
#define Q4_PHOTON_NGDN      30
#define Q4_PHOTON_NQSA      10
#define Q4_PHOTON_GDN_NV    32
#define Q4_PHOTON_SKIP_OUT  1152
#define Q4_PHOTON_MAX_WIN   15360  // 320 * 48 tokens -> M_c = 1920 <= Q4_MAX_LO_M (8192)!
#define Q4_PHOTON_SKIP_TILE 256    // Multiple of 8 & 4, fits cleanly in L2 cache

typedef struct {
  char     magic[4];
  uint32_t version;
  uint32_t hidden_size;
  uint32_t num_streams;
  uint32_t compress_factor;
  uint32_t chunk_gate_dim;
  uint32_t chunk_refine_dim;
  uint32_t skip_hidden_dim;
  uint32_t skip_out_dim;
  uint32_t num_gdn_layers;
  uint32_t num_qsa_layers;
} q4_photon_hdr_t;

typedef struct {
  float decay_mult[Q4_PHOTON_GDN_NV];
  float beta_bias[Q4_PHOTON_GDN_NV];
  float v_scale[Q4_PHOTON_GDN_NV];
  float c_eff[Q4_PHOTON_GDN_NV];
} q4_photon_gdn_gate_t;

typedef struct {
  int    skip_hidden;       // 1536 (v3) or 1024 (v2)
  int    is_v3;
  float* norm_w;            // [8 * 2048] (v3) or [2048] (v2)
  float* pos_bias;          // [8 * 2048] (v3) or NULL
  float* conv_w;            // [4 * 2048] (v3) or NULL
  float* diff_w;            // [2048]     (v3) or NULL
  float  coarse_alpha[24];  // [8 * 3]: (ak, av, ai)
  // Zen 5 AVX-512 INT8 VNNI packed weights: [N/16][K/4][16][4]
  int8_t*  w1_vnni;         // [SH * H]
  float*   w1_sc;           // [SH]
  int32_t* w1_sum;          // [SH]
  int8_t*  w2_vnni;         // [SO * SH]
  float*   w2_sc;           // [SO]
  int32_t* w2_sum;          // [SO]
} q4_photon_skip_layer_t;

typedef struct {
  q4_photon_hdr_t        hdr;
  int                    is_v3;
  int                    fast_rmspool;
  float                  collapse_w[Q4_PHOTON_S];
  q4_photon_gdn_gate_t   gdn_gates[Q4_PHOTON_NGDN];
  q4_photon_skip_layer_t qsa_skip[Q4_PHOTON_NQSA];
  size_t                 ram_bytes;
  // Reusable scratch buffers
  float*                 sc_hbar;     // [Q4_PHOTON_MAX_WIN * Q4_PHOTON_H]
  float*                 sc_hcoarse;  // [(Q4_PHOTON_MAX_WIN / 8) * 4 * Q4_PHOTON_H]
  float*                 sc_hmean;    // [(Q4_PHOTON_MAX_WIN / 8) * Q4_PHOTON_H] (Spec Q14.3: 80x fewer Skip-KV reads!)
  float*                 sc_mtp_chunk;// [512 * 4 * Q4_PHOTON_H] (Spec Q14.1: eliminates 503 MiB per-prefill alloc/memset!)
  float*                 sc_gdn_bak;  // [30 * 32 * 128 * 128] (Spec Q14.4: persistent 60 MiB DSA GDN backup!)
  float                  prev_k_raw[512];
  float                  prev_v_raw[512];
  float                  prev_idxk_raw[128];
  int                    prev_valid;
  uint8_t*               sc_xu8;      // [Q4_PHOTON_SKIP_TILE * Q4_PHOTON_H]
  float*                 sc_xsc;      // [Q4_PHOTON_SKIP_TILE]
  float*                 sc_mid;      // [Q4_PHOTON_SKIP_TILE * 1536]
  uint8_t*               sc_mu8;      // [Q4_PHOTON_SKIP_TILE * 1536]
  float*                 sc_msc;      // [Q4_PHOTON_SKIP_TILE]
  float*                 sc_skip_out; // [Q4_PHOTON_SKIP_TILE * Q4_PHOTON_SKIP_OUT]
  // Telemetry (last prefill)
  double                 last_ms_front;
  double                 last_ms_stage1;
  double                 last_ms_stage2;
  double                 last_ms_skipkv;
  double                 last_ms_dsa;
  double                 last_ms_tail;
  int                    last_n_mid;
  int                    last_dsa_toks;
  int                    last_dsa_islands;
} q4_photon_t;

static inline float q4_ph_fp16_to_f32(uint16_t h) {
  return _cvtsh_ss(h);
}

static inline void* q4_ph_alloc64(size_t bytes) {
  size_t sz = (bytes + 63u) & ~(size_t)63u;
  if (sz == 0) sz = 64;
  void* p = aligned_alloc(64, sz);
  if (p) memset(p, 0, sz);
  return p;
}

static int q4_ph_read_exact(FILE* f, void* dst, size_t bytes) {
  return (fread(dst, 1, bytes, f) == bytes) ? 0 : -1;
}

// Pack row-major FP16 [N, K] into Zen 5 AVX-512 VNNI [N/16, K/4, 16, 4] symmetric INT8 + per-row scale & wsum
static int q4_ph_pack_fp16_to_vnni(
    const uint16_t* w_f16, int N, int K,
    int8_t** out_vnni, float** out_sc, int32_t** out_sum
) {
  if ((N & 15) != 0 || (K & 3) != 0) return -1;
  int8_t*  vnni = (int8_t*) q4_ph_alloc64((size_t)N * (size_t)K);
  float*   sc   = (float*)  q4_ph_alloc64((size_t)N * sizeof(float));
  int32_t* wsum = (int32_t*)q4_ph_alloc64((size_t)N * sizeof(int32_t));
  if (!vnni || !sc || !wsum) { free(vnni); free(sc); free(wsum); return -1; }

  #pragma omp parallel for schedule(static)
  for (int nb = 0; nb < N / 16; ++nb) {
    int8_t row_q[16][2048];
    for (int r = 0; r < 16; ++r) {
      int n = nb * 16 + r;
      const uint16_t* wr = w_f16 + (size_t)n * (size_t)K;
      float amax = 0.0f;
      for (int k = 0; k < K; ++k) {
        float v = fabsf(q4_ph_fp16_to_f32(wr[k]));
        if (v > amax) amax = v;
      }
      float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      sc[n] = s;
      int32_t sum = 0;
      for (int k = 0; k < K; ++k) {
        int q = (int)lrintf(q4_ph_fp16_to_f32(wr[k]) * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        row_q[r][k] = (int8_t)q;
        sum += q;
      }
      wsum[n] = sum;
    }
    int8_t* dst = vnni + (size_t)nb * (size_t)(K / 4) * 64;
    for (int kb = 0; kb < K / 4; ++kb) {
      int8_t* d = dst + (size_t)kb * 64;
      for (int r = 0; r < 16; ++r) {
        d[r * 4 + 0] = row_q[r][kb * 4 + 0];
        d[r * 4 + 1] = row_q[r][kb * 4 + 1];
        d[r * 4 + 2] = row_q[r][kb * 4 + 2];
        d[r * 4 + 3] = row_q[r][kb * 4 + 3];
      }
    }
  }
  *out_vnni = vnni;
  *out_sc   = sc;
  *out_sum  = wsum;
  return 0;
}

static void q4_photon_free(q4_photon_t* ph) {
  if (!ph) return;
  for (int q = 0; q < Q4_PHOTON_NQSA; ++q) {
    free(ph->qsa_skip[q].norm_w);
    free(ph->qsa_skip[q].pos_bias);
    free(ph->qsa_skip[q].conv_w);
    free(ph->qsa_skip[q].diff_w);
    free(ph->qsa_skip[q].w1_vnni);
    free(ph->qsa_skip[q].w1_sc);
    free(ph->qsa_skip[q].w1_sum);
    free(ph->qsa_skip[q].w2_vnni);
    free(ph->qsa_skip[q].w2_sc);
    free(ph->qsa_skip[q].w2_sum);
  }
  free(ph->sc_hbar);
  free(ph->sc_hcoarse);
  free(ph->sc_hmean);
  free(ph->sc_mtp_chunk);
  free(ph->sc_gdn_bak);
  free(ph->sc_xu8);
  free(ph->sc_xsc);
  free(ph->sc_mid);
  free(ph->sc_mu8);
  free(ph->sc_msc);
  free(ph->sc_skip_out);
  free(ph);
}

static q4_photon_t* q4_photon_load(const char* path) {
  if (!path || !path[0]) return NULL;
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "[PHOTON] Failed to open adapter file: %s\n", path);
    return NULL;
  }
  q4_photon_t* ph = (q4_photon_t*)calloc(1, sizeof(q4_photon_t));
  if (!ph) { fclose(f); return NULL; }

  if (q4_ph_read_exact(f, &ph->hdr, sizeof(q4_photon_hdr_t)) != 0) {
    fprintf(stderr, "[PHOTON] Truncated header in %s\n", path);
    fclose(f); q4_photon_free(ph); return NULL;
  }
  int is_hfp4 = (memcmp(ph->hdr.magic, "HFP4", 4) == 0 && ph->hdr.version == 1);
  int is_hfp5 = (memcmp(ph->hdr.magic, "HFP5", 4) == 0 && ph->hdr.version == 2);
  if ((!is_hfp4 && !is_hfp5) ||
      ph->hdr.hidden_size != Q4_PHOTON_H ||
      ph->hdr.num_streams != Q4_PHOTON_S ||
      ph->hdr.compress_factor != Q4_PHOTON_C ||
      ph->hdr.skip_out_dim != Q4_PHOTON_SKIP_OUT ||
      ph->hdr.num_gdn_layers != Q4_PHOTON_NGDN ||
      ph->hdr.num_qsa_layers != Q4_PHOTON_NQSA) {
    fprintf(stderr, "[PHOTON] Unsupported/invalid header in %s (magic=%.4s ver=%u H=%u S=%u C=%u SO=%u ngdn=%u nqsa=%u)\n",
            path, ph->hdr.magic, ph->hdr.version, ph->hdr.hidden_size, ph->hdr.num_streams,
            ph->hdr.compress_factor, ph->hdr.skip_out_dim, ph->hdr.num_gdn_layers, ph->hdr.num_qsa_layers);
    fclose(f); q4_photon_free(ph); return NULL;
  }
  ph->is_v3 = is_hfp5;

  const size_t H  = ph->hdr.hidden_size;
  const size_t S  = ph->hdr.num_streams;
  const size_t C  = ph->hdr.compress_factor;
  const size_t GD = ph->hdr.chunk_gate_dim;
  const size_t RD = ph->hdr.chunk_refine_dim;
  const size_t SH = ph->hdr.skip_hidden_dim;
  const size_t SO = ph->hdr.skip_out_dim;

  // 1. Chunker weights (check whether fast_rmspool == 1)
  if (q4_ph_read_exact(f, ph->collapse_w, S * sizeof(float)) != 0) goto fail;
  {
    size_t tmp_cap = (RD * H > SH * H ? RD * H : SH * H) * sizeof(uint16_t);
    if (tmp_cap < H * sizeof(float)) tmp_cap = H * sizeof(float);
    uint8_t* tmp = (uint8_t*)malloc(tmp_cap);
    if (!tmp) goto fail;
    int any_nz = 0;
    if (q4_ph_read_exact(f, tmp, H * sizeof(float)) != 0) { free(tmp); goto fail; }
    if (q4_ph_read_exact(f, tmp, GD * H * sizeof(uint16_t)) != 0) { free(tmp); goto fail; }
    for (size_t i = 0; i < GD * H * sizeof(uint16_t); ++i) if (tmp[i]) { any_nz = 1; break; }
    if (q4_ph_read_exact(f, tmp, S * GD * sizeof(uint16_t)) != 0) { free(tmp); goto fail; }
    if (!any_nz) for (size_t i = 0; i < S * GD * sizeof(uint16_t); ++i) if (tmp[i]) { any_nz = 1; break; }
    if (q4_ph_read_exact(f, tmp, S * C * sizeof(float)) != 0) { free(tmp); goto fail; }
    for (int s = 0; s < 4; ++s) {
      if (q4_ph_read_exact(f, tmp, H * sizeof(float)) != 0) { free(tmp); goto fail; }
      if (q4_ph_read_exact(f, tmp, RD * H * sizeof(uint16_t)) != 0) { free(tmp); goto fail; }
      if (!any_nz) for (size_t i = 0; i < RD * H * sizeof(uint16_t); ++i) if (tmp[i]) { any_nz = 1; break; }
      if (q4_ph_read_exact(f, tmp, H * RD * sizeof(uint16_t)) != 0) { free(tmp); goto fail; }
      if (!any_nz) for (size_t i = 0; i < H * RD * sizeof(uint16_t); ++i) if (tmp[i]) { any_nz = 1; break; }
    }
    free(tmp);
    ph->fast_rmspool = !any_nz;
    if (!ph->fast_rmspool) {
      fprintf(stderr, "[PHOTON] WARNING: non-zero chunker MLP detected; only fast_rmspool v3 path is implemented!\n");
    }
  }

  // 2. 30x GDN Coarse Jump-Step Gates
  for (int l = 0; l < Q4_PHOTON_NGDN; ++l) {
    if (q4_ph_read_exact(f, ph->gdn_gates[l].decay_mult, Q4_PHOTON_GDN_NV * sizeof(float)) != 0) goto fail;
    if (q4_ph_read_exact(f, ph->gdn_gates[l].beta_bias,  Q4_PHOTON_GDN_NV * sizeof(float)) != 0) goto fail;
    if (q4_ph_read_exact(f, ph->gdn_gates[l].v_scale,    Q4_PHOTON_GDN_NV * sizeof(float)) != 0) goto fail;
    if (is_hfp5) {
      if (q4_ph_read_exact(f, ph->gdn_gates[l].c_eff, Q4_PHOTON_GDN_NV * sizeof(float)) != 0) goto fail;
    } else {
      float def_c = (l < 3) ? 1.0f : 4.4f;
      for (int h = 0; h < Q4_PHOTON_GDN_NV; ++h) ph->gdn_gates[l].c_eff[h] = def_c;
    }
  }

  // 3. 10x QSA Skip-KV MLPs -> pack w1 & w2 to Zen 5 AVX-512 INT8 VNNI
  {
    size_t max_w = (SH * H > SO * SH) ? (SH * H) : (SO * SH);
    uint16_t* w_tmp = (uint16_t*)malloc(max_w * sizeof(uint16_t));
    if (!w_tmp) goto fail;
    for (int q = 0; q < Q4_PHOTON_NQSA; ++q) {
      q4_photon_skip_layer_t* sk = &ph->qsa_skip[q];
      sk->skip_hidden = (int)SH;
      sk->is_v3 = is_hfp5;
      if (is_hfp5) {
        sk->norm_w   = (float*)q4_ph_alloc64(C * H * sizeof(float));
        sk->pos_bias = (float*)q4_ph_alloc64(C * H * sizeof(float));
        sk->conv_w   = (float*)q4_ph_alloc64(4 * H * sizeof(float));
        sk->diff_w   = (float*)q4_ph_alloc64(H * sizeof(float));
        if (!sk->norm_w || !sk->pos_bias || !sk->conv_w || !sk->diff_w) { free(w_tmp); goto fail; }
        if (q4_ph_read_exact(f, sk->norm_w,       C * H * sizeof(float)) != 0) { free(w_tmp); goto fail; }
        if (q4_ph_read_exact(f, sk->pos_bias,     C * H * sizeof(float)) != 0) { free(w_tmp); goto fail; }
        if (q4_ph_read_exact(f, sk->conv_w,       4 * H * sizeof(float)) != 0) { free(w_tmp); goto fail; }
        if (q4_ph_read_exact(f, sk->diff_w,       H * sizeof(float))     != 0) { free(w_tmp); goto fail; }
        if (q4_ph_read_exact(f, sk->coarse_alpha, C * 3 * sizeof(float)) != 0) { free(w_tmp); goto fail; }
      } else {
        sk->norm_w = (float*)q4_ph_alloc64(H * sizeof(float));
        if (!sk->norm_w) { free(w_tmp); goto fail; }
        if (q4_ph_read_exact(f, sk->norm_w, H * sizeof(float)) != 0) { free(w_tmp); goto fail; }
        for (int i = 0; i < 24; ++i) sk->coarse_alpha[i] = 1.0f;
      }
      if (q4_ph_read_exact(f, w_tmp, SH * H * sizeof(uint16_t)) != 0) { free(w_tmp); goto fail; }
      if (q4_ph_pack_fp16_to_vnni(w_tmp, (int)SH, (int)H, &sk->w1_vnni, &sk->w1_sc, &sk->w1_sum) != 0) { free(w_tmp); goto fail; }
      if (q4_ph_read_exact(f, w_tmp, SO * SH * sizeof(uint16_t)) != 0) { free(w_tmp); goto fail; }
      if (q4_ph_pack_fp16_to_vnni(w_tmp, (int)SO, (int)SH, &sk->w2_vnni, &sk->w2_sc, &sk->w2_sum) != 0) { free(w_tmp); goto fail; }
      ph->ram_bytes += (size_t)SH * H + (size_t)SO * SH + (is_hfp5 ? (21u * H * sizeof(float)) : (H * sizeof(float)));
    }
    free(w_tmp);
  }

  long cur_pos = ftell(f);
  fseek(f, 0, SEEK_END);
  long end_pos = ftell(f);
  fclose(f);
  if (cur_pos != end_pos) {
    fprintf(stderr, "[PHOTON] WARNING: %s byte mismatch read=%ld total=%ld\n", path, cur_pos, end_pos);
  }

  ph->sc_hbar      = (float*)  q4_ph_alloc64((size_t)Q4_PHOTON_MAX_WIN * Q4_PHOTON_H * sizeof(float));
  ph->sc_hcoarse   = (float*)  q4_ph_alloc64((size_t)(Q4_PHOTON_MAX_WIN / 8) * Q4_PHOTON_S * Q4_PHOTON_H * sizeof(float));
  ph->sc_hmean     = (float*)  q4_ph_alloc64((size_t)(Q4_PHOTON_MAX_WIN / 8) * Q4_PHOTON_H * sizeof(float));
  ph->sc_mtp_chunk = (float*)  q4_ph_alloc64((size_t)512 * Q4_PHOTON_S * Q4_PHOTON_H * sizeof(float));
  ph->sc_gdn_bak   = (float*)  q4_ph_alloc64((size_t)Q4_PHOTON_NGDN * 32u * 128u * 128u * sizeof(float));
  ph->sc_xu8       = (uint8_t*)q4_ph_alloc64((size_t)Q4_PHOTON_SKIP_TILE * Q4_PHOTON_H);
  ph->sc_xsc       = (float*)  q4_ph_alloc64((size_t)Q4_PHOTON_SKIP_TILE * sizeof(float));
  ph->sc_mid       = (float*)  q4_ph_alloc64((size_t)Q4_PHOTON_SKIP_TILE * SH * sizeof(float));
  ph->sc_mu8       = (uint8_t*)q4_ph_alloc64((size_t)Q4_PHOTON_SKIP_TILE * SH);
  ph->sc_msc       = (float*)  q4_ph_alloc64((size_t)Q4_PHOTON_SKIP_TILE * sizeof(float));
  ph->sc_skip_out  = (float*)  q4_ph_alloc64((size_t)Q4_PHOTON_SKIP_TILE * Q4_PHOTON_SKIP_OUT * sizeof(float));
  if (!ph->sc_hbar || !ph->sc_hcoarse || !ph->sc_hmean || !ph->sc_mtp_chunk || !ph->sc_gdn_bak ||
      !ph->sc_xu8 || !ph->sc_xsc || !ph->sc_mid || !ph->sc_mu8 || !ph->sc_msc || !ph->sc_skip_out) {
    q4_photon_free(ph);
    return NULL;
  }

  fprintf(stderr, "[PHOTON] Loaded %s C=%u from %s: %.2f MiB VNNI-INT8 weights (fast_rmspool=%d, SH=%zu, bytes=%ld)\n",
          is_hfp5 ? "v3 (HFP5)" : "v2 (HFP4)",
          ph->hdr.compress_factor, path, (double)ph->ram_bytes / (1024.0 * 1024.0),
          ph->fast_rmspool, SH, cur_pos);
  return ph;

fail:
  fprintf(stderr, "[PHOTON] Truncated/corrupt adapter file: %s\n", path);
  fclose(f);
  q4_photon_free(ph);
  return NULL;
}

// Exact Post-L2 Fast RMS-Preserving Chunker (matches photon_fast_rmspool_c8_kernel)
static void q4_photon_fast_rmspool_c8(
    const q4_photon_t* ph,
    const float* H_in,
    int win,
    float* h_bar_out,
    float* H_coarse_out,
    float* h_mean_out
) {
  const int M_c = win >> 3;
  const __m512 cw0 = _mm512_set1_ps(ph->collapse_w[0]);
  const __m512 cw1 = _mm512_set1_ps(ph->collapse_w[1]);
  const __m512 cw2 = _mm512_set1_ps(ph->collapse_w[2]);
  const __m512 cw3 = _mm512_set1_ps(ph->collapse_w[3]);
  const __m512 v8  = _mm512_set1_ps(0.125f);

  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M_c; ++m) {
    float acc[4][Q4_PHOTON_H] __attribute__((aligned(64)));
    float tsq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    memset(acc, 0, sizeof(acc));
    for (int r = 0; r < 8; ++r) {
      int t = (m << 3) + r;
      const float* base = H_in + (size_t)t * (4 * Q4_PHOTON_H);
      const float* s0 = base + 0 * Q4_PHOTON_H;
      const float* s1 = base + 1 * Q4_PHOTON_H;
      const float* s2 = base + 2 * Q4_PHOTON_H;
      const float* s3 = base + 3 * Q4_PHOTON_H;
      float* hb = h_bar_out + (size_t)t * Q4_PHOTON_H;
      __m512 q0 = _mm512_setzero_ps(), q1 = _mm512_setzero_ps();
      __m512 q2 = _mm512_setzero_ps(), q3 = _mm512_setzero_ps();
      for (int d = 0; d < Q4_PHOTON_H; d += 16) {
        __m512 v0 = _mm512_loadu_ps(s0 + d);
        __m512 v1 = _mm512_loadu_ps(s1 + d);
        __m512 v2 = _mm512_loadu_ps(s2 + d);
        __m512 v3 = _mm512_loadu_ps(s3 + d);
        __m512 col = _mm512_fmadd_ps(cw3, v3, _mm512_fmadd_ps(cw2, v2, _mm512_fmadd_ps(cw1, v1, _mm512_mul_ps(cw0, v0))));
        _mm512_store_ps(hb + d, col);
        _mm512_store_ps(acc[0] + d, _mm512_fmadd_ps(v8, v0, _mm512_load_ps(acc[0] + d)));
        _mm512_store_ps(acc[1] + d, _mm512_fmadd_ps(v8, v1, _mm512_load_ps(acc[1] + d)));
        _mm512_store_ps(acc[2] + d, _mm512_fmadd_ps(v8, v2, _mm512_load_ps(acc[2] + d)));
        _mm512_store_ps(acc[3] + d, _mm512_fmadd_ps(v8, v3, _mm512_load_ps(acc[3] + d)));
        q0 = _mm512_fmadd_ps(v0, v0, q0);
        q1 = _mm512_fmadd_ps(v1, v1, q1);
        q2 = _mm512_fmadd_ps(v2, v2, q2);
        q3 = _mm512_fmadd_ps(v3, v3, q3);
      }
      tsq[0] += 0.125f * _mm512_reduce_add_ps(q0);
      tsq[1] += 0.125f * _mm512_reduce_add_ps(q1);
      tsq[2] += 0.125f * _mm512_reduce_add_ps(q2);
      tsq[3] += 0.125f * _mm512_reduce_add_ps(q3);
    }
    for (int s = 0; s < 4; ++s) {
      __m512 vmsq = _mm512_setzero_ps();
      for (int d = 0; d < Q4_PHOTON_H; d += 16) {
        __m512 a = _mm512_load_ps(acc[s] + d);
        vmsq = _mm512_fmadd_ps(a, a, vmsq);
      }
      float msq = _mm512_reduce_add_ps(vmsq);
      float g = sqrtf(fmaxf(tsq[s], 1e-12f) / fmaxf(msq, 1e-12f));
      if (g < 1.0f) g = 1.0f;
      if (g > 2.2f) g = 2.2f;
      __m512 vg = _mm512_set1_ps(g);
      float* dst = H_coarse_out + ((size_t)m * 4 + (size_t)s) * Q4_PHOTON_H;
      for (int d = 0; d < Q4_PHOTON_H; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(acc[s] + d), vg));
      }
    }
    if (h_mean_out) {
      // Spec Q14.3: Precompute chunk mean of h_bar directly from L1D acc[0..3] (0 extra DRAM reads!)
      float* hm_dst = h_mean_out + (size_t)m * Q4_PHOTON_H;
      for (int d = 0; d < Q4_PHOTON_H; d += 16) {
        __m512 cm = _mm512_fmadd_ps(cw3, _mm512_load_ps(acc[3] + d),
                      _mm512_fmadd_ps(cw2, _mm512_load_ps(acc[2] + d),
                        _mm512_fmadd_ps(cw1, _mm512_load_ps(acc[1] + d),
                          _mm512_mul_ps(cw0, _mm512_load_ps(acc[0] + d)))));
        _mm512_store_ps(hm_dst + d, cm);
      }
    }
  }
}

// Q15.2: Zen 5 AVX-512 INT8 VNNI Tiled GEMM (in-OMP-region): Y[M, N] = X_u8[M, K] @ W_vnni[N, K]^T
// Fast path: 8x48 (24 ZMM accum + 3 W + 1 bcast = 28 ZMMs, single xm base ptr -> 0 spills, 1.70x faster, 0.000000 diff!)
static void q4_photon_vnni_gemm_in_omp(
    const uint8_t* X_u8, const float* X_sc, int M, int K,
    const int8_t* W_vnni, const float* W_sc, const int32_t* W_sum, int N,
    float* Y_out, int apply_silu
) {
  const int KB = K >> 2;
  if ((N % 48) == 0 && (M & 7) == 0) {
    const int NB3 = N / 48;
    const int MB  = M >> 3;
    const size_t w_stride = (size_t)KB * 64;
    #pragma omp for collapse(2) schedule(static)
    for (int nb3 = 0; nb3 < NB3; ++nb3) {
      for (int mb = 0; mb < MB; ++mb) {
        const int m0 = mb * 8;
        const int nb = nb3 * 3;
        const int8_t* wt0 = W_vnni + (size_t)(nb + 0) * w_stride;
        const int8_t* wt1 = wt0 + w_stride;
        const int8_t* wt2 = wt1 + w_stride;
        __m512i a00 = _mm512_setzero_si512(), a01 = a00, a02 = a00;
        __m512i a10 = a00, a11 = a00, a12 = a00;
        __m512i a20 = a00, a21 = a00, a22 = a00;
        __m512i a30 = a00, a31 = a00, a32 = a00;
        __m512i a40 = a00, a41 = a00, a42 = a00;
        __m512i a50 = a00, a51 = a00, a52 = a00;
        __m512i a60 = a00, a61 = a00, a62 = a00;
        __m512i a70 = a00, a71 = a00, a72 = a00;
        const uint8_t* xm = X_u8 + (size_t)m0 * (size_t)K;
        for (int kb = 0; kb < KB; ++kb) {
          const size_t off = (size_t)kb * 64;
          const __m512i w0 = _mm512_load_si512((const void*)(wt0 + off));
          const __m512i w1 = _mm512_load_si512((const void*)(wt1 + off));
          const __m512i w2 = _mm512_load_si512((const void*)(wt2 + off));
          const uint8_t* p = xm + (size_t)kb * 4;
          int32_t bv;
          __m512i v;
          memcpy(&bv, p + (size_t)0 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a00 = _mm512_dpbusd_epi32(a00, v, w0); a01 = _mm512_dpbusd_epi32(a01, v, w1); a02 = _mm512_dpbusd_epi32(a02, v, w2);
          memcpy(&bv, p + (size_t)1 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a10 = _mm512_dpbusd_epi32(a10, v, w0); a11 = _mm512_dpbusd_epi32(a11, v, w1); a12 = _mm512_dpbusd_epi32(a12, v, w2);
          memcpy(&bv, p + (size_t)2 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a20 = _mm512_dpbusd_epi32(a20, v, w0); a21 = _mm512_dpbusd_epi32(a21, v, w1); a22 = _mm512_dpbusd_epi32(a22, v, w2);
          memcpy(&bv, p + (size_t)3 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a30 = _mm512_dpbusd_epi32(a30, v, w0); a31 = _mm512_dpbusd_epi32(a31, v, w1); a32 = _mm512_dpbusd_epi32(a32, v, w2);
          memcpy(&bv, p + (size_t)4 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a40 = _mm512_dpbusd_epi32(a40, v, w0); a41 = _mm512_dpbusd_epi32(a41, v, w1); a42 = _mm512_dpbusd_epi32(a42, v, w2);
          memcpy(&bv, p + (size_t)5 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a50 = _mm512_dpbusd_epi32(a50, v, w0); a51 = _mm512_dpbusd_epi32(a51, v, w1); a52 = _mm512_dpbusd_epi32(a52, v, w2);
          memcpy(&bv, p + (size_t)6 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a60 = _mm512_dpbusd_epi32(a60, v, w0); a61 = _mm512_dpbusd_epi32(a61, v, w1); a62 = _mm512_dpbusd_epi32(a62, v, w2);
          memcpy(&bv, p + (size_t)7 * (size_t)K, 4); v = _mm512_set1_epi32(bv);
          a70 = _mm512_dpbusd_epi32(a70, v, w0); a71 = _mm512_dpbusd_epi32(a71, v, w1); a72 = _mm512_dpbusd_epi32(a72, v, w2);
        }
        __m512i accs[8][3] = {
          {a00, a01, a02}, {a10, a11, a12}, {a20, a21, a22}, {a30, a31, a32},
          {a40, a41, a42}, {a50, a51, a52}, {a60, a61, a62}, {a70, a71, a72}
        };
        for (int c = 0; c < 3; ++c) {
          const __m512 vws = _mm512_load_ps(W_sc + (nb + c) * 16);
          const __m512i vbias = _mm512_slli_epi32(_mm512_load_si512((const void*)(W_sum + (nb + c) * 16)), 7);
          for (int r = 0; r < 8; ++r) {
            __m512 yv = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(accs[r][c], vbias)),
                _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + r])));
            if (apply_silu) yv = q4_fast_silu_avx512(yv);
            _mm512_storeu_ps(Y_out + (size_t)(m0 + r) * (size_t)N + (nb + c) * 16, yv);
          }
        }
      }
    }
    return;
  }

  const int NB = N >> 4;
  const int MB = (M + 5) / 6;

  #pragma omp for collapse(2) schedule(static)
  for (int nb = 0; nb < NB; ++nb) {
    for (int mb = 0; mb < MB; ++mb) {
      int m0 = mb * 6;
      int bm = M - m0; if (bm > 6) bm = 6;
      const int8_t* wt = W_vnni + (size_t)nb * (size_t)KB * 64;
      const __m512 vws = _mm512_load_ps(W_sc + nb * 16);
      const __m512i vbias = _mm512_slli_epi32(_mm512_load_si512((const void*)(W_sum + nb * 16)), 7);

      if (bm == 6) {
        const uint8_t* x0 = X_u8 + (size_t)(m0 + 0) * (size_t)K;
        const uint8_t* x1 = X_u8 + (size_t)(m0 + 1) * (size_t)K;
        const uint8_t* x2 = X_u8 + (size_t)(m0 + 2) * (size_t)K;
        const uint8_t* x3 = X_u8 + (size_t)(m0 + 3) * (size_t)K;
        const uint8_t* x4 = X_u8 + (size_t)(m0 + 4) * (size_t)K;
        const uint8_t* x5 = X_u8 + (size_t)(m0 + 5) * (size_t)K;
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        for (int kb = 0; kb < KB; ++kb) {
          __m512i vw = _mm512_load_si512((const void*)(wt + (size_t)kb * 64));
          int32_t b0, b1, b2, b3, b4, b5;
          memcpy(&b0, x0 + kb * 4, 4); memcpy(&b1, x1 + kb * 4, 4);
          memcpy(&b2, x2 + kb * 4, 4); memcpy(&b3, x3 + kb * 4, 4);
          memcpy(&b4, x4 + kb * 4, 4); memcpy(&b5, x5 + kb * 4, 4);
          a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(b0), vw);
          a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32(b1), vw);
          a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32(b2), vw);
          a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32(b3), vw);
          a4 = _mm512_dpbusd_epi32(a4, _mm512_set1_epi32(b4), vw);
          a5 = _mm512_dpbusd_epi32(a5, _mm512_set1_epi32(b5), vw);
        }
        __m512 y[6];
        y[0] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a0, vbias)), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + 0])));
        y[1] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a1, vbias)), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + 1])));
        y[2] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a2, vbias)), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + 2])));
        y[3] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a3, vbias)), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + 3])));
        y[4] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a4, vbias)), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + 4])));
        y[5] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a5, vbias)), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + 5])));
        for (int dm = 0; dm < 6; ++dm) {
          if (apply_silu) y[dm] = q4_fast_silu_avx512(y[dm]);
          _mm512_storeu_ps(Y_out + (size_t)(m0 + dm) * (size_t)N + nb * 16, y[dm]);
        }
      } else {
        for (int dm = 0; dm < bm; ++dm) {
          const uint8_t* xm = X_u8 + (size_t)(m0 + dm) * (size_t)K;
          __m512i acc = _mm512_setzero_si512();
          for (int kb = 0; kb < KB; ++kb) {
            __m512i vw = _mm512_load_si512((const void*)(wt + (size_t)kb * 64));
            int32_t bv; memcpy(&bv, xm + kb * 4, 4);
            acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32(bv), vw);
          }
          __m512 yv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc, vbias)), _mm512_mul_ps(vws, _mm512_set1_ps(X_sc[m0 + dm])));
          if (apply_silu) yv = q4_fast_silu_avx512(yv);
          _mm512_storeu_ps(Y_out + (size_t)(m0 + dm) * (size_t)N + nb * 16, yv);
        }
      }
    }
  }
}

static inline void q4_photon_quant_row_u8(const float* src, int K, uint8_t* dst, float* out_sc) {
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  __m512 vmax = _mm512_setzero_ps();
  for (int k = 0; k < K; k += 16) {
    vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(src + k), absm));
  }
  float amax = _mm512_reduce_max_ps(vmax);
  float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
  *out_sc = sc;
  const __m512 vinv = _mm512_set1_ps((amax > 1e-12f) ? (127.0f / amax) : 0.0f);
  const __m512 vlo  = _mm512_set1_ps(-127.0f);
  const __m512 vhi  = _mm512_set1_ps(127.0f);
  const __m128i v128 = _mm_set1_epi8((char)128);
  for (int k = 0; k < K; k += 16) {
    __m512 qf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(src + k), vinv), vlo), vhi);
    __m128i qi8 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(qf));
    _mm_storeu_si128((__m128i*)(dst + k), _mm_add_epi8(qi8, v128));
  }
}

static inline void q4_photon_rope_frac(float pos_f, float cos_out[32], float sin_out[32]) {
  for (int j = 0; j < 32; ++j) {
    float inv_freq = powf(Q4_QSA_ROPE_BASE, -2.0f * (float)j / (float)Q4_QSA_ROT);
    float ang = pos_f * inv_freq;
    cos_out[j] = cosf(ang);
    sin_out[j] = sinf(ang);
  }
}

// ============================================================================
// Pure-C PHOTON-DSA Structural Segmenter + Submodular IDF^2 Island Selector
// ============================================================================
typedef struct {
  int start_pos;
  int total_len;
  int halo_len;
} q4_photon_island_t;

typedef struct {
  int t_lo;
  int t_hi;
} q4_ph_seg_t;

typedef struct {
  uint64_t key;
  int      val;
  uint8_t  used;
} q4_ph_ht_entry_t;

typedef struct {
  q4_ph_ht_entry_t* tab;
  int               cap;
  int               cnt;
} q4_ph_ht_t;

static inline uint64_t q4_ph_hash64(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

static void q4_ph_ht_init(q4_ph_ht_t* h, int min_cap) {
  int cap = 64;
  while (cap < min_cap * 2) cap <<= 1;
  h->tab = (q4_ph_ht_entry_t*)calloc((size_t)cap, sizeof(q4_ph_ht_entry_t));
  h->cap = cap;
  h->cnt = 0;
}

static void q4_ph_ht_free(q4_ph_ht_t* h) {
  free(h->tab); h->tab = NULL; h->cap = 0; h->cnt = 0;
}

static int q4_ph_ht_find(const q4_ph_ht_t* h, uint64_t key) {
  uint64_t mask = (uint64_t)(h->cap - 1);
  uint64_t idx = q4_ph_hash64(key) & mask;
  for (;;) {
    if (!h->tab[idx].used) return -1;
    if (h->tab[idx].key == key) return h->tab[idx].val;
    idx = (idx + 1) & mask;
  }
}

static int q4_ph_ht_get_or_put(q4_ph_ht_t* h, uint64_t key, int new_val, int* was_new) {
  uint64_t mask = (uint64_t)(h->cap - 1);
  uint64_t idx = q4_ph_hash64(key) & mask;
  for (;;) {
    if (!h->tab[idx].used) {
      h->tab[idx].used = 1;
      h->tab[idx].key  = key;
      h->tab[idx].val  = new_val;
      h->cnt++;
      if (was_new) *was_new = 1;
      return new_val;
    }
    if (h->tab[idx].key == key) {
      if (was_new) *was_new = 0;
      return h->tab[idx].val;
    }
    idx = (idx + 1) & mask;
  }
}

static inline uint64_t q4_ph_pack_bi(int64_t a, int64_t b) {
  return ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
}

static int q4_photon_dsa_select_islands_ex(
    const int64_t* full_tokens,
    int total_len,
    int comp_start,
    int N_mid,
    int budget_toks,
    int halo_toks,
    q4_photon_island_t* out_islands,
    int max_islands,
    int* out_total_sel_toks,
    uint8_t* tile_exact_io
) {
  if (out_total_sel_toks) *out_total_sel_toks = 0;
  const int n_tiles = N_mid / 48;
  const int budget_tiles = budget_toks / 48;
  if (n_tiles <= 0 || budget_tiles <= 0 || max_islands <= 0) return 0;

  const int tail_start = comp_start + N_mid;
  const int tail_len   = total_len - tail_start;
  if (tail_len <= 0) return 0;

  // 1. Delimiter detection (special token >= 151640)
  int64_t spec_toks[32]; int spec_cnt[32]; int spec_next_distinct[32];
  int64_t spec_first_next[32];
  int n_spec = 0;
  for (int i = 0; i + 1 < N_mid; ++i) {
    int64_t tok = full_tokens[comp_start + i];
    if (tok >= 151640) {
      int64_t nxt = full_tokens[comp_start + i + 1];
      int found = -1;
      for (int k = 0; k < n_spec; ++k) if (spec_toks[k] == tok) { found = k; break; }
      if (found < 0 && n_spec < 32) {
        found = n_spec++;
        spec_toks[found] = tok;
        spec_cnt[found] = 0;
        spec_next_distinct[found] = 1;
        spec_first_next[found] = nxt;
      }
      if (found >= 0) {
        spec_cnt[found]++;
        if (nxt != spec_first_next[found]) spec_next_distinct[found] = 2;
      }
    }
  }
  int64_t best_delim = -1;
  int best_delim_cnt = 0;
  for (int k = 0; k < n_spec; ++k) {
    if (spec_cnt[k] >= 6 && spec_cnt[k] <= N_mid / 32 &&
        spec_next_distinct[k] >= 2 && spec_cnt[k] > best_delim_cnt) {
      best_delim = spec_toks[k];
      best_delim_cnt = spec_cnt[k];
    }
  }

  int* raw_cuts = (int*)malloc((size_t)(N_mid / 16 + 16) * sizeof(int));
  int n_raw_cuts = 0;
  int64_t init_role = -1;
  if (best_delim >= 0) {
    int64_t role_id[32]; int role_cnt[32]; int role_first[32]; int n_roles = 0;
    int* mark_pos = (int*)malloc((size_t)(best_delim_cnt + 4) * sizeof(int));
    int64_t* mark_role = (int64_t*)malloc((size_t)(best_delim_cnt + 4) * sizeof(int64_t));
    int n_marks = 0;
    for (int i = 0; i + 1 < N_mid; ++i) {
      if (full_tokens[comp_start + i] == best_delim) {
        int is_sub = ((i + 2 < N_mid && full_tokens[comp_start + i + 2] >= 151640) ||
                      (i + 3 < N_mid && full_tokens[comp_start + i + 3] >= 151640));
        if (is_sub) continue;
        int64_t r = full_tokens[comp_start + i + 1];
        mark_pos[n_marks] = i;
        mark_role[n_marks] = r;
        n_marks++;
        int fk = -1;
        for (int k = 0; k < n_roles; ++k) if (role_id[k] == r) { fk = k; break; }
        if (fk < 0 && n_roles < 32) {
          fk = n_roles++;
          role_id[fk] = r; role_cnt[fk] = 0; role_first[fk] = i;
        }
        if (fk >= 0) role_cnt[fk]++;
      }
    }
    int best_rc = 1 << 30, best_first = 1 << 30;
    for (int k = 0; k < n_roles; ++k) {
      if (role_cnt[k] >= 4) {
        if (role_cnt[k] < best_rc || (role_cnt[k] == best_rc && role_first[k] < best_first)) {
          best_rc = role_cnt[k]; best_first = role_first[k]; init_role = role_id[k];
        }
      }
    }
    for (int m = 0; m < n_marks; ++m) {
      if (init_role < 0 || mark_role[m] == init_role) {
        raw_cuts[n_raw_cuts++] = mark_pos[m];
      }
    }
    free(mark_pos); free(mark_role);
  }

  const int max_seg_tiles = 16;
  int* tile_cuts = (int*)malloc((size_t)(n_tiles + 4) * sizeof(int));
  int n_tcuts = 0;
  tile_cuts[n_tcuts++] = 0;
  if (n_raw_cuts >= 3) {
    for (int i = 0; i < n_raw_cuts; ++i) {
      int tc = raw_cuts[i] / 48;
      if (tc > n_tiles) tc = n_tiles;
      if (tc > tile_cuts[n_tcuts - 1]) tile_cuts[n_tcuts++] = tc;
    }
  } else {
    // Crisp 4-tile (192-token) windows for unstructured single-document prompts
    const int step = 4;
    for (int tc = step; tc < n_tiles; tc += step) tile_cuts[n_tcuts++] = tc;
  }
  if (tile_cuts[n_tcuts - 1] < n_tiles) tile_cuts[n_tcuts++] = n_tiles;
  free(raw_cuts);

  q4_ph_seg_t* segs = (q4_ph_seg_t*)malloc((size_t)(n_tiles + 4) * sizeof(q4_ph_seg_t));
  int S = 0;
  for (int i = 0; i + 1 < n_tcuts; ++i) {
    int a = tile_cuts[i], b = tile_cuts[i + 1];
    if (b <= a) continue;
    if (b - a < 3 && S > 0) {
      segs[S - 1].t_hi = b;
    } else {
      while (b - a > max_seg_tiles) {
        segs[S].t_lo = a; segs[S].t_hi = a + max_seg_tiles; S++;
        a += max_seg_tiles;
      }
      if (b > a) { segs[S].t_lo = a; segs[S].t_hi = b; S++; }
    }
  }
  free(tile_cuts);
  if (S <= 0) { free(segs); return 0; }

  // 2. Query window extraction (last 512 tokens of tail, last 160 tokens boosted 6x)
  int q_win = (tail_len > 512) ? 512 : tail_len;
  const int64_t* q_ptr = full_tokens + (total_len - q_win);
  if (best_delim >= 0) {
    for (int i = q_win - 8; i >= 0; --i) {
      if (q_ptr[i] == best_delim && (init_role < 0 || q_ptr[i + 1] == init_role) && (q_win - i) >= 16) {
        q_ptr += i; q_win -= i; break;
      }
    }
  }
  const int tail_sal_start = (q_win > 160) ? (q_win - 160) : 0;

  q4_ph_ht_t u_ht, b_ht;
  q4_ph_ht_init(&u_ht, q_win + 16);
  q4_ph_ht_init(&b_ht, q_win + 16);
  uint8_t* u_sal = (uint8_t*)calloc((size_t)(q_win + 4), 1);
  uint8_t* b_sal = (uint8_t*)calloc((size_t)(q_win + 4), 1);
  for (int i = 0; i < q_win; ++i) {
    uint8_t sal = (i >= tail_sal_start) ? 1u : 0u;
    int is_new = 0;
    int uid = q4_ph_ht_get_or_put(&u_ht, (uint64_t)q_ptr[i], u_ht.cnt, &is_new);
    if (sal) u_sal[uid] = 1u;
    if (i + 1 < q_win) {
      int bid = q4_ph_ht_get_or_put(&b_ht, q4_ph_pack_bi(q_ptr[i], q_ptr[i + 1]), b_ht.cnt, &is_new);
      if (sal) b_sal[bid] = 1u;
    }
  }
  const int QU = u_ht.cnt, QB = b_ht.cnt;
  if (QU == 0) {
    q4_ph_ht_free(&u_ht); q4_ph_ht_free(&b_ht); free(u_sal); free(b_sal); free(segs); return 0;
  }

  // 3. Segment postings & DF
  int* df_u   = (int*)calloc((size_t)QU, sizeof(int));
  int* df_b   = (int*)calloc((size_t)(QB > 0 ? QB : 1), sizeof(int));
  int* seen_u = (int*)malloc((size_t)QU * sizeof(int));
  int* seen_b = (int*)malloc((size_t)(QB > 0 ? QB : 1) * sizeof(int));
  for (int i = 0; i < QU; ++i) seen_u[i] = -1;
  for (int i = 0; i < QB; ++i) seen_b[i] = -1;

  int* seg_u_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
  int* seg_b_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
  int post_cap_u = S * 32 + 256, post_cap_b = S * 32 + 256;
  int* post_u = (int*)malloc((size_t)post_cap_u * sizeof(int));
  int* post_b = (int*)malloc((size_t)post_cap_b * sizeof(int));
  int pu_len = 0, pb_len = 0;

  for (int s = 0; s < S; ++s) {
    seg_u_off[s] = pu_len;
    seg_b_off[s] = pb_len;
    int p0 = comp_start + segs[s].t_lo * 48;
    int p1 = comp_start + segs[s].t_hi * 48;
    for (int p = p0; p < p1; ++p) {
      int qi = q4_ph_ht_find(&u_ht, (uint64_t)full_tokens[p]);
      if (qi >= 0 && seen_u[qi] != s) {
        seen_u[qi] = s; df_u[qi]++;
        if (pu_len == post_cap_u) { post_cap_u *= 2; post_u = (int*)realloc(post_u, (size_t)post_cap_u * sizeof(int)); }
        post_u[pu_len++] = qi;
      }
      if (p + 1 < p1 && QB > 0) {
        int bi = q4_ph_ht_find(&b_ht, q4_ph_pack_bi(full_tokens[p], full_tokens[p + 1]));
        if (bi >= 0 && seen_b[bi] != s) {
          seen_b[bi] = s; df_b[bi]++;
          if (pb_len == post_cap_b) { post_cap_b *= 2; post_b = (int*)realloc(post_b, (size_t)post_cap_b * sizeof(int)); }
          post_b[pb_len++] = bi;
        }
      }
    }
  }
  seg_u_off[S] = pu_len;
  seg_b_off[S] = pb_len;

  // 4. IDF^2 weights (boilerplate df > 0.90*S -> 0; rare needle df <= 2 in intent -> 4x boost!)
  float* rem_u = (float*)calloc((size_t)QU, sizeof(float));
  float* rem_b = (float*)calloc((size_t)(QB > 0 ? QB : 1), sizeof(float));
  const float s1 = (float)S + 1.0f;
  const int max_df = (int)(0.90f * (float)S) > 1 ? (int)(0.90f * (float)S) : 1;
  double total_qw = 0.0;
  for (int i = 0; i < QU; ++i) {
    if (df_u[i] > 0 && df_u[i] <= max_df) {
      float v = logf(s1 / ((float)df_u[i] + 0.5f));
      float m = (u_sal[i] ? 6.0f : 1.0f) * ((u_sal[i] && df_u[i] <= 2) ? 4.0f : 1.0f);
      rem_u[i] = v * v * m;
      total_qw += rem_u[i];
    }
  }
  for (int i = 0; i < QB; ++i) {
    if (df_b[i] > 0 && df_b[i] <= max_df) {
      float v = logf(s1 / ((float)df_b[i] + 0.5f));
      float m = (b_sal[i] ? 6.0f : 1.0f) * ((b_sal[i] && df_b[i] <= 2) ? 4.0f : 1.0f);
      rem_b[i] = 2.5f * v * v * m;
      total_qw += rem_b[i];
    }
  }

  // 5. Submodular greedy weighted set cover
  uint8_t* seg_done = (uint8_t*)calloc((size_t)S, 1);
  uint8_t* tile_sel = (uint8_t*)calloc((size_t)n_tiles, 1);
  int used_tiles = 0;
  const float gamma = 0.25f;
  while (used_tiles < budget_tiles && total_qw > 1e-6) {
    int best_s = -1;
    double best_sc = 0.0;
    double best_raw = 0.0;
    for (int s = 0; s < S; ++s) {
      if (seg_done[s]) continue;
      int slen = segs[s].t_hi - segs[s].t_lo;
      if (used_tiles + slen > budget_tiles) continue;
      double gain = 0.0;
      for (int k = seg_u_off[s]; k < seg_u_off[s + 1]; ++k) gain += rem_u[post_u[k]];
      for (int k = seg_b_off[s]; k < seg_b_off[s + 1]; ++k) gain += rem_b[post_b[k]];
      double sc = gain / pow((double)slen, 0.35);
      if (sc > best_sc) { best_sc = sc; best_raw = gain; best_s = s; }
    }
    if (best_s < 0 || (best_raw / total_qw) < 0.008) break;
    seg_done[best_s] = 1;
    for (int t = segs[best_s].t_lo; t < segs[best_s].t_hi; ++t) {
      if (!tile_sel[t]) { tile_sel[t] = 1; used_tiles++; }
    }
    for (int k = seg_u_off[best_s]; k < seg_u_off[best_s + 1]; ++k) rem_u[post_u[k]] *= gamma;
    for (int k = seg_b_off[best_s]; k < seg_b_off[best_s + 1]; ++k) rem_b[post_b[k]] *= gamma;
  }

  // 6. Merge adjacent selected tiles into contiguous islands with 16-token left halo
  int n_isl = 0;
  int t = 0;
  while (t < n_tiles && n_isl < max_islands) {
    if (!tile_sel[t]) { ++t; continue; }
    int t0 = t;
    while (t < n_tiles && tile_sel[t]) ++t;
    int body_start = comp_start + t0 * 48;
    int body_end   = comp_start + t * 48 + 16; // +16-tok right margin prevents boundary-straddling needle clipping
    if (body_end > comp_start + N_mid) body_end = comp_start + N_mid;
    int body_len   = body_end - body_start;
    int h_len = (body_start >= halo_toks) ? halo_toks : (body_start & ~3);
    int istart = body_start - h_len;
    if (n_isl > 0 && istart <= out_islands[n_isl - 1].start_pos + out_islands[n_isl - 1].total_len + 16) {
      out_islands[n_isl - 1].total_len = body_end - out_islands[n_isl - 1].start_pos;
    } else {
      out_islands[n_isl].start_pos = istart;
      out_islands[n_isl].total_len = h_len + body_len;
      out_islands[n_isl].halo_len  = h_len;
      n_isl++;
    }
  }
  if (tile_exact_io) {
    for (int ti = 0; ti < n_tiles; ++ti) {
      if (tile_sel[ti]) tile_exact_io[ti] = 1u;
    }
  }
  if (out_total_sel_toks) *out_total_sel_toks = used_tiles * 48;

  q4_ph_ht_free(&u_ht); q4_ph_ht_free(&b_ht);
  free(u_sal); free(b_sal); free(segs);
  free(df_u); free(df_b); free(seen_u); free(seen_b);
  free(seg_u_off); free(seg_b_off); free(post_u); free(post_b);
  free(rem_u); free(rem_b); free(seg_done); free(tile_sel);
  return n_isl;
}

static int q4_photon_dsa_select_islands(
    const int64_t* full_tokens,
    int total_len,
    int comp_start,
    int N_mid,
    int budget_toks,
    int halo_toks,
    q4_photon_island_t* out_islands,
    int max_islands,
    int* out_total_sel_toks
) {
  return q4_photon_dsa_select_islands_ex(
      full_tokens, total_len, comp_start, N_mid, budget_toks, halo_toks,
      out_islands, max_islands, out_total_sel_toks, NULL);
}

// =========================================================================
// Spec Q23.0: Demand-Paged Multi-Hop Delta-Island Selector (Hop 2 / Hop 3)
// Dual-Signal:
//   (A) Bridge-Entity IDF^2 Chain Expansion from Hop-(h-1) exact islands
//       (suppressing original tail terms & boilerplate, boosting rare df<=4 bigrams!)
//   (B) Contrastive Native-QSA idx_comp_k Semantic Probe on Position-Invariant
//       non-RoPE dims [64..127] across all 10 QSA layers (< 2 ms AVX-512, 0 neural passes!)
// Strictly selects ONLY unselected (!tile_exact_io[t]) delta tiles!
// =========================================================================
static int q4_photon_dsa_select_next_hop(
    const int64_t* full_tokens,
    int total_len,
    int comp_start,
    int N_mid,
    int start_seq0,
    const q4_photon_island_t* prev_islands,
    int n_prev_isl,
    uint8_t* tile_exact_io,
    const uint16_t* idx_comp_k,
    size_t comp_slot_stride,
    int budget_toks,
    int halo_toks,
    q4_photon_island_t* out_islands,
    int max_islands,
    int* out_total_sel_toks
) {
  if (out_total_sel_toks) *out_total_sel_toks = 0;
  const int n_tiles = N_mid / 48;
  const int budget_tiles = budget_toks / 48;
  if (n_tiles <= 0 || budget_tiles <= 0 || max_islands <= 0 || n_prev_isl <= 0 || !tile_exact_io) return 0;

  const int tail_start = comp_start + N_mid;
  const int tail_len   = total_len - tail_start;

  // 1. Build segment partition over N_mid (fixed 2-tile / 96-token segments for crisp multi-hop precision)
  const int SEG_TILES = 2;
  const int S = (n_tiles + SEG_TILES - 1) / SEG_TILES;
  q4_ph_seg_t* segs = (q4_ph_seg_t*)malloc((size_t)(S + 1) * sizeof(q4_ph_seg_t));
  uint8_t* seg_exact = (uint8_t*)calloc((size_t)S, 1);
  int n_unselected_segs = 0;
  for (int s = 0; s < S; ++s) {
    int lo = s * SEG_TILES;
    int hi = lo + SEG_TILES;
    if (hi > n_tiles) hi = n_tiles;
    segs[s].t_lo = lo;
    segs[s].t_hi = hi;
    int all_ex = 1;
    for (int t = lo; t < hi; ++t) if (!tile_exact_io[t]) { all_ex = 0; break; }
    seg_exact[s] = (uint8_t)all_ex;
    if (!all_ex) n_unselected_segs++;
  }
  if (n_unselected_segs == 0) { free(segs); free(seg_exact); return 0; }

  // 2. Build exclusion set from original tail query so Hop 2/3 strictly chase NEW bridge links!
  q4_ph_ht_t tail_u;
  q4_ph_ht_init(&tail_u, 1024);
  if (tail_len > 0) {
    int q_win = tail_len > 512 ? 512 : tail_len;
    const int64_t* q_ptr = full_tokens + (total_len - q_win);
    for (int i = 0; i < q_win; ++i) {
      int is_new = 0;
      q4_ph_ht_get_or_put(&tail_u, (uint64_t)q_ptr[i], tail_u.cnt, &is_new);
    }
  }

  // 3. Extract bridge unigrams & bigrams from Hop-(h-1) body tokens (skipping halo!)
  int prev_body_toks = 0;
  for (int ii = 0; ii < n_prev_isl; ++ii) {
    int bl = prev_islands[ii].total_len - prev_islands[ii].halo_len;
    if (bl > 0) prev_body_toks += bl;
  }
  q4_ph_ht_t bu_ht, bb_ht;
  q4_ph_ht_init(&bu_ht, (prev_body_toks * 2 > 512) ? (prev_body_toks * 2) : 512);
  q4_ph_ht_init(&bb_ht, (prev_body_toks * 2 > 512) ? (prev_body_toks * 2) : 512);
  for (int ii = 0; ii < n_prev_isl; ++ii) {
    int p0 = prev_islands[ii].start_pos + prev_islands[ii].halo_len;
    int p1 = prev_islands[ii].start_pos + prev_islands[ii].total_len;
    if (p0 < comp_start) p0 = comp_start;
    if (p1 > comp_start + N_mid) p1 = comp_start + N_mid;
    for (int p = p0; p < p1; ++p) {
      int64_t tok = full_tokens[p];
      if (tok >= 151640) continue; // skip special control tokens
      int in_tail = (q4_ph_ht_find(&tail_u, (uint64_t)tok) >= 0);
      if (!in_tail) {
        int is_new = 0;
        q4_ph_ht_get_or_put(&bu_ht, (uint64_t)tok, bu_ht.cnt, &is_new);
      }
      if (p + 1 < p1 && full_tokens[p + 1] < 151640) {
        int nxt_in_tail = (q4_ph_ht_find(&tail_u, (uint64_t)full_tokens[p + 1]) >= 0);
        if (!in_tail || !nxt_in_tail) {
          int is_new = 0;
          q4_ph_ht_get_or_put(&bb_ht, q4_ph_pack_bi(tok, full_tokens[p + 1]), bb_ht.cnt, &is_new);
        }
      }
    }
  }
  q4_ph_ht_free(&tail_u);

  const int QU = bu_ht.cnt, QB = bb_ht.cnt;
  int* df_u = (int*)calloc((size_t)(QU > 0 ? QU : 1), sizeof(int));
  int* df_b = (int*)calloc((size_t)(QB > 0 ? QB : 1), sizeof(int));
  int* seen_u = (int*)malloc((size_t)(QU > 0 ? QU : 1) * sizeof(int));
  int* seen_b = (int*)malloc((size_t)(QB > 0 ? QB : 1) * sizeof(int));
  for (int i = 0; i < QU; ++i) seen_u[i] = -1;
  for (int i = 0; i < QB; ++i) seen_b[i] = -1;

  int* seg_u_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
  int* seg_b_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
  int post_cap_u = S * 16 + 256, post_cap_b = S * 16 + 256;
  int* post_u = (int*)malloc((size_t)post_cap_u * sizeof(int));
  int* post_b = (int*)malloc((size_t)post_cap_b * sizeof(int));
  int pu_len = 0, pb_len = 0;

  for (int s = 0; s < S; ++s) {
    seg_u_off[s] = pu_len;
    seg_b_off[s] = pb_len;
    int p0 = comp_start + segs[s].t_lo * 48;
    int p1 = comp_start + segs[s].t_hi * 48;
    for (int p = p0; p < p1; ++p) {
      if (QU > 0) {
        int qi = q4_ph_ht_find(&bu_ht, (uint64_t)full_tokens[p]);
        if (qi >= 0 && seen_u[qi] != s) {
          seen_u[qi] = s; df_u[qi]++;
          if (!seg_exact[s]) {
            if (pu_len == post_cap_u) { post_cap_u *= 2; post_u = (int*)realloc(post_u, (size_t)post_cap_u * sizeof(int)); }
            post_u[pu_len++] = qi;
          }
        }
      }
      if (p + 1 < p1 && QB > 0) {
        int bi = q4_ph_ht_find(&bb_ht, q4_ph_pack_bi(full_tokens[p], full_tokens[p + 1]));
        if (bi >= 0 && seen_b[bi] != s) {
          seen_b[bi] = s; df_b[bi]++;
          if (!seg_exact[s]) {
            if (pb_len == post_cap_b) { post_cap_b *= 2; post_b = (int*)realloc(post_b, (size_t)post_cap_b * sizeof(int)); }
            post_b[pb_len++] = bi;
          }
        }
      }
    }
  }
  seg_u_off[S] = pu_len;
  seg_b_off[S] = pb_len;

  // Rare bridge IDF^2 weights (df <= max_bridge_df; huge boost for df <= 4 rare bridge entities!)
  float* rem_u = (float*)calloc((size_t)(QU > 0 ? QU : 1), sizeof(float));
  float* rem_b = (float*)calloc((size_t)(QB > 0 ? QB : 1), sizeof(float));
  const float s1 = (float)S + 1.0f;
  int max_bdf = (int)(0.18f * (float)S);
  if (max_bdf < 4) max_bdf = 4;
  double total_qw = 0.0;
  for (int i = 0; i < QU; ++i) {
    if (df_u[i] >= 2 && df_u[i] <= max_bdf) {
      float v = logf(s1 / ((float)df_u[i] + 0.5f));
      float boost = (df_u[i] <= 4) ? 4.0f : 1.0f;
      rem_u[i] = v * v * boost;
      total_qw += rem_u[i];
    }
  }
  for (int i = 0; i < QB; ++i) {
    if (df_b[i] >= 2 && df_b[i] <= max_bdf) {
      float v = logf(s1 / ((float)df_b[i] + 0.5f));
      float boost = (df_b[i] <= 4) ? 5.0f : 1.5f;
      rem_b[i] = 3.0f * v * v * boost;
      total_qw += rem_b[i];
    }
  }

  // 4. Signal B: Contrastive Native-QSA idx_comp_k Semantic Probe (position-invariant dims 64..127!)
  float* sem_seg = (float*)calloc((size_t)S, sizeof(float));
  if (idx_comp_k && comp_slot_stride > 0) {
    const int blk_start = (start_seq0 + comp_start) / 4;
    const int n_blks_mid = N_mid / 4;
    float mu_bg[Q4_PHOTON_NQSA][64] __attribute__((aligned(64)));
    float probe[Q4_PHOTON_NQSA][64] __attribute__((aligned(64)));
    memset(mu_bg, 0, sizeof(mu_bg));
    memset(probe, 0, sizeof(probe));

    // Compute document background mean & contrastive Hop-(h-1) island probe per QSA layer
    #pragma omp parallel for schedule(static)
    for (int qi = 0; qi < Q4_PHOTON_NQSA; ++qi) {
      const uint16_t* ck_layer = idx_comp_k + (size_t)qi * comp_slot_stride;
      float bg[64] = {0};
      int step = (n_blks_mid > 2048) ? (n_blks_mid / 2048) : 1;
      int cnt_bg = 0;
      for (int bi = 0; bi < n_blks_mid; bi += step) {
        const uint16_t* v16 = ck_layer + (size_t)(blk_start + bi) * 128 + 64;
        for (int d = 0; d < 64; d += 16) {
          __m512 f = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(v16 + d)));
          _mm512_storeu_ps(bg + d, _mm512_add_ps(_mm512_loadu_ps(bg + d), f));
        }
        cnt_bg++;
      }
      float inv_bg = (cnt_bg > 0) ? (1.0f / (float)cnt_bg) : 1.0f;
      for (int d = 0; d < 64; ++d) mu_bg[qi][d] = bg[d] * inv_bg;

      float src_m[64] = {0};
      int cnt_src = 0;
      for (int ii = 0; ii < n_prev_isl; ++ii) {
        int b0 = (start_seq0 + prev_islands[ii].start_pos + prev_islands[ii].halo_len) / 4;
        int b1 = (start_seq0 + prev_islands[ii].start_pos + prev_islands[ii].total_len) / 4;
        for (int b = b0; b < b1; ++b) {
          const uint16_t* v16 = ck_layer + (size_t)b * 128 + 64;
          for (int d = 0; d < 64; d += 16) {
            __m512 f = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(v16 + d)));
            _mm512_storeu_ps(src_m + d, _mm512_add_ps(_mm512_loadu_ps(src_m + d), f));
          }
          cnt_src++;
        }
      }
      if (cnt_src > 0) {
        float inv_s = 1.0f / (float)cnt_src;
        float norm2 = 0.0f;
        for (int d = 0; d < 64; ++d) {
          float diff = src_m[d] * inv_s - mu_bg[qi][d];
          probe[qi][d] = diff;
          norm2 += diff * diff;
        }
        float inv_n = (norm2 > 1e-10f) ? (1.0f / sqrtf(norm2)) : 0.0f;
        for (int d = 0; d < 64; ++d) probe[qi][d] *= inv_n;
      }
    }

    // Score every unselected segment across all 10 QSA layers (max-pooled over blocks in segment)
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < S; ++s) {
      if (seg_exact[s]) continue;
      int b0 = blk_start + segs[s].t_lo * 12;
      int b1 = blk_start + segs[s].t_hi * 12;
      float acc_l = 0.0f;
      for (int qi = 0; qi < Q4_PHOTON_NQSA; ++qi) {
        const uint16_t* ck_layer = idx_comp_k + (size_t)qi * comp_slot_stride;
        __m512 p0 = _mm512_load_ps(probe[qi] +  0), p1 = _mm512_load_ps(probe[qi] + 16);
        __m512 p2 = _mm512_load_ps(probe[qi] + 32), p3 = _mm512_load_ps(probe[qi] + 48);
        __m512 m0 = _mm512_load_ps(mu_bg[qi] +  0), m1 = _mm512_load_ps(mu_bg[qi] + 16);
        __m512 m2 = _mm512_load_ps(mu_bg[qi] + 32), m3 = _mm512_load_ps(mu_bg[qi] + 48);
        float best_b = -1e30f;
        for (int b = b0; b < b1; ++b) {
          const uint16_t* v16 = ck_layer + (size_t)b * 128 + 64;
          __m512 x0 = _mm512_sub_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(v16 +  0))), m0);
          __m512 x1 = _mm512_sub_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(v16 + 16))), m1);
          __m512 x2 = _mm512_sub_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(v16 + 32))), m2);
          __m512 x3 = _mm512_sub_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(v16 + 48))), m3);
          __m512 d_v = _mm512_fmadd_ps(p0, x0, _mm512_fmadd_ps(p1, x1, _mm512_fmadd_ps(p2, x2, _mm512_mul_ps(p3, x3))));
          __m512 n_v = _mm512_fmadd_ps(x0, x0, _mm512_fmadd_ps(x1, x1, _mm512_fmadd_ps(x2, x2, _mm512_mul_ps(x3, x3))));
          float dot = _mm512_reduce_add_ps(d_v);
          float n2  = _mm512_reduce_add_ps(n_v);
          float cos = (n2 > 1e-10f) ? (dot / sqrtf(n2)) : 0.0f;
          if (cos > best_b) best_b = cos;
        }
        acc_l += best_b;
      }
      sem_seg[s] = acc_l;
    }

    // Z-score normalize semantic scores across unselected segments (only keep strong >1.5 sigma outliers!)
    double sum1 = 0.0, sum2 = 0.0;
    int cnt_u = 0;
    for (int s = 0; s < S; ++s) {
      if (!seg_exact[s]) { sum1 += sem_seg[s]; sum2 += (double)sem_seg[s] * sem_seg[s]; cnt_u++; }
    }
    if (cnt_u >= 4) {
      double mean = sum1 / (double)cnt_u;
      double var  = sum2 / (double)cnt_u - mean * mean;
      double inv_std = (var > 1e-10) ? (1.0 / sqrt(var)) : 0.0;
      for (int s = 0; s < S; ++s) {
        if (!seg_exact[s]) {
          double z = ((double)sem_seg[s] - mean) * inv_std;
          sem_seg[s] = (z > 1.5) ? (float)(z - 1.5) : 0.0f;
        }
      }
    } else {
      memset(sem_seg, 0, (size_t)S * sizeof(float));
    }
  }

  // Scale semantic bonus relative to lexical bridge gain so both signals cooperate cleanly
  double max_lex = 0.0;
  for (int s = 0; s < S; ++s) {
    if (seg_exact[s]) continue;
    double g = 0.0;
    for (int k = seg_u_off[s]; k < seg_u_off[s + 1]; ++k) g += rem_u[post_u[k]];
    for (int k = seg_b_off[s]; k < seg_b_off[s + 1]; ++k) g += rem_b[post_b[k]];
    if (g > max_lex) max_lex = g;
  }
  const double sem_weight = (max_lex > 1e-6) ? (0.18 * max_lex) : 10.0;

  // 5. Submodular greedy weighted set cover over UNSELECTED segments ONLY
  uint8_t* seg_done = (uint8_t*)calloc((size_t)S, 1);
  uint8_t* tile_sel = (uint8_t*)calloc((size_t)n_tiles, 1);
  int used_tiles = 0;
  const float gamma = 0.25f;
  const double min_thresh = (total_qw > 1e-6) ? (0.006 * total_qw) : 5.0;

  while (used_tiles < budget_tiles) {
    int best_s = -1;
    double best_sc = 0.0;
    double best_raw = 0.0;
    for (int s = 0; s < S; ++s) {
      if (seg_done[s] || seg_exact[s]) continue;
      int new_t = 0;
      for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) if (!tile_exact_io[t] && !tile_sel[t]) new_t++;
      if (new_t == 0 || used_tiles + new_t > budget_tiles) continue;
      double gain = (double)sem_seg[s] * sem_weight;
      for (int k = seg_u_off[s]; k < seg_u_off[s + 1]; ++k) gain += rem_u[post_u[k]];
      for (int k = seg_b_off[s]; k < seg_b_off[s + 1]; ++k) gain += rem_b[post_b[k]];
      double sc = gain / pow((double)new_t, 0.35);
      if (sc > best_sc) { best_sc = sc; best_raw = gain; best_s = s; }
    }
    if (best_s < 0 || best_raw < min_thresh) break;
    seg_done[best_s] = 1;
    for (int t = segs[best_s].t_lo; t < segs[best_s].t_hi; ++t) {
      if (!tile_exact_io[t] && !tile_sel[t]) { tile_sel[t] = 1; used_tiles++; }
    }
    for (int k = seg_u_off[best_s]; k < seg_u_off[best_s + 1]; ++k) rem_u[post_u[k]] *= gamma;
    for (int k = seg_b_off[best_s]; k < seg_b_off[best_s + 1]; ++k) rem_b[post_b[k]] *= gamma;
  }

  // 6. Merge newly selected delta tiles into contiguous islands + update tile_exact_io
  int n_isl = 0;
  int t = 0;
  while (t < n_tiles && n_isl < max_islands) {
    if (!tile_sel[t]) { ++t; continue; }
    int t0 = t;
    while (t < n_tiles && tile_sel[t]) ++t;
    int body_start = comp_start + t0 * 48;
    int body_end   = comp_start + t * 48 + 16;
    if (body_end > comp_start + N_mid) body_end = comp_start + N_mid;
    int body_len   = body_end - body_start;
    int h_len = (body_start >= halo_toks) ? halo_toks : (body_start & ~3);
    int istart = body_start - h_len;
    if (n_isl > 0 && istart <= out_islands[n_isl - 1].start_pos + out_islands[n_isl - 1].total_len + 16) {
      out_islands[n_isl - 1].total_len = body_end - out_islands[n_isl - 1].start_pos;
    } else {
      out_islands[n_isl].start_pos = istart;
      out_islands[n_isl].total_len = h_len + body_len;
      out_islands[n_isl].halo_len  = h_len;
      n_isl++;
    }
  }
  for (int ti = 0; ti < n_tiles; ++ti) {
    if (tile_sel[ti]) tile_exact_io[ti] = 1u;
  }
  if (out_total_sel_toks) *out_total_sel_toks = used_tiles * 48;

  q4_ph_ht_free(&bu_ht); q4_ph_ht_free(&bb_ht);
  free(segs); free(seg_exact); free(sem_seg);
  free(df_u); free(df_b); free(seen_u); free(seen_b);
  free(seg_u_off); free(seg_b_off); free(post_u); free(post_b);
  free(rem_u); free(rem_b); free(seg_done); free(tile_sel);
  return n_isl;
}
