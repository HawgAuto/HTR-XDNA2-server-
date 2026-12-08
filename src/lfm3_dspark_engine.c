// ====================================================================================================
// LFM3-1.7B-DSpark SO4-K5.0 Zero-GPU Draft Engine (Zen 5 AVX-512 VNNI + Block-8 Parallel Attention + Markov Head)
// Included inside xdna_combined.c right after lfm3_so4_engine.c so it reuses so4_dec_cpu_vnni_ex(),
// so4_precompute_w_sum(), so4_rmsnorm_row(), and so4_build_k5_io_maps() with ZERO extra NPU ELFs!
// ====================================================================================================

#define DSPARK_MAX_LAYERS 8
#define DSPARK_SWA_RING   512  // power-of-2 > 256 so <=8 token rollbacks never overwrite live SWA window

typedef struct {
  int layer_type; // 0 = sliding_attention (swa_win), 1 = full_attention
  const float* input_ln;
  const float* post_attn_ln;
  const float* q_norm;
  const float* k_norm;
  so4_lin_t q_proj;   // [H, H]
  so4_lin_t kv_proj;  // [2*KV, H]
  so4_lin_t o_proj;   // [H, H]
  so4_lin_t w13;      // [2*I, H]
  so4_lin_t w2;       // [H, I]
  int8_t* wv_q;       // Pre-unpacked Zen 5 6x4 VNNI INT8 weights (100% bit-exact SO4-K5!)
  int8_t* wv_kv;
  int8_t* wv_o;
  int8_t* wv_w13;
  int8_t* wv_w2;
  uint16_t* k_ctx;    // [max_seq, KV] BF16
  uint16_t* v_ctx;    // [max_seq, KV] BF16
} dspark_layer_t;

typedef struct {
  so4_engine_t* target;
  int max_seq;
  int n_layers;
  int H, I, n_q, n_kv, hd, kv_dim;
  int draft_V, draft_V_pad, target_V;
  int markov_rank;
  int swa_win;
  float eps;
  float rope_theta;

  uint8_t* w_blob;
  size_t w_blob_bytes;
  int k5_map_H[256], k3_map_H[256], kt_map_H[256];
  int k5_map_I[256], k3_map_I[256], kt_map_I[256];
  int k5_map_4H[256], k3_map_4H[256], kt_map_4H[256];

  so4_lin_t fc;       // [H, 4*H]
  so4_lin_t lm_head;  // [draft_V_pad, H]
  int8_t* wv_fc;
  int8_t* wv_lm;
  const float* hidden_norm;
  const float* final_norm;
  dspark_layer_t layers[DSPARK_MAX_LAYERS];

  // Lossless BF16 Markov head + confidence head + draft->target vocab map
  const uint16_t* markov_w1; // [target_V, markov_rank] BF16
  const uint16_t* markov_w2; // [draft_V, markov_rank] BF16
  float* markov_w2_norm;     // [draft_V] L2 norm of each w2 row for 100% exact Cauchy-Schwarz pruning!
  const float* conf_w;       // [H + markov_rank] (optional)
  float conf_b;
  int32_t* d2t_abs;          // [draft_V] absolute target token id

  // Precomputed RoPE tables [max_seq, hd/2]
  float* rope_cos;
  float* rope_sin;

  // Scratch buffers (aligned, reused every call -> zero malloc in hot loop!)
  float* buf_aux;    // [8, 4*H]
  float* buf_ctx;    // [8, H]
  float* buf_hq;     // [8, H]
  float* buf_xn;     // [8, H]
  float* buf_q;      // [8, H]
  float* buf_kv;     // [8, 2*KV]
  float* buf_ao;     // [8, H]
  float* buf_w13;    // [8, 2*I]
  float* buf_act;    // [8, I]
  float* buf_logits; // [8, draft_V_pad]
  float* buf_mw1;    // [markov_rank]
  uint8_t* buf_xu8;  // [8, 4*H]
  int32_t* buf_yi32; // [8, draft_V_pad]

  int ctx_len;
  double t_ingest_s;
  double t_draft_s;
  int draft_calls;
} dspark_engine_t;

static inline uint16_t dspark_f32_to_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static inline float dspark_bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline void dspark_bf16_to_f32_vec(const uint16_t* src, float* dst, int n) {
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256i v16 = _mm256_loadu_si256((const __m256i*)(src + i));
    __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(v32));
  }
  for (; i < n; ++i) dst[i] = dspark_bf16_to_f32(src[i]);
}

static inline void dspark_f32_to_bf16_vec(const float* src, uint16_t* dst, int n) {
  int i = 0;
  const __m512i v_round = _mm512_set1_epi32(0x7FFF);
  const __m512i v_one = _mm512_set1_epi32(1);
  for (; i + 16 <= n; i += 16) {
    __m512i u = _mm512_castps_si512(_mm512_loadu_ps(src + i));
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
    __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(v_round, lsb)), 16);
    _mm256_storeu_si256((__m256i*)(dst + i), _mm512_cvtepi32_epi16(r));
  }
  for (; i < n; ++i) dst[i] = dspark_f32_to_bf16(src[i]);
}

static void dspark_linear_vnni(dspark_engine_t* d, const so4_lin_t* lin, const int8_t* w_vnni,
                               const int* kt_map, const float* x_in, float* y_out, int M) {
  so4_engine_t* e = d->target;
  int N = lin->N, K = lin->K;
  int k_tiles = K / 64;
  float sx[8];
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const __m512i v128 = _mm512_set1_epi8((char)128);

  for (int m = 0; m < M; ++m) {
    SO4_ALIGNED(64) float xrot[SO4_MAX_K];
    SO4_ALIGNED(64) int8_t xq8[SO4_MAX_K];
    const float* xm = x_in + (size_t)m * K;
    __m512 vmax = _mm512_setzero_ps();
    for (int b = 0; b < K; b += 128) {
      __m512 v[8];
      for (int i = 0; i < 8; ++i)
        v[i] = _mm512_mul_ps(_mm512_loadu_ps(xm + b + i * 16), _mm512_loadu_ps(lin->su + b + i * 16));
      so4_fwht128_regs(v);
      for (int i = 0; i < 8; ++i) {
        _mm512_store_ps(xrot + b + i * 16, v[i]);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v[i], absm));
      }
    }
    float amax = _mm512_reduce_max_ps(vmax);
    sx[m] = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    __m512 vinv = _mm512_set1_ps(1.0f / sx[m]);
    for (int k = 0; k < K; k += 16) {
      __m512 xf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(xrot + k), vinv), vlo), vhi);
      _mm_storeu_si128((__m128i*)(xq8 + k), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(xf)));
    }
    uint8_t* xdst = d->buf_xu8 + (size_t)m * K;
    for (int io = 0; io < k_tiles; ++io) {
      __m512i vx = _mm512_load_si512((const void*)(xq8 + kt_map[io] * 64));
      _mm512_store_si512((void*)(xdst + io * 64), _mm512_add_epi8(vx, v128));
    }
  }

  // Execute 16+ TOP/s 4x-Unrolled Inline-ASM Zen 5 6x4 VNNI INT8 GEMM!
  so4_pf_z5_vnni_6x4_raw(e, d->buf_xu8, w_vnni, lin->w_sum, d->buf_yi32, M, N, K);

  // Parallel FWHT128 + rs/sv output epilogue
  int nb128 = N / 128;
  const float inv32 = 1.0f / 32.0f;
  #pragma omp parallel for schedule(static) if(nb128 * M >= 64)
  for (int b128 = 0; b128 < nb128; ++b128) {
    int n_base = b128 * 128;
    const float* rs_p = lin->rs + n_base;
    const float* sv_p = lin->sv + n_base;
    for (int m = 0; m < M; ++m) {
      __m512 vsc = _mm512_set1_ps(sx[m] * inv32);
      const int32_t* yp = d->buf_yi32 + (size_t)m * N + n_base;
      __m512 v[8];
      for (int vi = 0; vi < 8; ++vi) {
        __m512 vrs = _mm512_mul_ps(_mm512_loadu_ps(rs_p + vi * 16), vsc);
        v[vi] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512((const void*)(yp + vi * 16))), vrs);
      }
      so4_fwht128_regs(v);
      float* dst = y_out + (size_t)m * N + n_base;
      for (int i = 0; i < 8; ++i)
        _mm512_storeu_ps(dst + i * 16, _mm512_mul_ps(v[i], _mm512_loadu_ps(sv_p + i * 16)));
    }
  }
}

static void dspark_init_lin(dspark_engine_t* d, so4_lin_t* lin, int8_t** w_vnni_out,
                            const int* k5_map, const int* k3_map,
                            size_t w_off, size_t w_len, int N, int K,
                            const float* su, const float* sv, const float* rs) {
  memset(lin, 0, sizeof(*lin));
  lin->w_off = w_off;
  lin->w_len = w_len;
  lin->N = N;
  lin->K = K;
  lin->su = su;
  lin->sv = sv;
  lin->rs = rs;
  so4_engine_t* e = d->target;
  const uint8_t* prev_slab = e->vnni_slab_override;
  const int* prev_map = e->vnni_k5_map_override;
  const int* prev_k3 = e->vnni_k3_to_k5_override;
  int prev_k5 = e->is_k5;
  e->vnni_slab_override = d->w_blob;
  e->vnni_k5_map_override = k5_map;
  e->vnni_k3_to_k5_override = k3_map;
  e->is_k5 = 1;
  so4_precompute_w_sum(e, lin);
  size_t wv_bytes = (((size_t)N * (size_t)K + 63u) & ~63u);
  int8_t* wv = (int8_t*)aligned_alloc(64, wv_bytes);
  so4_deq_full_vnni_omp(e, lin, wv);
  *w_vnni_out = wv;
  e->vnni_slab_override = prev_slab;
  e->vnni_k5_map_override = prev_map;
  e->vnni_k3_to_k5_override = prev_k3;
  e->is_k5 = prev_k5;
}

static inline void dspark_apply_rope_head(float* x, const float* cos_p, const float* sin_p, int hd) {
  int half = hd >> 1;
  for (int i = 0; i < half; i += 16) {
    __m512 x1 = _mm512_loadu_ps(x + i);
    __m512 x2 = _mm512_loadu_ps(x + half + i);
    __m512 c  = _mm512_loadu_ps(cos_p + i);
    __m512 s  = _mm512_loadu_ps(sin_p + i);
    _mm512_storeu_ps(x + i,        _mm512_fmsub_ps(x1, c, _mm512_mul_ps(x2, s)));
    _mm512_storeu_ps(x + half + i, _mm512_fmadd_ps(x2, c, _mm512_mul_ps(x1, s)));
  }
}

void* dspark_create(void* target_handle, int max_seq, int n_layers, int H, int I,
                    int n_q, int n_kv, int hd, int draft_V, int draft_V_pad,
                    int target_V, int markov_rank, int swa_win, float eps, float rope_theta,
                    const uint8_t* w_blob_src, size_t w_blob_bytes) {
  if (!target_handle || n_layers <= 0 || n_layers > DSPARK_MAX_LAYERS) return NULL;
  dspark_engine_t* d = (dspark_engine_t*)calloc(1, sizeof(dspark_engine_t));
  d->target = (so4_engine_t*)target_handle;
  d->max_seq = max_seq;
  d->n_layers = n_layers;
  d->H = H; d->I = I; d->n_q = n_q; d->n_kv = n_kv; d->hd = hd;
  d->kv_dim = n_kv * hd;
  d->draft_V = draft_V; d->draft_V_pad = draft_V_pad; d->target_V = target_V;
  d->markov_rank = markov_rank; d->swa_win = swa_win;
  d->eps = eps; d->rope_theta = rope_theta;

  d->w_blob_bytes = w_blob_bytes;
  size_t alloc_b = ((w_blob_bytes + 63u) & ~63u);
  d->w_blob = (uint8_t*)aligned_alloc(64, alloc_b);
  memcpy(d->w_blob, w_blob_src, w_blob_bytes);

  so4_build_k5_io_maps(H,     d->k5_map_H,  d->k3_map_H);
  so4_build_k5_io_maps(I,     d->k5_map_I,  d->k3_map_I);
  so4_build_k5_io_maps(4 * H, d->k5_map_4H, d->k3_map_4H);
  so4_build_kt_map(H,     d->kt_map_H);
  so4_build_kt_map(I,     d->kt_map_I);
  so4_build_kt_map(4 * H, d->kt_map_4H);

  // Precompute RoPE cos/sin [max_seq, hd/2]
  int half = hd >> 1;
  d->rope_cos = (float*)aligned_alloc(64, (size_t)max_seq * half * sizeof(float));
  d->rope_sin = (float*)aligned_alloc(64, (size_t)max_seq * half * sizeof(float));
  double inv_f[128];
  for (int i = 0; i < half; ++i) inv_f[i] = 1.0 / pow((double)rope_theta, (double)(2 * i) / (double)hd);
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < max_seq; ++p) {
    float* cp = d->rope_cos + (size_t)p * half;
    float* sp = d->rope_sin + (size_t)p * half;
    for (int i = 0; i < half; ++i) {
      double ang = (double)p * inv_f[i];
      cp[i] = (float)cos(ang);
      sp[i] = (float)sin(ang);
    }
  }

  // Allocate aligned scratch buffers
  d->buf_aux    = (float*)aligned_alloc(64, (size_t)8 * 4 * H * sizeof(float));
  d->buf_ctx    = (float*)aligned_alloc(64, (size_t)8 * H * sizeof(float));
  d->buf_hq     = (float*)aligned_alloc(64, (size_t)8 * H * sizeof(float));
  d->buf_xn     = (float*)aligned_alloc(64, (size_t)8 * H * sizeof(float));
  d->buf_q      = (float*)aligned_alloc(64, (size_t)8 * H * sizeof(float));
  d->buf_kv     = (float*)aligned_alloc(64, (size_t)8 * 2 * d->kv_dim * sizeof(float));
  d->buf_ao     = (float*)aligned_alloc(64, (size_t)8 * H * sizeof(float));
  d->buf_w13    = (float*)aligned_alloc(64, (size_t)8 * 2 * I * sizeof(float));
  d->buf_act    = (float*)aligned_alloc(64, (size_t)8 * I * sizeof(float));
  d->buf_logits = (float*)aligned_alloc(64, (size_t)8 * draft_V_pad * sizeof(float));
  d->buf_mw1    = (float*)aligned_alloc(64, (size_t)markov_rank * sizeof(float));
  d->buf_xu8    = (uint8_t*)aligned_alloc(64, (size_t)8 * 4 * H);
  d->buf_yi32   = (int32_t*)aligned_alloc(64, (size_t)8 * draft_V_pad * sizeof(int32_t));
  d->d2t_abs    = (int32_t*)aligned_alloc(64, (size_t)draft_V * sizeof(int32_t));
  return d;
}

void dspark_set_heads(void* handle,
                      size_t fc_off, size_t fc_len, const float* fc_su, const float* fc_sv, const float* fc_rs,
                      const float* hidden_norm, const float* final_norm,
                      size_t lm_off, size_t lm_len, const float* lm_su, const float* lm_sv, const float* lm_rs,
                      const uint16_t* markov_w1, const uint16_t* markov_w2,
                      const float* conf_w, float conf_b, const int32_t* d2t_abs) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  dspark_init_lin(d, &d->fc,      &d->wv_fc, d->k5_map_4H, d->k3_map_4H, fc_off, fc_len, d->H, 4 * d->H, fc_su, fc_sv, fc_rs);
  dspark_init_lin(d, &d->lm_head, &d->wv_lm, d->k5_map_H,  d->k3_map_H,  lm_off, lm_len, d->draft_V_pad, d->H, lm_su, lm_sv, lm_rs);
  d->hidden_norm = hidden_norm;
  d->final_norm = final_norm;
  d->markov_w1 = markov_w1;
  d->markov_w2 = markov_w2;
  if (markov_w2 && d->markov_rank > 0) {
    size_t nb = (((size_t)d->draft_V * sizeof(float) + 63u) & ~63u);
    d->markov_w2_norm = (float*)aligned_alloc(64, nb);
    int r_dim = d->markov_rank;
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < d->draft_V; ++v) {
      const uint16_t* w2r = markov_w2 + (size_t)v * r_dim;
      __m512 acc = _mm512_setzero_ps();
      for (int j = 0; j < r_dim; j += 16) {
        __m512 b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2r + j))), 16));
        acc = _mm512_fmadd_ps(b, b, acc);
      }
      d->markov_w2_norm[v] = sqrtf(_mm512_reduce_add_ps(acc));
    }
  }
  d->conf_w = conf_w;
  d->conf_b = conf_b;
  memcpy(d->d2t_abs, d2t_abs, (size_t)d->draft_V * sizeof(int32_t));
}

void dspark_set_layer(void* handle, int l, int layer_type,
                      const float* input_ln, const float* post_attn_ln,
                      const float* q_norm, const float* k_norm,
                      const size_t* offs, const size_t* lens,
                      const float** sus, const float** svs, const float** rss) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  dspark_layer_t* L = &d->layers[l];
  L->layer_type = layer_type;
  L->input_ln = input_ln;
  L->post_attn_ln = post_attn_ln;
  L->q_norm = q_norm;
  L->k_norm = k_norm;
  dspark_init_lin(d, &L->q_proj,  &L->wv_q,   d->k5_map_H, d->k3_map_H, offs[0], lens[0], d->H,          d->H, sus[0], svs[0], rss[0]);
  dspark_init_lin(d, &L->kv_proj, &L->wv_kv,  d->k5_map_H, d->k3_map_H, offs[1], lens[1], 2 * d->kv_dim, d->H, sus[1], svs[1], rss[1]);
  dspark_init_lin(d, &L->o_proj,  &L->wv_o,   d->k5_map_H, d->k3_map_H, offs[2], lens[2], d->H,          d->H, sus[2], svs[2], rss[2]);
  dspark_init_lin(d, &L->w13,     &L->wv_w13, d->k5_map_H, d->k3_map_H, offs[3], lens[3], 2 * d->I,      d->H, sus[3], svs[3], rss[3]);
  dspark_init_lin(d, &L->w2,      &L->wv_w2,  d->k5_map_I, d->k3_map_I, offs[4], lens[4], d->H,          d->I, sus[4], svs[4], rss[4]);

  size_t slots = (size_t)d->max_seq;
  size_t bytes = ((slots * (size_t)d->kv_dim * sizeof(uint16_t) + 63u) & ~63u);
  L->k_ctx = (uint16_t*)aligned_alloc(64, bytes);
  L->v_ctx = (uint16_t*)aligned_alloc(64, bytes);
}

void dspark_reset(void* handle) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  if (d) d->ctx_len = 0;
}

void dspark_rollback(void* handle, int new_ctx_len) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  if (d && new_ctx_len >= 0 && new_ctx_len <= d->ctx_len) d->ctx_len = new_ctx_len;
}

void dspark_ingest_ctx(void* handle, int start_pos, int n_tokens) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  if (!d || n_tokens <= 0) return;
  so4_engine_t* e = d->target;
  if (!e->aux_enabled || !e->aux_bf16 || n_tokens > e->aux_n_tokens) return;
  double t0 = so4_now_s();
  int H = d->H, kv_dim = d->kv_dim, n_kv = d->n_kv, hd = d->hd, half = hd >> 1;

  for (int off = 0; off < n_tokens; off += 8) {
    int m_cnt = n_tokens - off;
    if (m_cnt > 8) m_cnt = 8;
    // 1. Convert aux_bf16[off..off+m_cnt-1] -> float32
    dspark_bf16_to_f32_vec(e->aux_bf16 + (size_t)off * 4 * H, d->buf_aux, m_cnt * 4 * H);
    // 2. fc: [m_cnt, 4*H] -> [m_cnt, H], then hidden_norm
    dspark_linear_vnni(d, &d->fc, d->wv_fc, d->kt_map_4H, d->buf_aux, d->buf_ctx, m_cnt);
    for (int m = 0; m < m_cnt; ++m)
      so4_rmsnorm_row(d->buf_ctx + (size_t)m * H, d->hidden_norm, d->buf_ctx + (size_t)m * H, H, d->eps);

    // 3. Project context K, V for each of the 4 DSpark layers (directly from hidden_norm(fc(aux)))
    for (int l = 0; l < d->n_layers; ++l) {
      dspark_layer_t* L = &d->layers[l];
      dspark_linear_vnni(d, &L->kv_proj, L->wv_kv, d->kt_map_H, d->buf_ctx, d->buf_kv, m_cnt);
      for (int m = 0; m < m_cnt; ++m) {
        int pos = start_pos + off + m;
        if (pos >= d->max_seq) continue;
        float* k_row = d->buf_kv + (size_t)m * (2 * kv_dim);
        float* v_row = k_row + kv_dim;
        const float* cp = d->rope_cos + (size_t)pos * half;
        const float* sp = d->rope_sin + (size_t)pos * half;
        for (int kh = 0; kh < n_kv; ++kh) {
          float* kh_p = k_row + kh * hd;
          so4_rmsnorm_row(kh_p, L->k_norm, kh_p, hd, d->eps);
          dspark_apply_rope_head(kh_p, cp, sp, hd);
        }
        int dst_slot = pos;
        dspark_f32_to_bf16_vec(k_row, L->k_ctx + (size_t)dst_slot * kv_dim, kv_dim);
        dspark_f32_to_bf16_vec(v_row, L->v_ctx + (size_t)dst_slot * kv_dim, kv_dim);
      }
    }
  }
  d->ctx_len = start_pos + n_tokens;
  d->t_ingest_s += so4_now_s() - t0;
}

static inline float dspark_dot_f32_bf16_128(const float* q, const uint16_t* kb) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  for (int i = 0; i < 128; i += 32) {
    __m512 k0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb + i))), 16));
    __m512 k1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb + i + 16))), 16));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),      k0, acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16), k1, acc1);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

static inline float dspark_dot_f32_f32_128(const float* q, const float* k) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  for (int i = 0; i < 128; i += 32) {
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),      _mm512_loadu_ps(k + i),      acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16), _mm512_loadu_ps(k + i + 16), acc1);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

int dspark_draft_block(void* handle, const float* block_emb_8xH, int anchor_pos,
                       int anchor_tok_id, int max_draft, int* out_draft_ids) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  if (!d || max_draft <= 0 || max_draft > 7 || anchor_pos <= 0 || anchor_pos + 8 > d->max_seq) return 0;
  double t0 = so4_now_s();
  const int B_blk = 8;
  int H = d->H, I = d->I, n_q = d->n_q, n_kv = d->n_kv, hd = d->hd, kv_dim = d->kv_dim, half = hd >> 1;
  int rep = n_q / n_kv;
  float scale = 1.0f / sqrtf((float)hd);

  memcpy(d->buf_hq, block_emb_8xH, (size_t)B_blk * H * sizeof(float));

  // Context visible: [0 .. c_end - 1], where c_end = min(ctx_len, anchor_pos)
  // In DSpark (sample_from_anchor=true), ctx[P-1] (which generated anchor_tok x_P) sits at RoPE pos P-1,
  // and the query block [x_P, MASK x 7] ALSO starts at RoPE pos P-1 (verified 83.3% pos0 / EAL 3.18!).
  int c_end = (d->ctx_len < anchor_pos) ? d->ctx_len : anchor_pos;
  int q_base = anchor_pos - 1;

  for (int l = 0; l < d->n_layers; ++l) {
    dspark_layer_t* L = &d->layers[l];
    for (int m = 0; m < B_blk; ++m)
      so4_rmsnorm_row(d->buf_hq + (size_t)m * H, L->input_ln, d->buf_xn + (size_t)m * H, H, d->eps);

    dspark_linear_vnni(d, &L->q_proj,  L->wv_q,  d->kt_map_H, d->buf_xn, d->buf_q,  B_blk);
    dspark_linear_vnni(d, &L->kv_proj, L->wv_kv, d->kt_map_H, d->buf_xn, d->buf_kv, B_blk);

    // Apply per-head QK-norm + RoPE at q_base .. q_base + 7 (anchor_pos - 1 .. anchor_pos + 6)
    for (int m = 0; m < B_blk; ++m) {
      int pos = q_base + m;
      const float* cp = d->rope_cos + (size_t)pos * half;
      const float* sp = d->rope_sin + (size_t)pos * half;
      float* qm = d->buf_q + (size_t)m * H;
      for (int qh = 0; qh < n_q; ++qh) {
        so4_rmsnorm_row(qm + qh * hd, L->q_norm, qm + qh * hd, hd, d->eps);
        dspark_apply_rope_head(qm + qh * hd, cp, sp, hd);
      }
      float* km = d->buf_kv + (size_t)m * (2 * kv_dim);
      for (int kh = 0; kh < n_kv; ++kh) {
        so4_rmsnorm_row(km + kh * hd, L->k_norm, km + kh * hd, hd, d->eps);
        dspark_apply_rope_head(km + kh * hd, cp, sp, hd);
      }
    }

    // Parallel GQA attention over context [c_start..c_end-1] + all 8 query positions (bidirectional block!)
    if (L->layer_type == 1 && c_end >= 512 && rep == 4 && hd == 128) {
      // Split-KV + 32-Query Shared-KV FlashDecoding (4 KV heads x 4 time splits = 16 threads!):
      // Reads K_ctx, V_ctx ONCE from DRAM instead of 32x -> 32x less DRAM traffic at 100K+ context!
      const int n_splits = 4;
      int chunk_t = (c_end + n_splits - 1) / n_splits;
      // Partial buffers on stack/heap: [n_kv][n_splits][8][4][128] = 4*4*32*128*4B = 256 KiB (tiny!)
      float* p_acc = (float*)aligned_alloc(64, (size_t)n_kv * n_splits * 32 * 128 * sizeof(float));
      float  p_max[4][4][32];
      float  p_sum[4][4][32];

      #pragma omp parallel for collapse(2) schedule(static)
      for (int kh = 0; kh < n_kv; ++kh) {
        for (int sp = 0; sp < n_splits; ++sp) {
          int t_beg = sp * chunk_t;
          int t_end = t_beg + chunk_t;
          if (t_end > c_end) t_end = c_end;
          float* acc_base = p_acc + ((size_t)(kh * n_splits + sp) * 32) * 128;
          memset(acc_base, 0, (size_t)32 * 128 * sizeof(float));
          for (int q = 0; q < 32; ++q) { p_max[kh][sp][q] = -1e30f; p_sum[kh][sp][q] = 0.0f; }

          const float* qptrs[32];
          for (int m = 0; m < B_blk; ++m)
            for (int r = 0; r < 4; ++r)
              qptrs[m * 4 + r] = d->buf_q + (size_t)m * H + (kh * 4 + r) * 128;

          for (int t = t_beg; t < t_end; ++t) {
            const uint16_t* kb = L->k_ctx + (size_t)t * kv_dim + kh * 128;
            __m512 k0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb +   0))), 16));
            __m512 k1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb +  16))), 16));
            __m512 k2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb +  32))), 16));
            __m512 k3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb +  48))), 16));
            __m512 k4 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb +  64))), 16));
            __m512 k5 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb +  80))), 16));
            __m512 k6 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb +  96))), 16));
            __m512 k7 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(kb + 112))), 16));

            float scs[32];
            uint32_t active_mask = 0;
            for (int q = 0; q < 32; ++q) {
              const float* qp = qptrs[q];
              __m512 d0 = _mm512_mul_ps(_mm512_loadu_ps(qp +   0), k0);
              __m512 d1 = _mm512_mul_ps(_mm512_loadu_ps(qp +  16), k1);
              d0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp +  32), k2, d0);
              d1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp +  48), k3, d1);
              d0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp +  64), k4, d0);
              d1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp +  80), k5, d1);
              d0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp +  96), k6, d0);
              d1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp + 112), k7, d1);
              float sc = _mm512_reduce_add_ps(_mm512_add_ps(d0, d1)) * scale;
              scs[q] = sc;
              if (sc > p_max[kh][sp][q] - 16.0f) active_mask |= (1u << q);
            }
            if (!active_mask) continue;

            const uint16_t* vb = L->v_ctx + (size_t)t * kv_dim + kh * 128;
            __m512 v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +   0))), 16));
            __m512 v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  16))), 16));
            __m512 v2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  32))), 16));
            __m512 v3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  48))), 16));
            __m512 v4 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  64))), 16));
            __m512 v5 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  80))), 16));
            __m512 v6 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  96))), 16));
            __m512 v7 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb + 112))), 16));

            while (active_mask) {
              int q = __builtin_ctz(active_mask);
              active_mask &= active_mask - 1u;
              float sc = scs[q];
              float* ac = acc_base + (size_t)q * 128;
              float ms = p_max[kh][sp][q];
              if (sc > ms) {
                float corr = expf(ms - sc);
                __m512 vc = _mm512_set1_ps(corr);
                _mm512_store_ps(ac +   0, _mm512_fmadd_ps(_mm512_load_ps(ac +   0), vc, v0));
                _mm512_store_ps(ac +  16, _mm512_fmadd_ps(_mm512_load_ps(ac +  16), vc, v1));
                _mm512_store_ps(ac +  32, _mm512_fmadd_ps(_mm512_load_ps(ac +  32), vc, v2));
                _mm512_store_ps(ac +  48, _mm512_fmadd_ps(_mm512_load_ps(ac +  48), vc, v3));
                _mm512_store_ps(ac +  64, _mm512_fmadd_ps(_mm512_load_ps(ac +  64), vc, v4));
                _mm512_store_ps(ac +  80, _mm512_fmadd_ps(_mm512_load_ps(ac +  80), vc, v5));
                _mm512_store_ps(ac +  96, _mm512_fmadd_ps(_mm512_load_ps(ac +  96), vc, v6));
                _mm512_store_ps(ac + 112, _mm512_fmadd_ps(_mm512_load_ps(ac + 112), vc, v7));
                p_sum[kh][sp][q] = p_sum[kh][sp][q] * corr + 1.0f;
                p_max[kh][sp][q] = sc;
              } else {
                float w = expf(sc - ms);
                __m512 vw = _mm512_set1_ps(w);
                _mm512_store_ps(ac +   0, _mm512_fmadd_ps(vw, v0, _mm512_load_ps(ac +   0)));
                _mm512_store_ps(ac +  16, _mm512_fmadd_ps(vw, v1, _mm512_load_ps(ac +  16)));
                _mm512_store_ps(ac +  32, _mm512_fmadd_ps(vw, v2, _mm512_load_ps(ac +  32)));
                _mm512_store_ps(ac +  48, _mm512_fmadd_ps(vw, v3, _mm512_load_ps(ac +  48)));
                _mm512_store_ps(ac +  64, _mm512_fmadd_ps(vw, v4, _mm512_load_ps(ac +  64)));
                _mm512_store_ps(ac +  80, _mm512_fmadd_ps(vw, v5, _mm512_load_ps(ac +  80)));
                _mm512_store_ps(ac +  96, _mm512_fmadd_ps(vw, v6, _mm512_load_ps(ac +  96)));
                _mm512_store_ps(ac + 112, _mm512_fmadd_ps(vw, v7, _mm512_load_ps(ac + 112)));
                p_sum[kh][sp][q] += w;
              }
            }
          }
        }
      }

      // Merge 4 splits + 8 intra-block bidirectional query tokens
      #pragma omp parallel for collapse(2) schedule(static)
      for (int m = 0; m < B_blk; ++m) {
        for (int qh = 0; qh < n_q; ++qh) {
          int kh = qh >> 2;
          int q = m * 4 + (qh & 3);
          float max_s = -1e30f;
          for (int sp = 0; sp < n_splits; ++sp)
            if (p_max[kh][sp][q] > max_s) max_s = p_max[kh][sp][q];
          const float* qv = d->buf_q + (size_t)m * H + qh * 128;
          float bsc[8];
          for (int j = 0; j < B_blk; ++j) {
            const float* kj = d->buf_kv + (size_t)j * (2 * kv_dim) + kh * 128;
            bsc[j] = dspark_dot_f32_f32_128(qv, kj) * scale;
            if (bsc[j] > max_s) max_s = bsc[j];
          }
          __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
          __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
          float sum_e = 0.0f;
          for (int sp = 0; sp < n_splits; ++sp) {
            if (p_sum[kh][sp][q] <= 0.0f) continue;
            float cf = expf(p_max[kh][sp][q] - max_s);
            sum_e += p_sum[kh][sp][q] * cf;
            __m512 vc = _mm512_set1_ps(cf);
            const float* ac = p_acc + ((size_t)(kh * n_splits + sp) * 32 + (size_t)q) * 128;
            a0 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac +   0), a0); a1 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac +  16), a1);
            a2 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac +  32), a2); a3 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac +  48), a3);
            a4 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac +  64), a4); a5 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac +  80), a5);
            a6 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac +  96), a6); a7 = _mm512_fmadd_ps(vc, _mm512_load_ps(ac + 112), a7);
          }
          for (int j = 0; j < B_blk; ++j) {
            float w = expf(bsc[j] - max_s);
            sum_e += w;
            __m512 vw = _mm512_set1_ps(w);
            const float* vj = d->buf_kv + (size_t)j * (2 * kv_dim) + kv_dim + kh * 128;
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +   0), a0); a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  16), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  32), a2); a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  48), a3);
            a4 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  64), a4); a5 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  80), a5);
            a6 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  96), a6); a7 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj + 112), a7);
          }
          __m512 vinv = _mm512_set1_ps(1.0f / sum_e);
          float* dst = d->buf_ao + (size_t)m * H + qh * 128;
          _mm512_storeu_ps(dst +   0, _mm512_mul_ps(a0, vinv)); _mm512_storeu_ps(dst +  16, _mm512_mul_ps(a1, vinv));
          _mm512_storeu_ps(dst +  32, _mm512_mul_ps(a2, vinv)); _mm512_storeu_ps(dst +  48, _mm512_mul_ps(a3, vinv));
          _mm512_storeu_ps(dst +  64, _mm512_mul_ps(a4, vinv)); _mm512_storeu_ps(dst +  80, _mm512_mul_ps(a5, vinv));
          _mm512_storeu_ps(dst +  96, _mm512_mul_ps(a6, vinv)); _mm512_storeu_ps(dst + 112, _mm512_mul_ps(a7, vinv));
        }
      }
      free(p_acc);
    } else {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int m = 0; m < B_blk; ++m) {
      for (int qh = 0; qh < n_q; ++qh) {
        int kh = qh / rep;
        const float* qv = d->buf_q + (size_t)m * H + qh * hd;
        int q_pos = q_base + m;
        int c_start = 0;
        if (L->layer_type == 0) {
          c_start = q_pos - (d->swa_win - 1);
          if (c_start < 0) c_start = 0;
        }
        // Online softmax FlashAttention in 8 AVX-512 registers (128 dims!)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
        float max_s = -1e30f, sum_e = 0.0f;

        for (int t = c_start; t < c_end; ++t) {
          int slot_t = t;
          const uint16_t* kb = L->k_ctx + (size_t)slot_t * kv_dim + kh * hd;
          const uint16_t* vb = L->v_ctx + (size_t)slot_t * kv_dim + kh * hd;
          float sc = dspark_dot_f32_bf16_128(qv, kb) * scale;
          if (sc > max_s) {
            float corr = expf(max_s - sc);
            __m512 vc = _mm512_set1_ps(corr);
            a0 = _mm512_mul_ps(a0, vc); a1 = _mm512_mul_ps(a1, vc); a2 = _mm512_mul_ps(a2, vc); a3 = _mm512_mul_ps(a3, vc);
            a4 = _mm512_mul_ps(a4, vc); a5 = _mm512_mul_ps(a5, vc); a6 = _mm512_mul_ps(a6, vc); a7 = _mm512_mul_ps(a7, vc);
            sum_e = sum_e * corr + 1.0f;
            max_s = sc;
            a0 = _mm512_add_ps(a0, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +   0))), 16)));
            a1 = _mm512_add_ps(a1, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  16))), 16)));
            a2 = _mm512_add_ps(a2, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  32))), 16)));
            a3 = _mm512_add_ps(a3, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  48))), 16)));
            a4 = _mm512_add_ps(a4, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  64))), 16)));
            a5 = _mm512_add_ps(a5, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  80))), 16)));
            a6 = _mm512_add_ps(a6, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  96))), 16)));
            a7 = _mm512_add_ps(a7, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb + 112))), 16)));
          } else {
            float w = expf(sc - max_s);
            __m512 vw = _mm512_set1_ps(w);
            sum_e += w;
            a0 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +   0))), 16)), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  16))), 16)), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  32))), 16)), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  48))), 16)), a3);
            a4 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  64))), 16)), a4);
            a5 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  80))), 16)), a5);
            a6 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb +  96))), 16)), a6);
            a7 = _mm512_fmadd_ps(vw, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(vb + 112))), 16)), a7);
          }
        }
        // Plus all 8 query positions (bidirectional intra-block attention)
        for (int j = 0; j < B_blk; ++j) {
          const float* kj = d->buf_kv + (size_t)j * (2 * kv_dim) + kh * hd;
          const float* vj = d->buf_kv + (size_t)j * (2 * kv_dim) + kv_dim + kh * hd;
          float sc = dspark_dot_f32_f32_128(qv, kj) * scale;
          if (sc > max_s) {
            float corr = expf(max_s - sc);
            __m512 vc = _mm512_set1_ps(corr);
            a0 = _mm512_mul_ps(a0, vc); a1 = _mm512_mul_ps(a1, vc); a2 = _mm512_mul_ps(a2, vc); a3 = _mm512_mul_ps(a3, vc);
            a4 = _mm512_mul_ps(a4, vc); a5 = _mm512_mul_ps(a5, vc); a6 = _mm512_mul_ps(a6, vc); a7 = _mm512_mul_ps(a7, vc);
            sum_e = sum_e * corr + 1.0f;
            max_s = sc;
            a0 = _mm512_add_ps(a0, _mm512_loadu_ps(vj +   0)); a1 = _mm512_add_ps(a1, _mm512_loadu_ps(vj +  16));
            a2 = _mm512_add_ps(a2, _mm512_loadu_ps(vj +  32)); a3 = _mm512_add_ps(a3, _mm512_loadu_ps(vj +  48));
            a4 = _mm512_add_ps(a4, _mm512_loadu_ps(vj +  64)); a5 = _mm512_add_ps(a5, _mm512_loadu_ps(vj +  80));
            a6 = _mm512_add_ps(a6, _mm512_loadu_ps(vj +  96)); a7 = _mm512_add_ps(a7, _mm512_loadu_ps(vj + 112));
          } else {
            float w = expf(sc - max_s);
            __m512 vw = _mm512_set1_ps(w);
            sum_e += w;
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +   0), a0); a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  16), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  32), a2); a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  48), a3);
            a4 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  64), a4); a5 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  80), a5);
            a6 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj +  96), a6); a7 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vj + 112), a7);
          }
        }
        __m512 vinv = _mm512_set1_ps(1.0f / sum_e);
        float* dst = d->buf_ao + (size_t)m * H + qh * hd;
        _mm512_storeu_ps(dst +   0, _mm512_mul_ps(a0, vinv)); _mm512_storeu_ps(dst +  16, _mm512_mul_ps(a1, vinv));
        _mm512_storeu_ps(dst +  32, _mm512_mul_ps(a2, vinv)); _mm512_storeu_ps(dst +  48, _mm512_mul_ps(a3, vinv));
        _mm512_storeu_ps(dst +  64, _mm512_mul_ps(a4, vinv)); _mm512_storeu_ps(dst +  80, _mm512_mul_ps(a5, vinv));
        _mm512_storeu_ps(dst +  96, _mm512_mul_ps(a6, vinv)); _mm512_storeu_ps(dst + 112, _mm512_mul_ps(a7, vinv));
      }
    }
    }

    // o_proj + residual
    dspark_linear_vnni(d, &L->o_proj, L->wv_o, d->kt_map_H, d->buf_ao, d->buf_xn, B_blk);
    for (int i = 0; i < B_blk * H; i += 16)
      _mm512_storeu_ps(d->buf_hq + i, _mm512_add_ps(_mm512_loadu_ps(d->buf_hq + i), _mm512_loadu_ps(d->buf_xn + i)));

    // post_attn_ln + w13 + SwiGLU + w2 + residual
    for (int m = 0; m < B_blk; ++m)
      so4_rmsnorm_row(d->buf_hq + (size_t)m * H, L->post_attn_ln, d->buf_xn + (size_t)m * H, H, d->eps);
    dspark_linear_vnni(d, &L->w13, L->wv_w13, d->kt_map_H, d->buf_xn, d->buf_w13, B_blk);
    for (int m = 0; m < B_blk; ++m) {
      const float* w1 = d->buf_w13 + (size_t)m * (2 * I);
      const float* w3 = w1 + I;
      float* dst = d->buf_act + (size_t)m * I;
      for (int i = 0; i < I; i += 16)
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(so4_fast_silu_avx512(_mm512_loadu_ps(w1 + i)), _mm512_loadu_ps(w3 + i)));
    }
    dspark_linear_vnni(d, &L->w2, L->wv_w2, d->kt_map_I, d->buf_act, d->buf_xn, B_blk);
    for (int i = 0; i < B_blk * H; i += 16)
      _mm512_storeu_ps(d->buf_hq + i, _mm512_add_ps(_mm512_loadu_ps(d->buf_hq + i), _mm512_loadu_ps(d->buf_xn + i)));
  }

  // Final norm + 32K draft lm_head (only need max_draft rows 0..max_draft-1!)
  for (int m = 0; m < max_draft; ++m)
    so4_rmsnorm_row(d->buf_hq + (size_t)m * H, d->final_norm, d->buf_xn + (size_t)m * H, H, d->eps);
  dspark_linear_vnni(d, &d->lm_head, d->wv_lm, d->kt_map_H, d->buf_xn, d->buf_logits, max_draft);

  // Sequential Markov head: k = 0 .. max_draft - 1 (100% exact argmax via Cauchy-Schwarz upper-bound pruning!)
  int prev_tok = anchor_tok_id;
  int r_dim = d->markov_rank;
  int dV = d->draft_V;
  for (int k = 0; k < max_draft; ++k) {
    const float* base_lg = d->buf_logits + (size_t)k * d->draft_V_pad;
    int best_v = 0;
    float best_sc = -1e30f;
    if (d->markov_w1 && d->markov_w2 && d->markov_w2_norm && prev_tok >= 0 && prev_tok < d->target_V) {
      dspark_bf16_to_f32_vec(d->markov_w1 + (size_t)prev_tok * r_dim, d->buf_mw1, r_dim);
      const float* mw1 = d->buf_mw1;
      __m512 vn = _mm512_setzero_ps();
      for (int j = 0; j < r_dim; j += 16) {
        __m512 x = _mm512_loadu_ps(mw1 + j);
        vn = _mm512_fmadd_ps(x, x, vn);
      }
      float norm_mw1 = sqrtf(_mm512_reduce_add_ps(vn));

      // Seed exact lower bound from top-1 base_lg candidate (eliminates >99.5% of rows immediately!)
      int v_seed = 0;
      float b_max = base_lg[0];
      for (int v = 1; v < dV; ++v) {
        if (base_lg[v] > b_max) { b_max = base_lg[v]; v_seed = v; }
      }
      {
        const uint16_t* w2s = d->markov_w2 + (size_t)v_seed * r_dim;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        for (int j = 0; j < r_dim; j += 32) {
          __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2s + j))), 16));
          __m512 b1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2s + j + 16))), 16));
          a0 = _mm512_fmadd_ps(_mm512_loadu_ps(mw1 + j),      b0, a0);
          a1 = _mm512_fmadd_ps(_mm512_loadu_ps(mw1 + j + 16), b1, a1);
        }
        best_v = v_seed;
        best_sc = base_lg[v_seed] + _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
      }

      const float* w2n = d->markov_w2_norm;
      for (int v = 0; v < dV; ++v) {
        if (base_lg[v] + norm_mw1 * w2n[v] < best_sc) continue;
        const uint16_t* w2r = d->markov_w2 + (size_t)v * r_dim;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        for (int j = 0; j < r_dim; j += 32) {
          __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2r + j))), 16));
          __m512 b1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w2r + j + 16))), 16));
          a0 = _mm512_fmadd_ps(_mm512_loadu_ps(mw1 + j),      b0, a0);
          a1 = _mm512_fmadd_ps(_mm512_loadu_ps(mw1 + j + 16), b1, a1);
        }
        float sc = base_lg[v] + _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        if (sc > best_sc || (sc == best_sc && v < best_v)) { best_sc = sc; best_v = v; }
      }
    } else {
      for (int v = 0; v < dV; ++v) {
        if (base_lg[v] > best_sc) { best_sc = base_lg[v]; best_v = v; }
      }
    }
    int tok_k = d->d2t_abs[best_v];
    out_draft_ids[k] = tok_k;
    prev_tok = tok_k;
  }

  d->t_draft_s += so4_now_s() - t0;
  d->draft_calls++;
  return max_draft;
}

void dspark_get_timing(void* handle, double* out_ingest_s, double* out_draft_s, int* out_calls, int* out_ctx_len) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  if (!d) return;
  if (out_ingest_s) *out_ingest_s = d->t_ingest_s;
  if (out_draft_s)  *out_draft_s  = d->t_draft_s;
  if (out_calls)    *out_calls    = d->draft_calls;
  if (out_ctx_len)  *out_ctx_len  = d->ctx_len;
}

void dspark_destroy(void* handle) {
  dspark_engine_t* d = (dspark_engine_t*)handle;
  if (!d) return;
  if (d->fc.w_sum) free(d->fc.w_sum);
  if (d->lm_head.w_sum) free(d->lm_head.w_sum);
  free(d->wv_fc); free(d->wv_lm);
  for (int l = 0; l < d->n_layers; ++l) {
    dspark_layer_t* L = &d->layers[l];
    if (L->q_proj.w_sum) free(L->q_proj.w_sum);
    if (L->kv_proj.w_sum) free(L->kv_proj.w_sum);
    if (L->o_proj.w_sum) free(L->o_proj.w_sum);
    if (L->w13.w_sum) free(L->w13.w_sum);
    if (L->w2.w_sum) free(L->w2.w_sum);
    free(L->wv_q); free(L->wv_kv); free(L->wv_o); free(L->wv_w13); free(L->wv_w2);
    if (L->k_ctx) free(L->k_ctx);
    if (L->v_ctx) free(L->v_ctx);
  }
  free(d->w_blob); free(d->rope_cos); free(d->rope_sin);
  free(d->buf_aux); free(d->buf_ctx); free(d->buf_hq); free(d->buf_xn);
  free(d->buf_q); free(d->buf_kv); free(d->buf_ao); free(d->buf_w13);
  free(d->buf_act); free(d->buf_logits); free(d->buf_mw1); free(d->buf_xu8); free(d->buf_yi32);
  free(d->d2t_abs); free(d->markov_w2_norm);
  free(d);
}
