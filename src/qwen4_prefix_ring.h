#pragma once
// Q5.1 PrefixRingCache: Pure-C 7-round BLAKE3-128 Chunked Deduplicated QSA KV Pool
// Deduplicates immutable 128-token QSA KV blocks (10 QSA layers x 2 KV heads x 128 tokens + 32 idx_comp_k blocks)
// across growing multi-turn conversations and shared-prefix branches via a refcounted prefix DAG.
// Collision-safe: every block verifies parent pointer equality + exact 128-token memcmp.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define Q4_PRING_BLK_TOK   128
#define Q4_PRING_BUCKETS   4096u  // power of 2
#define Q4_PRING_IDX_BLKS  (Q4_PRING_BLK_TOK / Q4_IDX_COMP)  // 128 / 4 = 32

typedef struct q4_qsa_block_s {
  uint64_t h_lo;
  uint64_t h_hi;
  int32_t  block_idx;
  int32_t  refcount;
  int32_t  tokens[Q4_PRING_BLK_TOK];
  struct q4_qsa_block_s* parent;
  struct q4_qsa_block_s* next;
  size_t   bytes;
  int8_t*   qsa_k_q;     // [20][128][256]
  float*    qsa_k_sc;    // [20][128]
  int32_t*  qsa_k_sum;   // [20][128]
  int8_t*   qsa_v_q;     // [20][128][256]
  float*    qsa_v_sc;    // [20][128]
  uint16_t* idx_comp_k;  // [10][32][128]
} q4_qsa_block_t;

typedef struct {
  q4_qsa_block_t* buckets[Q4_PRING_BUCKETS];
  uint64_t unique_blocks;
  uint64_t total_refs;
  uint64_t bytes_resident;
  uint64_t reused_blocks;
  uint64_t bytes_saved;
} q4_qsa_pool_t;

static inline uint32_t q4_b3_rotr32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static inline void q4_b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  s[a] = s[a] + s[b] + mx;
  s[d] = q4_b3_rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];
  s[b] = q4_b3_rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my;
  s[d] = q4_b3_rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];
  s[b] = q4_b3_rotr32(s[b] ^ s[c], 7);
}

static inline void q4_b3_round(uint32_t s[16], const uint32_t m[16]) {
  q4_b3_g(s, 0, 4, 8, 12, m[0], m[1]);
  q4_b3_g(s, 1, 5, 9, 13, m[2], m[3]);
  q4_b3_g(s, 2, 6, 10, 14, m[4], m[5]);
  q4_b3_g(s, 3, 7, 11, 15, m[6], m[7]);
  q4_b3_g(s, 0, 5, 10, 15, m[8], m[9]);
  q4_b3_g(s, 1, 6, 11, 12, m[10], m[11]);
  q4_b3_g(s, 2, 7, 8, 13, m[12], m[13]);
  q4_b3_g(s, 3, 4, 9, 14, m[14], m[15]);
}

static inline void q4_b3_permute(uint32_t m[16]) {
  static const uint8_t P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  uint32_t t[16];
  for (int i = 0; i < 16; ++i) t[i] = m[P[i]];
  memcpy(m, t, sizeof(t));
}

static inline void q4_b3_compress(uint32_t cv[8], const uint32_t bw[16],
                                  uint32_t blen, uint64_t ctr, uint32_t flags) {
  static const uint32_t IV[8] = {
      0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
      0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
  };
  uint32_t s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      IV[0], IV[1], IV[2], IV[3],
      (uint32_t)ctr, (uint32_t)(ctr >> 32), blen, flags,
  };
  uint32_t m[16];
  memcpy(m, bw, sizeof(m));
  q4_b3_round(s, m); q4_b3_permute(m);
  q4_b3_round(s, m); q4_b3_permute(m);
  q4_b3_round(s, m); q4_b3_permute(m);
  q4_b3_round(s, m); q4_b3_permute(m);
  q4_b3_round(s, m); q4_b3_permute(m);
  q4_b3_round(s, m); q4_b3_permute(m);
  q4_b3_round(s, m);
  for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

static inline void q4_b3_init_qsa(uint32_t cv[8]) {
  static const uint32_t IV[8] = {
      0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
      0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
  };
  for (int i = 0; i < 8; ++i) cv[i] = IV[i];
  uint32_t sw[16] = {0x51534134u, 0x50524E47u, 1u, Q4_PRING_BLK_TOK};
  q4_b3_compress(cv, sw, 16, 0, 3u);
}

static inline void q4_b3_step_blk128(uint32_t cv[8], const int32_t* toks, uint64_t bidx,
                                     uint64_t* out_lo, uint64_t* out_hi) {
  for (int c = 0; c < 8; ++c) {
    uint32_t w[16];
    memcpy(w, toks + c * 16, sizeof(w));
    uint32_t fl = (c == 0 ? 1u : 0u) | (c == 7 ? (2u | 8u) : 0u);
    q4_b3_compress(cv, w, 64, (bidx << 3) | (uint64_t)c, fl);
  }
  *out_lo = (uint64_t)cv[0] | ((uint64_t)cv[1] << 32);
  *out_hi = (uint64_t)cv[2] | ((uint64_t)cv[3] << 32);
}

static inline uint32_t q4_qsa_pool_bucket(uint64_t h_lo, uint64_t h_hi, int32_t bidx) {
  uint64_t h = h_lo ^ (h_hi * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(uint32_t)bidx * 0xbf58476d1ce4e5b9ULL);
  return (uint32_t)((h ^ (h >> 32)) & (Q4_PRING_BUCKETS - 1u));
}

static inline q4_qsa_block_t* q4_qsa_pool_find(
    q4_qsa_pool_t* pool, uint64_t h_lo, uint64_t h_hi, int32_t bidx,
    const q4_qsa_block_t* parent, const int32_t* toks
) {
  uint32_t bi = q4_qsa_pool_bucket(h_lo, h_hi, bidx);
  for (q4_qsa_block_t* p = pool->buckets[bi]; p; p = p->next) {
    if (p->h_lo == h_lo && p->h_hi == h_hi && p->block_idx == bidx &&
        p->parent == parent && memcmp(p->tokens, toks, Q4_PRING_BLK_TOK * sizeof(int32_t)) == 0) {
      return p;
    }
  }
  return NULL;
}

static inline q4_qsa_block_t* q4_qsa_block_alloc(
    uint64_t h_lo, uint64_t h_hi, int32_t bidx, q4_qsa_block_t* parent, const int32_t* toks
) {
  const size_t n_kvh_all = (size_t)Q4_N_QSA * Q4_QSA_NKV;
  const size_t q_b  = n_kvh_all * Q4_PRING_BLK_TOK * Q4_QSA_D * sizeof(int8_t);
  const size_t s_b  = n_kvh_all * Q4_PRING_BLK_TOK * sizeof(float);
  const size_t ic_b = (size_t)Q4_N_QSA * Q4_PRING_IDX_BLKS * Q4_IDX_D * sizeof(uint16_t);
  q4_qsa_block_t* b = (q4_qsa_block_t*)calloc(1, sizeof(q4_qsa_block_t));
  if (!b) return NULL;
  b->h_lo = h_lo;
  b->h_hi = h_hi;
  b->block_idx = bidx;
  b->refcount = 1;
  b->parent = parent;
  memcpy(b->tokens, toks, Q4_PRING_BLK_TOK * sizeof(int32_t));
  b->qsa_k_q    = (int8_t*)  aligned_alloc(64, (q_b + 63) & ~(size_t)63);
  b->qsa_k_sc   = (float*)   aligned_alloc(64, (s_b + 63) & ~(size_t)63);
  b->qsa_k_sum  = (int32_t*) aligned_alloc(64, (s_b + 63) & ~(size_t)63);
  b->qsa_v_q    = (int8_t*)  aligned_alloc(64, (q_b + 63) & ~(size_t)63);
  b->qsa_v_sc   = (float*)   aligned_alloc(64, (s_b + 63) & ~(size_t)63);
  b->idx_comp_k = (uint16_t*)aligned_alloc(64, (ic_b + 63) & ~(size_t)63);
  b->bytes = 2 * q_b + 3 * s_b + ic_b;
  if (!b->qsa_k_q || !b->qsa_k_sc || !b->qsa_k_sum || !b->qsa_v_q || !b->qsa_v_sc || !b->idx_comp_k) {
    free(b->qsa_k_q); free(b->qsa_k_sc); free(b->qsa_k_sum);
    free(b->qsa_v_q); free(b->qsa_v_sc); free(b->idx_comp_k);
    free(b);
    return NULL;
  }
  return b;
}

static inline void q4_qsa_block_free_mem(q4_qsa_block_t* b) {
  if (!b) return;
  free(b->qsa_k_q);
  free(b->qsa_k_sc);
  free(b->qsa_k_sum);
  free(b->qsa_v_q);
  free(b->qsa_v_sc);
  free(b->idx_comp_k);
  free(b);
}

static inline void q4_qsa_pool_insert(q4_qsa_pool_t* pool, q4_qsa_block_t* b) {
  uint32_t bi = q4_qsa_pool_bucket(b->h_lo, b->h_hi, b->block_idx);
  b->next = pool->buckets[bi];
  pool->buckets[bi] = b;
  pool->unique_blocks++;
  pool->total_refs++;
  pool->bytes_resident += b->bytes;
}

static inline void q4_qsa_pool_release(q4_qsa_pool_t* pool, q4_qsa_block_t** blks, int n_blks) {
  if (!pool || !blks || n_blks <= 0) return;
  for (int i = n_blks - 1; i >= 0; --i) {
    q4_qsa_block_t* b = blks[i];
    if (!b) continue;
    if (pool->total_refs > 0) pool->total_refs--;
    if (--b->refcount <= 0) {
      uint32_t bi = q4_qsa_pool_bucket(b->h_lo, b->h_hi, b->block_idx);
      q4_qsa_block_t** pp = &pool->buckets[bi];
      while (*pp) {
        if (*pp == b) { *pp = b->next; break; }
        pp = &(*pp)->next;
      }
      if (pool->unique_blocks > 0) pool->unique_blocks--;
      if (pool->bytes_resident >= b->bytes) pool->bytes_resident -= b->bytes;
      else pool->bytes_resident = 0;
      q4_qsa_block_free_mem(b);
    }
  }
}

static inline void q4_qsa_pool_destroy(q4_qsa_pool_t* pool) {
  if (!pool) return;
  for (uint32_t bi = 0; bi < Q4_PRING_BUCKETS; ++bi) {
    q4_qsa_block_t* p = pool->buckets[bi];
    while (p) {
      q4_qsa_block_t* nx = p->next;
      q4_qsa_block_free_mem(p);
      p = nx;
    }
    pool->buckets[bi] = NULL;
  }
  pool->unique_blocks = 0;
  pool->total_refs = 0;
  pool->bytes_resident = 0;
}
