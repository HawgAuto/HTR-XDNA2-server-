#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <omp.h>

static int pick_burst_kt(int q) {
    const int cands[7] = {8, 6, 5, 4, 3, 2, 1};
    for (int i = 0; i < 7; ++i) {
        if (q % cands[i] == 0) return cands[i];
    }
    return 1;
}

// Pack all_states [nb8, n32, 64] (int32) and all_negs [nb8, n32, 64, 4] (uint8 0/1)
// into unified AIE2P slab [col(8), np(N/512), bg(n_bursts), r(4), bkt(burst_kt), nh(2), kp(4), 192]
void pack_so4_unified_c(
    const int32_t* all_states,
    const uint8_t* all_negs,
    uint8_t* slab_out,
    int N, int K
) {
    int n_passes = N / 512;
    int n32 = N / 32;
    int k_tiles = K / 64;
    int q = k_tiles / 4;
    int burst_kt = pick_burst_kt(q);
    int n_bursts = q / burst_kt;

    size_t s_kp  = 192;
    size_t s_nh  = 4 * s_kp;
    size_t s_bkt = 2 * s_nh;
    size_t s_r   = (size_t)burst_kt * s_bkt;
    size_t s_bg  = 4 * s_r;
    size_t s_np  = (size_t)n_bursts * s_bg;
    size_t s_col = (size_t)n_passes * s_np;

    #pragma omp parallel for collapse(3) schedule(static)
    for (int np_i = 0; np_i < n_passes; ++np_i) {
        for (int bg = 0; bg < n_bursts; ++bg) {
            for (int r = 0; r < 4; ++r) {
                for (int bkt = 0; bkt < burst_kt; ++bkt) {
                    int kt = r * q + bg * burst_kt + bkt;
                    for (int kp = 0; kp < 4; ++kp) {
                        int kb0 = kt * 8 + kp * 2 + 0;
                        int kb1 = kt * 8 + kp * 2 + 1;
                        for (int col = 0; col < 8; ++col) {
                            for (int nh = 0; nh < 2; ++nh) {
                                int n32_idx = np_i * 16 + col * 2 + nh;
                                uint8_t* dst = slab_out
                                    + (size_t)col * s_col
                                    + (size_t)np_i * s_np
                                    + (size_t)bg * s_bg
                                    + (size_t)r * s_r
                                    + (size_t)bkt * s_bkt
                                    + (size_t)nh * s_nh
                                    + (size_t)kp * s_kp;
                                const int32_t* st0 = all_states + ((size_t)kb0 * n32 + n32_idx) * 64;
                                const int32_t* st1 = all_states + ((size_t)kb1 * n32 + n32_idx) * 64;
                                const uint8_t* ng0 = all_negs   + ((size_t)kb0 * n32 + n32_idx) * 256;
                                const uint8_t* ng1 = all_negs   + ((size_t)kb1 * n32 + n32_idx) * 256;
                                for (int i = 0; i < 64; ++i) {
                                    dst[i]      = (uint8_t)(st0[i] & 0xFF);
                                    dst[64 + i] = (uint8_t)(st1[i] & 0xFF);
                                }
                                for (int b = 0; b < 32; ++b) {
                                    uint8_t m0 = 0, m1 = 0;
                                    for (int bit = 0; bit < 8; ++bit) {
                                        m0 |= (uint8_t)((ng0[b * 8 + bit] & 1) << bit);
                                        m1 |= (uint8_t)((ng1[b * 8 + bit] & 1) << bit);
                                    }
                                    dst[128 + b] = m0;
                                    dst[160 + b] = m1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Pack compact 256-row tail: [nb8, n32(=8), 96B (64B states + 32B sgn_bits)]
void pack_so4_tail_c(
    const int32_t* all_states,
    const uint8_t* all_negs,
    uint8_t* tail_out,
    int N, int K
) {
    int nb8 = K / 8;
    int n32 = N / 32;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int kb = 0; kb < nb8; ++kb) {
        for (int ni = 0; ni < n32; ++ni) {
            size_t blk = (size_t)kb * n32 + ni;
            uint8_t* dst = tail_out + blk * 96;
            const int32_t* st = all_states + blk * 64;
            const uint8_t* ng = all_negs   + blk * 256;
            for (int i = 0; i < 64; ++i) dst[i] = (uint8_t)(st[i] & 0xFF);
            for (int b = 0; b < 32; ++b) {
                uint8_t m = 0;
                for (int bit = 0; bit < 8; ++bit) m |= (uint8_t)((ng[b * 8 + bit] & 1) << bit);
                dst[64 + b] = m;
            }
        }
    }
}
