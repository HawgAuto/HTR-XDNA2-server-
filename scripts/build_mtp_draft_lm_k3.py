#!/usr/bin/env python3
"""
build_mtp_draft_lm_k3.py — Build the ~49.1 MiB draft-only SO4-K3.0 shortlist LM head
for htr-xdna-server (Qwen4-35B-A3B SO4-K5.0 target + K3.0 MTP draft head!).

Zero-recompute extraction mode (run on the target machine once benchmarks finish):
  Slices rows [0 .. vocab_cap-1] from an existing SO4-3.00 checkpoint's lm_head_0
  and special-token blocks [247936 .. 248191] (b128 = 961, 962) from lm_head_1,
  re-packing into the exact column-major SO4-K3.0 layout expected by
  q4_engine_load_mtp_draft_lm_k3():
    w0_slab : [8 cols][n_passes_0][32 k_tiles][1536 bytes]  (48.00 MiB for V=65536)
    wt_slab : [8 cols][1 pass][32 k_tiles][1536 bytes]      (0.375 MiB for 2x128 tail blocks)

Self-test mode (runs anywhere on CPU with zero model files):
  python3 build_mtp_draft_lm_k3.py --selftest
"""
import argparse
import json
import os
import struct
import tempfile
import numpy as np

MAGIC = b"Q4MK3LM\x00"
VERSION = 1
Q4_H = 2048
Q4_LM_HALF_N = 124928
K_TILES = Q4_H // 64  # 32
COL_PASS_BYTES = K_TILES * 1536  # 49152 bytes per (col, pass)


def pack_k3_subpasses(src_slab: bytes, src_n_passes: int, pass_indices: list[int]) -> bytes:
    """Slice exact (col, pass) tiles from an SO4-K3.0 slab [8][src_n_passes][49152]."""
    out = bytearray(8 * len(pass_indices) * COL_PASS_BYTES)
    dst_n_passes = len(pass_indices)
    for col in range(8):
        for dst_p, src_p in enumerate(pass_indices):
            s0 = (col * src_n_passes + src_p) * COL_PASS_BYTES
            d0 = (col * dst_n_passes + dst_p) * COL_PASS_BYTES
            out[d0 : d0 + COL_PASS_BYTES] = src_slab[s0 : s0 + COL_PASS_BYTES]
    return bytes(out)


def pack_k3_tail_blocks_into_pass0(
    src_slab1: bytes, src_n_passes: int, src_b128_list: list[int]
) -> bytes:
    """
    Place up to 4 arbitrary 128-row blocks (each = 2 consecutive cols of a 512-row pass!)
    from lm_head_1 into pass 0 of a 1-pass (512-row) SO4-K3.0 tail slab:
      dst block j (0..3) occupies cols (2*j, 2*j+1) of pass 0!
    """
    assert 1 <= len(src_b128_list) <= 4
    out = bytearray(8 * COL_PASS_BYTES)
    for dst_b, src_b in enumerate(src_b128_list):
        src_np = src_b >> 2
        src_cpair = src_b & 3
        for dc in range(2):
            src_col = src_cpair * 2 + dc
            dst_col = dst_b * 2 + dc
            s0 = (src_col * src_n_passes + src_np) * COL_PASS_BYTES
            d0 = dst_col * COL_PASS_BYTES
            out[d0 : d0 + COL_PASS_BYTES] = src_slab1[s0 : s0 + COL_PASS_BYTES]
    return bytes(out)


def write_draft_lm_k3(
    out_path: str,
    vocab_cap: int,
    tail_vbase: int,
    tail_nblks: int,
    w0_slab: bytes,
    w0_su: np.ndarray,
    w0_sv: np.ndarray,
    w0_rs: np.ndarray,
    w0_wsum: np.ndarray,
    wt_slab: bytes,
    wt_su: np.ndarray,
    wt_sv: np.ndarray,
    wt_rs: np.ndarray,
    wt_wsum: np.ndarray,
) -> int:
    assert vocab_cap % 512 == 0 and 512 <= vocab_cap <= Q4_LM_HALF_N
    assert 1 <= tail_nblks <= 4
    n_passes_0 = vocab_cap // 512
    assert len(w0_slab) == 8 * n_passes_0 * COL_PASS_BYTES
    assert len(wt_slab) == 8 * COL_PASS_BYTES
    hdr = struct.pack(
        "<8sIIIII9I",
        MAGIC,
        VERSION,
        vocab_cap,
        Q4_H,
        tail_vbase,
        tail_nblks,
        *([0] * 9),
    )
    assert len(hdr) == 64
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(w0_slab)
        f.write(np.ascontiguousarray(w0_su, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(w0_sv, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(w0_rs, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(w0_wsum, dtype="<i4").tobytes())
        f.write(wt_slab)
        f.write(np.ascontiguousarray(wt_su, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wt_sv, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wt_rs, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wt_wsum, dtype="<i4").tobytes())
    return os.path.getsize(out_path)


def extract_from_so4_k3_dir(k3_dir: str, out_path: str, vocab_cap: int = 65536) -> None:
    """Extract from an existing Qwen4-35B-A3B SO4-3.00 checkpoint directory."""
    meta_path = os.path.join(k3_dir, "manifest_qwen4.json")
    if not os.path.exists(meta_path):
        meta_path = os.path.join(k3_dir, "manifest.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        mf = json.load(f)

    dm = mf.get("dense_matrices", mf)
    k0 = "lm_head_h0" if "lm_head_h0" in dm else "lm_head_0"
    k1 = "lm_head_h1" if "lm_head_h1" in dm else "lm_head_1"
    m0 = dm[k0]
    m1 = dm[k1]

    dense_file = mf.get("dense_weights_file", mf.get("dense_file", "weights_dense_so4.bin"))
    dense_path = os.path.join(k3_dir, dense_file)
    wsum_path = os.path.join(k3_dir, mf.get("wsum_dense_file", "wsum_dense.bin"))
    scales_path = os.path.join(k3_dir, mf.get("params_file", mf.get("scales_file", "params_qwen4.npz")))

    w0_off = m0.get("offset", m0.get("w_off"))
    w0_len = m0.get("nbytes", m0.get("w_len"))
    ws0_off = m0.get("wsum_offset", m0.get("ws_off"))
    w1_off = m1.get("offset", m1.get("w_off"))
    w1_len = m1.get("nbytes", m1.get("w_len"))
    ws1_off = m1.get("wsum_offset", m1.get("ws_off"))

    src_n_passes = Q4_LM_HALF_N // 512  # 244
    n_passes_0 = vocab_cap // 512
    expected_k3_bytes = 8 * src_n_passes * COL_PASS_BYTES
    assert w0_len == expected_k3_bytes, f"Expected SO4-K3.0 lm_head ({expected_k3_bytes} B), got {w0_len} B"

    with open(dense_path, "rb") as fd:
        fd.seek(w0_off)
        raw_lm0 = fd.read(w0_len)
        fd.seek(w1_off)
        raw_lm1 = fd.read(w1_len)

    wsum_all = np.fromfile(wsum_path, dtype="<i4")
    ws0 = wsum_all[ws0_off // 4 : ws0_off // 4 + Q4_LM_HALF_N]
    ws1 = wsum_all[ws1_off // 4 : ws1_off // 4 + Q4_LM_HALF_N]

    sc = np.load(scales_path)
    w0_slab = pack_k3_subpasses(raw_lm0, src_n_passes, list(range(n_passes_0)))
    # Special-token blocks b128 = 961, 962 in lm_head_1 -> [247936 .. 248191]
    tail_b128 = [961, 962]
    tail_vbase = Q4_LM_HALF_N + 961 * 128  # 247936
    wt_slab = pack_k3_tail_blocks_into_pass0(raw_lm1, src_n_passes, tail_b128)

    wt_sv = np.zeros(512, dtype="<f4")
    wt_rs = np.zeros(512, dtype="<f4")
    wt_wsum = np.zeros(512, dtype="<i4")
    for dst_b, src_b in enumerate(tail_b128):
        wt_sv[dst_b * 128 : (dst_b + 1) * 128] = sc[f"{k1}.sv"][src_b * 128 : (src_b + 1) * 128]
        wt_rs[dst_b * 128 : (dst_b + 1) * 128] = sc[f"{k1}.rs"][src_b * 128 : (src_b + 1) * 128]
        wt_wsum[dst_b * 128 : (dst_b + 1) * 128] = ws1[src_b * 128 : (src_b + 1) * 128]

    nbytes = write_draft_lm_k3(
        out_path=out_path,
        vocab_cap=vocab_cap,
        tail_vbase=tail_vbase,
        tail_nblks=len(tail_b128),
        w0_slab=w0_slab,
        w0_su=sc[f"{k0}.su"],
        w0_sv=sc[f"{k0}.sv"][:vocab_cap],
        w0_rs=sc[f"{k0}.rs"][:vocab_cap],
        w0_wsum=ws0[:vocab_cap],
        wt_slab=wt_slab,
        wt_su=sc[f"{k1}.su"],
        wt_sv=wt_sv,
        wt_rs=wt_rs,
        wt_wsum=wt_wsum,
    )
    print(f"Wrote {out_path}: {nbytes / (1024*1024):.2f} MiB (V={vocab_cap} + {len(tail_b128)*128} tail @ {tail_vbase})")


def run_selftest() -> None:
    # Verify exact block slicing & tail packing geometry on synthetic data
    src_n_passes = 4  # 2048 rows
    vocab_cap = 1024  # 2 passes
    rng = np.random.default_rng(42)
    src0 = rng.integers(0, 256, size=8 * src_n_passes * COL_PASS_BYTES, dtype=np.uint8).tobytes()
    src1 = rng.integers(0, 256, size=8 * src_n_passes * COL_PASS_BYTES, dtype=np.uint8).tobytes()

    w0_slab = pack_k3_subpasses(src0, src_n_passes, [0, 1])
    for col in range(8):
        for p in range(2):
            got = w0_slab[(col * 2 + p) * COL_PASS_BYTES : (col * 2 + p + 1) * COL_PASS_BYTES]
            exp = src0[(col * src_n_passes + p) * COL_PASS_BYTES : (col * src_n_passes + p + 1) * COL_PASS_BYTES]
            assert got == exp

    # Pick blocks b128=5 (pass=1, cpair=1 -> cols 2,3) and b128=10 (pass=2, cpair=2 -> cols 4,5)
    wt_slab = pack_k3_tail_blocks_into_pass0(src1, src_n_passes, [5, 10])
    assert wt_slab[0 * COL_PASS_BYTES : 1 * COL_PASS_BYTES] == src1[(2 * src_n_passes + 1) * COL_PASS_BYTES : (2 * src_n_passes + 1 + 1) * COL_PASS_BYTES]
    assert wt_slab[1 * COL_PASS_BYTES : 2 * COL_PASS_BYTES] == src1[(3 * src_n_passes + 1) * COL_PASS_BYTES : (3 * src_n_passes + 1 + 1) * COL_PASS_BYTES]
    assert wt_slab[2 * COL_PASS_BYTES : 3 * COL_PASS_BYTES] == src1[(4 * src_n_passes + 2) * COL_PASS_BYTES : (4 * src_n_passes + 2 + 1) * COL_PASS_BYTES]
    assert wt_slab[3 * COL_PASS_BYTES : 4 * COL_PASS_BYTES] == src1[(5 * src_n_passes + 2) * COL_PASS_BYTES : (5 * src_n_passes + 2 + 1) * COL_PASS_BYTES]

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp = tf.name
    try:
        nbytes = write_draft_lm_k3(
            tmp,
            vocab_cap=vocab_cap,
            tail_vbase=247936,
            tail_nblks=2,
            w0_slab=w0_slab,
            w0_su=np.ones(Q4_H, dtype="<f4"),
            w0_sv=np.ones(vocab_cap, dtype="<f4"),
            w0_rs=np.ones(vocab_cap, dtype="<f4"),
            w0_wsum=np.zeros(vocab_cap, dtype="<i4"),
            wt_slab=wt_slab,
            wt_su=np.ones(Q4_H, dtype="<f4"),
            wt_sv=np.ones(512, dtype="<f4"),
            wt_rs=np.ones(512, dtype="<f4"),
            wt_wsum=np.zeros(512, dtype="<i4"),
        )
        expected = (
            64
            + len(w0_slab)
            + (Q4_H + 3 * vocab_cap) * 4
            + len(wt_slab)
            + (Q4_H + 3 * 512) * 4
        )
        assert nbytes == expected, f"size mismatch: {nbytes} != {expected}"
        # Report exact production size for V=65536
        prod_bytes = (
            64
            + 8 * (65536 // 512) * COL_PASS_BYTES
            + (Q4_H + 3 * 65536) * 4
            + 8 * COL_PASS_BYTES
            + (Q4_H + 3 * 512) * 4
        )
        print(f"SELFTEST_OK (V=65536+256 production binary = {prod_bytes / (1024*1024):.2f} MiB)")
    finally:
        os.remove(tmp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k3-dir", type=str, help="Existing SO4-3.00 Qwen4 checkpoint dir")
    ap.add_argument("--out", type=str, help="Output .bin path")
    ap.add_argument("--vocab-cap", type=int, default=65536)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        if not args.k3_dir or not args.out:
            ap.error("Provide --k3-dir and --out (or --selftest)")
        extract_from_so4_k3_dir(args.k3_dir, args.out, args.vocab_cap)
