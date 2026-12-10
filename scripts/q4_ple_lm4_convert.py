#!/usr/bin/env python3
"""
q4_ple_lm4_convert.py — 4-bit Empirical Lloyd-Max (LM4) converter for
Qwen4-35B-A3B SSD/UMA PLE tables (38.15 GiB BF16 -> 9.54 GiB LM4, 4.0x smaller!).

- Samples rows uniformly across all BF16 PLE shards and solves exact 1D 16-level
  Lloyd-Max quantization (typically >= 19.9 dB SQNR, cos >= 0.995).
- Rounds converged centroids to exact BF16 (`uint16_t[16]`), builds an exact
  65,536-entry BF16 -> 4-bit LUT, and streams all shards through a fast OpenMP
  C helper in split-32 nibble layout (64 B/row = 1 cacheline, zero-shuffle
  AVX-512BW `vpermw` dequant):
    dst[ 0..31] low nibble -> elem[ 0..31], high nibble -> elem[32..63]
    dst[32..63] low nibble -> elem[64..95], high nibble -> elem[96..127]
- Writes `ple_lm4/ple_lm4_XX.bin` + `ple_lm4/ple_ssd_manifest.json` (never
  overwrites original BF16 or FP8G tables).
"""
import argparse
import ctypes
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32).copy()
    lsb = (u >> 16) & 1
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16)


def fit_lloyd_max_16(samples_f32: np.ndarray, max_iters: int = 80) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit 16-level 1D Lloyd-Max centroids on sampled PLE scalars and round to BF16."""
    x = np.sort(samples_f32.astype(np.float64).ravel())
    n = x.size
    # Initialize centroids at empirical quantiles (midpoints of 16 equal-mass bins)
    q_idx = np.clip(((np.arange(16) + 0.5) / 16.0 * n).astype(np.int64), 0, n - 1)
    c = x[q_idx].copy()

    # Prefix sums for exact O(log N) Lloyd-Max updates on sorted array!
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(x, out=csum[1:])

    for _ in range(max_iters):
        mids = 0.5 * (c[:-1] + c[1:])
        cuts = np.searchsorted(x, mids, side="right")
        starts = np.empty(16, dtype=np.int64)
        ends = np.empty(16, dtype=np.int64)
        starts[0] = 0
        starts[1:] = cuts
        ends[:-1] = cuts
        ends[15] = n
        counts = ends - starts
        c_new = c.copy()
        nz = counts > 0
        c_new[nz] = (csum[ends[nz]] - csum[starts[nz]]) / counts[nz]
        if float(np.max(np.abs(c_new - c))) < 1e-8:
            c = c_new
            break
        c = c_new

    c_bf16 = f32_to_bf16_u16_rne(c.astype(np.float32))
    c_q = bf16_u16_to_f32(c_bf16).astype(np.float64)

    # Evaluate exact SQNR & cosine with BF16 centroids
    mids_q = 0.5 * (c_q[:-1] + c_q[1:])
    idx = np.searchsorted(mids_q, x, side="right")
    rec = c_q[idx]
    sig_pow = float(np.mean(x * x))
    err_pow = float(np.mean((x - rec) ** 2))
    sqnr_db = 10.0 * math.log10(sig_pow / max(err_pow, 1e-30))
    cos = float(np.dot(x, rec) / (np.linalg.norm(x) * np.linalg.norm(rec) + 1e-30))
    return c_bf16, c_q.astype(np.float32), sqnr_db, cos


def build_bf16_to_lm4_lut(centroids_f32: np.ndarray) -> np.ndarray:
    """Exact nearest-centroid uint8[65536] LUT mapping every BF16 bit pattern -> 0..15."""
    c = centroids_f32.astype(np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    all_u16 = np.arange(65536, dtype=np.uint16)
    with np.errstate(invalid="ignore"):
        vals = bf16_u16_to_f32(all_u16).astype(np.float64)
    # Map NaN safely to centroid closest to 0
    zero_idx = int(np.argmin(np.abs(c)))
    is_nan = np.isnan(vals)
    clean = np.where(is_nan, 0.0, vals)
    idx = np.searchsorted(mids, clean, side="right").astype(np.uint8)
    idx = np.where(is_nan, np.uint8(zero_idx), idx).astype(np.uint8)
    return idx


def compile_c_helper() -> ctypes.CDLL | None:
    code = r"""
#include <stdint.h>
#include <stddef.h>
void pack_bf16_to_lm4_split32(const uint16_t* src, uint8_t* dst, size_t n_rows, const uint8_t* lut) {
  #pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n_rows; ++r) {
    const uint16_t* s = src + r * 128;
    uint8_t* d = dst + r * 64;
    for (int j = 0; j < 32; ++j) {
      uint8_t lo0 = lut[s[j]];
      uint8_t hi0 = lut[s[j + 32]];
      d[j] = (uint8_t)(lo0 | (hi0 << 4));
      uint8_t lo1 = lut[s[j + 64]];
      uint8_t hi1 = lut[s[j + 96]];
      d[j + 32] = (uint8_t)(lo1 | (hi1 << 4));
    }
  }
}
"""
    try:
        td = tempfile.mkdtemp(prefix="ple_lm4_")
        c_path = Path(td) / "pack.c"
        so_path = Path(td) / "pack.so"
        c_path.write_text(code)
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.pack_bf16_to_lm4_split32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.pack_bf16_to_lm4_split32.restype = None
        return lib
    except Exception as ex:
        print(f"[warn] C OpenMP helper unavailable ({ex}), using NumPy fallback")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--sample-rows", type=int, default=65536)
    ap.add_argument("--chunk-rows", type=int, default=262144)
    args = ap.parse_args()

    model_dir = args.model_dir.resolve()
    out_dir = (args.out_dir or (model_dir / "ple_lm4")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((model_dir / "ple_ssd_manifest.json").read_text())
    assert man["row_bytes"] == 256, f"Expected BF16 row_bytes=256, got {man['row_bytes']}"
    parts = man["parts"]
    files = sorted({p["path"] for p in parts})

    t0 = time.perf_counter()
    print(f"[lm4] Sampling {args.sample_rows} rows across {len(files)} BF16 shards...")
    per_file = max(1, args.sample_rows // len(files))
    rng = np.random.default_rng(20261210)
    samples = []
    for fname in files:
        fpath = model_dir / fname
        nrows = fpath.stat().st_size // 256
        idxs = rng.integers(0, nrows, size=min(per_file, nrows))
        idxs.sort()
        buf = np.empty((len(idxs), 128), dtype=np.uint16)
        with open(fpath, "rb") as f:
            for k, r in enumerate(idxs):
                f.seek(int(r) * 256)
                buf[k] = np.frombuffer(f.read(256), dtype=np.uint16)
        samples.append(buf)
    samp_u16 = np.concatenate(samples, axis=0)
    samp_f32 = bf16_u16_to_f32(samp_u16)
    c_bf16, c_f32, sqnr_db, cos = fit_lloyd_max_16(samp_f32)
    print(f"[lm4] Fitted 16 centroids in {time.perf_counter()-t0:.2f}s: SQNR={sqnr_db:.2f} dB  cos={cos:.6f}")
    print(f"[lm4] Centroids f32: {[round(float(v), 5) for v in c_f32]}")

    lut = build_bf16_to_lm4_lut(c_f32)
    lib = compile_c_helper()

    t1 = time.perf_counter()
    total_in_bytes = 0
    total_out_bytes = 0
    file_map: dict[str, str] = {}
    for fname in files:
        out_name = fname.replace("ple_bf16", "ple_lm4")
        if out_name == fname:
            out_name = "lm4_" + fname
        file_map[fname] = out_name
        src_path = model_dir / fname
        dst_path = out_dir / out_name
        fsize = src_path.stat().st_size
        assert fsize % 256 == 0
        nrows = fsize // 256
        total_in_bytes += fsize
        total_out_bytes += nrows * 64

        in_buf = np.empty((args.chunk_rows, 128), dtype=np.uint16)
        out_buf = np.empty((args.chunk_rows, 64), dtype=np.uint8)
        with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
            done = 0
            while done < nrows:
                take = min(args.chunk_rows, nrows - done)
                raw = fin.read(take * 256)
                arr = np.frombuffer(raw, dtype=np.uint16).reshape(take, 128)
                if lib is not None:
                    np.copyto(in_buf[:take], arr)
                    lib.pack_bf16_to_lm4_split32(
                        in_buf.ctypes.data, out_buf.ctypes.data, ctypes.c_size_t(take), lut.ctypes.data
                    )
                    fout.write(memoryview(out_buf[:take]))
                else:
                    q = lut[arr]
                    lo0, hi0 = q[:, 0:32], q[:, 32:64]
                    lo1, hi1 = q[:, 64:96], q[:, 96:128]
                    out_buf[:take, 0:32] = lo0 | (hi0 << 4)
                    out_buf[:take, 32:64] = lo1 | (hi1 << 4)
                    fout.write(memoryview(out_buf[:take]))
                done += take
        print(f"  wrote {out_name} ({nrows * 64 / 1024**3:.2f} GiB)")

    new_parts = []
    for p in parts:
        assert p["offset"] % 4 == 0
        new_parts.append({
            "part": p["part"],
            "path": file_map[p["path"]],
            "offset": p["offset"] // 4,
            "rows": p["rows"],
        })

    new_man = {
        "nparts": man["nparts"],
        "shard_stride": man["shard_stride"],
        "row_bytes": 64,
        "total_rows": man["total_rows"],
        "dtype": "LM4",
        "layout": "split32_nibble",
        "centroids_bf16": [int(x) for x in c_bf16],
        "centroids_f32": [float(x) for x in c_f32],
        "sqnr_db": round(sqnr_db, 2),
        "cosine": round(cos, 6),
        "parts": new_parts,
    }
    (out_dir / "ple_ssd_manifest.json").write_text(json.dumps(new_man, indent=2) + "\n")
    dt = time.perf_counter() - t1
    print(
        f"[lm4] DONE in {dt:.2f}s: {total_in_bytes/1024**3:.2f} GiB -> {total_out_bytes/1024**3:.2f} GiB "
        f"({total_in_bytes/1024**3/max(dt,1e-6):.2f} GiB/s in)"
    )


if __name__ == "__main__":
    main()
