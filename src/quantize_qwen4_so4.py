#!/usr/bin/env python3
"""
Streaming, resumable HTR-XDNA SO4-3.00 quantizer for Qwen/Qwen4-35B-A3B.
Uses HawgAuto/HTR-HaloTrellis-Quant-Suite (htr.xdna_so4 C Viterbi + RHT-128)
and libinkling2_pack.so / libinkling2_wsum.so for unified AIE2P XDNA2 SO4-3.00 slabs.

- 100% aligned shapes (ZERO tail slabs needed!):
    GDN qkvz: (12288, 2048), out_proj: (2048, 4096)
    QSA qkv:  ( 9216, 2048), o_proj:   (2048, 4096)
    PLE key:  ( 8192, 2048), value:    (2048, 2048)
    MoE/Sh:   w13 (1024, 2048), w2 (2048, 512)
    lm_head:  2 x (124928, 2048) covering 248,320 vocab rows
- PLE 40.96 GB n-gram table stays on SSD via ple_ssd_manifest.json (direct shard offsets, zero copy!).
- Supports --wait-for-shards to overlap quantization with an ongoing HuggingFace download.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "12")

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.environ.get("HTR_QUANT_SUITE_DIR", "."))
from htr.xdna_so4 import (
    S_CB,
    blk_had_cols,
    blk_had_rows,
    build_vldb4x32_lut,
    run_so4_viterbi,
)

PACK_LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libinkling2_pack.so"))
PACK_LIB.pack_so4_unified_c.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
]

WSUM_LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libinkling2_wsum.so"))
WSUM_LIB.wsum_unified_c.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
]


def encode_so4_unified(
    W: np.ndarray,
    cb_f: np.ndarray,
    cb_u32: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Encode [N, K] float32 weight into unified AIE2P SO4-3.00 slab + precomputed wsum."""
    N, K = W.shape
    assert N % 512 == 0 and K % 256 == 0, f"Unaligned SO4 shape {(N, K)}"

    rng = np.random.default_rng(seed)
    su = rng.choice([-1.0, 1.0], size=K).astype(np.float32)
    sv = rng.choice([-1.0, 1.0], size=N).astype(np.float32)

    Wt = blk_had_rows(blk_had_cols(W * sv[:, None] * su[None, :]))
    rs = np.sqrt(np.mean(Wt * Wt, axis=1) + 1e-12).astype(np.float32)

    nb8 = K // 8
    n32 = N // 32
    W_blk = Wt.reshape(n32, 4, 8, nb8, 8).transpose(3, 0, 1, 4, 2)  # [nb8, n32, 4, 8, 8]
    rs_blk = rs.reshape(1, n32, 4, 1, 8)
    x_norm = np.ascontiguousarray((W_blk / rs_blk).reshape(nb8 * n32, 64, 4), dtype=np.float32)

    w_curv = np.broadcast_to(rs_blk * rs_blk, W_blk.shape).reshape(nb8 * n32, 64, 4)
    w_curv = np.ascontiguousarray(w_curv / np.mean(w_curv, axis=(1, 2), keepdims=True), dtype=np.float32)
    rec, states, negs = run_so4_viterbi(x_norm, w_curv, cb_f, seam_qtip=1, use_c=True)
    rec_wt = rec.reshape(nb8, n32, 4, 8, 8) * rs_blk
    diff = rec_wt - W_blk
    rel_err = float(np.sqrt(np.sum(diff * diff) / (np.sum(W_blk * W_blk) + 1e-12)))

    all_states = np.ascontiguousarray(states.reshape(nb8, n32, 64), dtype=np.int32)
    all_negs = np.ascontiguousarray(negs.reshape(nb8, n32, 64, 4), dtype=np.uint8)
    slab = np.empty((N * K * 3) // 8, dtype=np.uint8)
    PACK_LIB.pack_so4_unified_c(
        all_states.ctypes.data, all_negs.ctypes.data, slab.ctypes.data, N, K
    )

    wsum = np.empty(N, dtype=np.int32)
    WSUM_LIB.wsum_unified_c(slab.ctypes.data, cb_u32.ctypes.data, wsum.ctypes.data, N, K)
    return slab, su, sv, rs, wsum, rel_err


class ShardedLoader:
    """Lazy safetensors shard reader with bounded open handles."""
    def __init__(self, src_dir: Path, weight_map: dict[str, str]):
        self.src_dir = src_dir
        self.wm = weight_map

    def shards_for(self, keys: list[str]) -> set[str]:
        return {self.wm[k] for k in keys}

    def all_present(self, shards: set[str]) -> bool:
        return all((self.src_dir / s).is_file() for s in shards)

    def load_tensor(self, key: str) -> torch.Tensor:
        shard = self.wm[key]
        with safe_open(str(self.src_dir / shard), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def load_many(self, keys: list[str]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = {}
        for k in keys:
            by_shard.setdefault(self.wm[k], []).append(k)
        out: dict[str, torch.Tensor] = {}
        for shard, ks in by_shard.items():
            with safe_open(str(self.src_dir / shard), framework="pt", device="cpu") as f:
                for k in ks:
                    out[k] = f.get_tensor(k)
        return out


def build_ple_ssd_manifest(src_dir: Path, weight_map: dict[str, str], out_path: Path) -> None:
    """Inspect safetensors headers for the 128 PLE shards and write exact byte offsets."""
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    nparts = 128
    header_cache: dict[str, tuple[int, dict]] = {}
    parts = []
    total_rows = 0
    shard_stride = None
    row_bytes = None

    for s in range(nparts):
        tname = f"{prefix}{s}.weight"
        shard_file = weight_map[tname]
        abs_path = str((src_dir / shard_file).resolve())
        if shard_file not in header_cache:
            with open(abs_path, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hlen).decode("utf-8"))
                header_cache[shard_file] = (8 + hlen, hdr)
        data_start, hdr = header_cache[shard_file]
        meta = hdr[tname]
        assert meta["dtype"] == "BF16", f"Unexpected PLE dtype {meta['dtype']}"
        rows, dim = meta["shape"]
        if shard_stride is None:
            shard_stride = int(rows)
            row_bytes = int(dim) * 2
        off0, off1 = meta["data_offsets"]
        assert off1 - off0 == rows * row_bytes
        parts.append({
            "part": s,
            "path": abs_path,
            "offset": int(data_start + off0),
            "rows": int(rows),
        })
        total_rows += int(rows)

    manifest = {
        "nparts": nparts,
        "shard_stride": int(shard_stride),
        "row_bytes": int(row_bytes),
        "total_rows": int(total_rows),
        "dtype": "BF16",
        "parts": parts,
    }
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, out_path)
    print(
        f"[PLE-SSD] Wrote {out_path.name}: {nparts} shards, {total_rows:,} rows x {row_bytes}B "
        f"= {total_rows * row_bytes / (1024**3):.2f} GiB (zero-copy direct NVMe backing!)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Qwen4-35B-A3B"))
    ap.add_argument("--index", default="model.safetensors.index.json")
    ap.add_argument("--out", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Qwen4-35B-A3B-HTR-SO4"))
    ap.add_argument("--codebook", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "so4_L11_cb.npy"))
    ap.add_argument("--wait-for-shards", action="store_true")
    args = ap.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_file = src_dir / "model.safetensors.index.json"
    if not idx_file.exists():
        idx_file = Path(args.index)
    weight_map: dict[str, str] = json.loads(idx_file.read_text())["weight_map"]
    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg["text_config"]

    n_layers = int(tc["num_hidden_layers"])   # 40
    n_experts = int(tc["num_experts"])        # 256
    H = int(tc["hidden_size"])                # 2048
    I_moe = int(tc["moe_intermediate_size"])  # 512
    V = int(tc["vocab_size"])                 # 248320
    layer_types: list[str] = tc["layer_types"]

    # Codebook & AIE2P vldb.4x32 LUT
    cb_i8 = np.load(args.codebook)
    cb_f = cb_i8.astype(np.float32) / S_CB
    cb_u32 = np.ascontiguousarray(cb_i8, dtype=np.int8).view(np.uint32).reshape(2048)
    lut = build_vldb4x32_lut(cb_i8)
    np.save(out_dir / "codebook_i8.npy", cb_i8)
    lut.tofile(out_dir / "lut_vldb4x32.bin")

    loader = ShardedLoader(src_dir, weight_map)
    t_global = time.perf_counter()

    w13_b = (2 * I_moe * H * 3) // 8          # 1024*2048*3/8 = 786,432
    w2_b = (H * I_moe * 3) // 8               # 2048*512*3/8  = 393,216
    moe_stride_b = w13_b + w2_b               # 1,179,648
    sc_floats = H + 2 * I_moe * 2 + I_moe + H * 2  # 8,704
    wsum_ints = 2 * I_moe + H                 # 3,072

    # -------------------------------------------------------------------------
    # Phase 1: Quantize MoE experts per layer as soon as their shards land!
    # -------------------------------------------------------------------------
    pending_moe = []
    for l in range(n_layers):
        wf = out_dir / f"weights_moe_L{l:02d}.bin"
        sf = out_dir / f"scales_moe_L{l:02d}.bin"
        wsf = out_dir / f"wsum_moe_L{l:02d}.bin"
        if (
            wf.exists() and sf.exists() and wsf.exists()
            and wf.stat().st_size == n_experts * moe_stride_b
            and sf.stat().st_size == n_experts * sc_floats * 4
            and wsf.stat().st_size == n_experts * wsum_ints * 4
        ):
            print(f"[MOE L{l:02d}] Already complete, skipping.", flush=True)
        else:
            pending_moe.append(l)

    done_count = n_layers - len(pending_moe)
    while pending_moe:
        progressed = False
        for l in list(pending_moe):
            k13 = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
            k2 = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            shards = loader.shards_for([k13, k2])
            if not loader.all_present(shards):
                continue

            progressed = True
            tl0 = time.perf_counter()
            tens = loader.load_many([k13, k2])
            w13_all = tens[k13].float().numpy()  # [256, 1024, 2048]
            w2_all = tens[k2].float().numpy()    # [256, 2048, 512]
            del tens

            w_buf = np.empty(n_experts * moe_stride_b, dtype=np.uint8)
            sc_arr = np.empty((n_experts, sc_floats), dtype=np.float32)
            ws_arr = np.empty((n_experts, wsum_ints), dtype=np.int32)
            err13_sum = 0.0
            err2_sum = 0.0

            for e in range(n_experts):
                s13, su13, sv13, rs13, ws13, e13 = encode_so4_unified(
                    w13_all[e], cb_f, cb_u32, seed=100000 + l * 1000 + e * 2
                )
                s2, su2, sv2, rs2, ws2, e2 = encode_so4_unified(
                    w2_all[e], cb_f, cb_u32, seed=100000 + l * 1000 + e * 2 + 1
                )
                err13_sum += e13
                err2_sum += e2

                off = e * moe_stride_b
                w_buf[off : off + w13_b] = s13
                w_buf[off + w13_b : off + moe_stride_b] = s2

                pos = 0
                sc_arr[e, pos : pos + H] = su13; pos += H
                sc_arr[e, pos : pos + 2 * I_moe] = sv13; pos += 2 * I_moe
                sc_arr[e, pos : pos + 2 * I_moe] = rs13; pos += 2 * I_moe
                sc_arr[e, pos : pos + I_moe] = su2; pos += I_moe
                sc_arr[e, pos : pos + H] = sv2; pos += H
                sc_arr[e, pos : pos + H] = rs2; pos += H

                ws_arr[e, : 2 * I_moe] = ws13
                ws_arr[e, 2 * I_moe :] = ws2

            wf = out_dir / f"weights_moe_L{l:02d}.bin"
            sf = out_dir / f"scales_moe_L{l:02d}.bin"
            wsf = out_dir / f"wsum_moe_L{l:02d}.bin"
            w_buf.tofile(wf.with_suffix(".tmp")); os.replace(wf.with_suffix(".tmp"), wf)
            sc_arr.tofile(sf.with_suffix(".tmp")); os.replace(sf.with_suffix(".tmp"), sf)
            ws_arr.tofile(wsf.with_suffix(".tmp")); os.replace(wsf.with_suffix(".tmp"), wsf)
            del w13_all, w2_all, w_buf, sc_arr, ws_arr

            pending_moe.remove(l)
            done_count += 1
            dt = time.perf_counter() - tl0
            print(
                f"[MOE L{l:02d}/39] ({done_count:2d}/40) 256 experts in {dt:.1f}s | "
                f"mean rel_err: w13={err13_sum/n_experts:.4f}, w2={err2_sum/n_experts:.4f} | "
                f"elapsed={(time.perf_counter()-t_global)/60:.1f}m",
                flush=True,
            )

        if pending_moe and not progressed:
            if not args.wait_for_shards:
                raise RuntimeError(f"Missing safetensors shards for MoE layers {pending_moe}")
            present_n = len([x for x in os.listdir(src_dir) if x.endswith(".safetensors")])
            print(f"[WAIT] Waiting for shards ({present_n}/33 downloaded, {len(pending_moe)} MoE layers left)...", flush=True)
            time.sleep(15)

    # -------------------------------------------------------------------------
    # Phase 2: Wait for all remaining shards (embed, dense, lm_head, PLE shards)
    # -------------------------------------------------------------------------
    all_shards = set(weight_map.values())
    while not loader.all_present(all_shards):
        if not args.wait_for_shards:
            missing = sorted(s for s in all_shards if not (src_dir / s).is_file())
            raise RuntimeError(f"Missing shards: {missing[:5]} ({len(missing)} total)")
        present_n = sum(1 for s in all_shards if (src_dir / s).is_file())
        print(f"[WAIT] Waiting for full model download ({present_n}/{len(all_shards)} shards)...", flush=True)
        time.sleep(15)

    # Copy tokenizer & config files
    for fn in [
        "config.json", "generation_config.json", "tokenizer_config.json",
        "tiktoken.model", "encoding_qwen4.py", "tokenization_qwen4.py",
        "README-tokenizer.md",
    ]:
        if (src_dir / fn).is_file():
            shutil.copy2(src_dir / fn, out_dir / fn)
    tc_dir = src_dir / "tokenizer-compat"
    if tc_dir.is_dir():
        dst_tc = out_dir / "tokenizer-compat"
        dst_tc.mkdir(exist_ok=True)
        for p in tc_dir.iterdir():
            if p.is_file():
                shutil.copy2(p, dst_tc / p.name)
                # Also mirror tokenizer.json & chat_template.jinja to root for convenience
                if p.name in ("tokenizer.json", "chat_template.jinja"):
                    shutil.copy2(p, out_dir / p.name)

    # 1. PLE SSD manifest (zero-copy direct NVMe offsets into the 128 PLE shards)
    ple_manifest_path = out_dir / "ple_ssd_manifest.json"
    if not ple_manifest_path.exists():
        build_ple_ssd_manifest(src_dir, weight_map, ple_manifest_path)

    # 2. Export embed_tokens.bf16.bin
    emb_path = out_dir / "embed_tokens.bf16.bin"
    if not emb_path.exists():
        emb = loader.load_tensor("model.language_model.embed_tokens.weight").contiguous()
        emb.view(torch.uint16).numpy().tofile(emb_path.with_suffix(".tmp"))
        os.replace(emb_path.with_suffix(".tmp"), emb_path)
        print(f"[EMBED] Exported {tuple(emb.shape)} BF16 -> {emb_path.stat().st_size/1e6:.1f} MB", flush=True)
        del emb

    # 3. Export dense SO4 projections + lm_head + weights_bf16_aux.bin + params_qwen4.npz
    dense_bin = out_dir / "weights_dense_so4.bin"
    wsum_dense_bin = out_dir / "wsum_dense.bin"
    aux_bf16_bin = out_dir / "weights_bf16_aux.bin"
    params_npz = out_dir / "params_qwen4.npz"
    manifest_path = out_dir / "manifest_qwen4.json"

    if not (dense_bin.exists() and params_npz.exists() and manifest_path.exists() and aux_bf16_bin.exists()):
        print("[DENSE] Encoding 40 layers of GDN/QSA/SharedExpert/PLE dense projections + lm_head...", flush=True)
        params: dict[str, np.ndarray] = {}
        dense_manifest: dict[str, dict] = {}
        aux_manifest: dict[str, dict] = {}
        dense_chunks: list[np.ndarray] = []
        wsum_chunks: list[np.ndarray] = []
        aux_chunks: list[np.ndarray] = []
        d_off = 0
        ws_off = 0
        a_off = 0

        def add_dense(name: str, W_np: np.ndarray, seed: int) -> float:
            nonlocal d_off, ws_off
            slab, su, sv, rs, wsum, err = encode_so4_unified(W_np, cb_f, cb_u32, seed=seed)
            pad = (4096 - (len(slab) % 4096)) % 4096
            dense_manifest[name] = {
                "shape": [int(W_np.shape[0]), int(W_np.shape[1])],
                "offset": int(d_off),
                "nbytes": int(len(slab)),
                "wsum_offset": int(ws_off),
                "rel_err": round(err, 6),
            }
            dense_chunks.append(slab)
            if pad:
                dense_chunks.append(np.zeros(pad, dtype=np.uint8))
            d_off += len(slab) + pad

            wsum_chunks.append(wsum)
            ws_off += len(wsum) * 4

            params[f"{name}.su"] = su
            params[f"{name}.sv"] = sv
            params[f"{name}.rs"] = rs
            return err

        def add_aux_bf16(name: str, T_bf16: torch.Tensor) -> None:
            nonlocal a_off
            arr = T_bf16.contiguous().view(torch.uint16).numpy()
            nbytes = int(arr.nbytes)
            pad = (64 - (nbytes % 64)) % 64
            aux_manifest[name] = {
                "shape": list(T_bf16.shape),
                "offset": int(a_off),
                "nbytes": nbytes,
            }
            aux_chunks.append(arr.view(np.uint8).reshape(-1))
            if pad:
                aux_chunks.append(np.zeros(pad, dtype=np.uint8))
            a_off += nbytes + pad

        # Final hyper_connection_mixer
        fp = "model.language_model.hyper_connection_mixer"
        params["final_hc.norm"] = loader.load_tensor(f"{fp}.hc_norm.weight").float().numpy()
        add_aux_bf16("final_hc.down", loader.load_tensor(f"{fp}.input_mix_weight_down.weight"))
        add_aux_bf16("final_hc.up", loader.load_tensor(f"{fp}.input_mix_weight_up.weight"))

        for l in range(n_layers):
            tl0 = time.perf_counter()
            lp = f"model.language_model.layers.{l}"
            ltype = layer_types[l]

            # Hyper-connections (attn + mlp)
            for role in ("attn", "mlp"):
                hp = f"{lp}.{role}_hyper_connection"
                params[f"L{l}.{role}_hc.norm"] = loader.load_tensor(f"{hp}.hc_norm.weight").float().numpy()
                params[f"L{l}.{role}_hc.inject"] = loader.load_tensor(f"{hp}.block_inject_weight.weight").float().numpy()
                add_aux_bf16(f"L{l}.{role}_hc.down", loader.load_tensor(f"{hp}.input_mix_weight_down.weight"))
                add_aux_bf16(f"L{l}.{role}_hc.up", loader.load_tensor(f"{hp}.input_mix_weight_up.weight"))

            # Layer 1 PLE parameters + key/value SO4 projections
            if l == 1:
                pp = f"{lp}.ple"
                params["ple.conv1d"] = loader.load_tensor(f"{pp}.conv1d.weight").float().squeeze(1).numpy()
                params["ple.norm_key"] = loader.load_tensor(f"{pp}.norm_key.weight").float().numpy()
                params["ple.norm_query"] = loader.load_tensor(f"{pp}.norm_query.weight").float().numpy()
                params["ple.norm_conv"] = loader.load_tensor(f"{pp}.norm_conv.weight").float().numpy()
                params["ple.layer_multipliers"] = loader.load_tensor(f"{pp}.ple_embedding.layer_multipliers").numpy().astype(np.int64)
                params["ple.ngram_heads_offsets"] = loader.load_tensor(f"{pp}.ple_embedding.ngram_heads_offsets").numpy().astype(np.int64)
                params["ple.ngram_heads_vocab_sizes"] = loader.load_tensor(f"{pp}.ple_embedding.ngram_heads_vocab_sizes").numpy().astype(np.int64)
                ek = add_dense("ple.key_proj", loader.load_tensor(f"{pp}.key_proj.weight").float().numpy(), seed=9001)
                ev = add_dense("ple.value_proj", loader.load_tensor(f"{pp}.value_proj.weight").float().numpy(), seed=9002)
                print(f"[PLE] Encoded key_proj (err={ek:.4f}) & value_proj (err={ev:.4f})", flush=True)

            # Attention / Linear Attention
            if ltype == "linear_attention":
                gp = f"{lp}.linear_attn"
                params[f"L{l}.gdn.A_log"] = loader.load_tensor(f"{gp}.A_log").float().numpy()
                params[f"L{l}.gdn.dt_bias"] = loader.load_tensor(f"{gp}.dt_bias").float().numpy()
                params[f"L{l}.gdn.conv1d"] = loader.load_tensor(f"{gp}.conv1d.weight").float().squeeze(1).numpy()
                params[f"L{l}.gdn.in_a"] = loader.load_tensor(f"{gp}.in_proj_a.weight").float().numpy()
                params[f"L{l}.gdn.in_b"] = loader.load_tensor(f"{gp}.in_proj_b.weight").float().numpy()
                params[f"L{l}.gdn.norm"] = loader.load_tensor(f"{gp}.norm.weight").float().numpy()

                qkv_w = loader.load_tensor(f"{gp}.in_proj_qkv.weight").float()
                z_w = loader.load_tensor(f"{gp}.in_proj_z.weight").float()
                qkvz = torch.cat([qkv_w, z_w], dim=0).numpy()  # [12288, 2048]
                del qkv_w, z_w
                e_qkvz = add_dense(f"L{l}.qkvz", qkvz, seed=1000 + l * 10 + 1)
                del qkvz
                o_w = loader.load_tensor(f"{gp}.out_proj.weight").float().numpy()  # [2048, 4096]
                e_o = add_dense(f"L{l}.out_proj", o_w, seed=1000 + l * 10 + 2)
                del o_w
            else:
                ap = f"{lp}.self_attn"
                params[f"L{l}.qsa.q_norm"] = loader.load_tensor(f"{ap}.q_norm.weight").float().numpy()
                params[f"L{l}.qsa.k_norm"] = loader.load_tensor(f"{ap}.k_norm.weight").float().numpy()
                params[f"L{l}.qsa.idx_q_norm"] = loader.load_tensor(f"{ap}.indexer.q_layernorm.weight").float().numpy()
                params[f"L{l}.qsa.idx_k_norm"] = loader.load_tensor(f"{ap}.indexer.k_layernorm.weight").float().numpy()
                add_aux_bf16(f"L{l}.qsa.idx_qk_proj", loader.load_tensor(f"{ap}.indexer.index_qk_proj.weight"))

                qw = loader.load_tensor(f"{ap}.q_proj.weight").float()
                kw = loader.load_tensor(f"{ap}.k_proj.weight").float()
                vw = loader.load_tensor(f"{ap}.v_proj.weight").float()
                qkv = torch.cat([qw, kw, vw], dim=0).numpy()  # [9216, 2048]
                del qw, kw, vw
                e_qkvz = add_dense(f"L{l}.qkv", qkv, seed=1000 + l * 10 + 1)
                del qkv
                ow = loader.load_tensor(f"{ap}.o_proj.weight").float().numpy()  # [2048, 4096]
                e_o = add_dense(f"L{l}.o_proj", ow, seed=1000 + l * 10 + 2)
                del ow

            # MoE router + shared expert
            mp = f"{lp}.mlp"
            params[f"L{l}.router_w"] = loader.load_tensor(f"{mp}.gate.weight").float().numpy()
            params[f"L{l}.sh_gate_w"] = loader.load_tensor(f"{mp}.shared_expert_gate.weight").float().reshape(-1).numpy()
            sg = loader.load_tensor(f"{mp}.shared_expert.gate_proj.weight").float()
            su_ = loader.load_tensor(f"{mp}.shared_expert.up_proj.weight").float()
            sh13 = torch.cat([sg, su_], dim=0).numpy()  # [1024, 2048]
            del sg, su_
            e_sh13 = add_dense(f"L{l}.sh_w13", sh13, seed=1000 + l * 10 + 3)
            del sh13
            sh2 = loader.load_tensor(f"{mp}.shared_expert.down_proj.weight").float().numpy()  # [2048, 512]
            e_sh2 = add_dense(f"L{l}.sh_w2", sh2, seed=1000 + l * 10 + 4)
            del sh2

            print(
                f"[DENSE L{l:02d}/39 {ltype[:3]}] {time.perf_counter()-tl0:.1f}s | "
                f"err: in={e_qkvz:.4f} out={e_o:.4f} sh13={e_sh13:.4f} sh2={e_sh2:.4f}",
                flush=True,
            )

        # LM Head: [248320, 2048] -> pad to 2 * 124928 = 249856
        lm_half = 124928
        lm_w = loader.load_tensor("lm_head.weight").float().numpy()
        lm_pad = np.zeros((2 * lm_half, H), dtype=np.float32)
        lm_pad[:V] = lm_w
        del lm_w
        e_lm0 = add_dense("lm_head_h0", lm_pad[:lm_half], seed=99001)
        e_lm1 = add_dense("lm_head_h1", lm_pad[lm_half:], seed=99002)
        del lm_pad
        print(f"[LM_HEAD] 2 x ({lm_half}, {H}) err=({e_lm0:.4f}, {e_lm1:.4f})", flush=True)

        # Write atomic outputs
        with open(dense_bin.with_suffix(".tmp"), "wb") as fh:
            for ch in dense_chunks:
                fh.write(ch.tobytes())
        os.replace(dense_bin.with_suffix(".tmp"), dense_bin)

        with open(wsum_dense_bin.with_suffix(".tmp"), "wb") as fh:
            for ch in wsum_chunks:
                fh.write(ch.tobytes())
        os.replace(wsum_dense_bin.with_suffix(".tmp"), wsum_dense_bin)

        with open(aux_bf16_bin.with_suffix(".tmp"), "wb") as fh:
            for ch in aux_chunks:
                fh.write(ch.tobytes())
        os.replace(aux_bf16_bin.with_suffix(".tmp"), aux_bf16_bin)

        tmp_npz = out_dir / "params_qwen4_tmp.npz"
        np.savez(str(tmp_npz), **params)
        os.replace(tmp_npz, params_npz)

        manifest = {
            "model_type": "qwen4_moe",
            "format": "HTR-XDNA-SO4-3.00",
            "n_layers": n_layers,
            "layer_types": layer_types,
            "hidden_size": H,
            "hc_count": int(tc["hc_count"]),
            "hc_lowrank": int(tc["hc_lowrank"]),
            "num_experts": n_experts,
            "num_experts_per_tok": int(tc["num_experts_per_tok"]),
            "moe_intermediate_size": I_moe,
            "shared_expert_intermediate_size": int(tc["shared_expert_intermediate_size"]),
            "vocab_size": V,
            "lm_head_half_n": lm_half,
            "ple_layer_idx": 1,
            "dense_matrices": dense_manifest,
            "aux_bf16": aux_manifest,
            "moe_w13_bytes": w13_b,
            "moe_w2_bytes": w2_b,
            "moe_scales_floats_per_expert": sc_floats,
            "moe_wsum_ints_per_expert": wsum_ints,
        }
        tmp_m = manifest_path.with_suffix(".tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp_m, manifest_path)
        print(
            f"[DENSE DONE] dense={dense_bin.stat().st_size/1e6:.1f} MB, "
            f"aux_bf16={aux_bf16_bin.stat().st_size/1e6:.1f} MB, "
            f"params={params_npz.stat().st_size/1e6:.1f} MB",
            flush=True,
        )

    print(
        f"=== QWEN4-35B-A3B SO4-3.00 QUANTIZATION COMPLETE IN {(time.perf_counter()-t_global)/60:.1f} MIN! ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
