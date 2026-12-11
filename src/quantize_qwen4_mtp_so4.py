#!/usr/bin/env python3
"""
Lean HTR-XDNA SO4-3.00 + per-row INT8 quantizer for Qwen/Qwen4-35B-A3B Native MTP module.
Reads ONLY shards 31-33 of the BF16 checkpoint and writes lean sidecar MTP files (~345 MiB total)
into the Qwen4-35B-A3B-HTR-SO4 model directory without modifying any existing model files.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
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
    N, K = W.shape
    assert N % 512 == 0 and K % 256 == 0, f"Unaligned SO4 shape {(N, K)}"

    rng = np.random.default_rng(seed)
    su = rng.choice([-1.0, 1.0], size=K).astype(np.float32)
    sv = rng.choice([-1.0, 1.0], size=N).astype(np.float32)

    Wt = blk_had_rows(blk_had_cols(W * sv[:, None] * su[None, :]))
    rs = np.sqrt(np.mean(Wt * Wt, axis=1) + 1e-12).astype(np.float32)

    nb8 = K // 8
    n32 = N // 32
    W_blk = Wt.reshape(n32, 4, 8, nb8, 8).transpose(3, 0, 1, 4, 2)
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


def encode_row_i8(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Per-row symmetric INT8 quantization [N, K] -> (q_i8 [N, K], scale [N], wsum_128 [N], rel_err)."""
    amax = np.max(np.abs(W), axis=1)
    sc = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(W / sc[:, None]), -127, 127).astype(np.int8)
    rec = q.astype(np.float32) * sc[:, None]
    diff = rec - W
    rel_err = float(np.sqrt(np.sum(diff * diff) / (np.sum(W * W) + 1e-12)))
    wsum = (np.sum(q.astype(np.int32), axis=1) * 128).astype(np.int32)
    return np.ascontiguousarray(q), sc, wsum, rel_err


class ShardedLoader:
    def __init__(self, src_dir: Path, weight_map: dict[str, str]):
        self.src_dir = src_dir
        self.wm = weight_map

    def load_tensor(self, key: str) -> torch.Tensor:
        shard = self.wm[key]
        with safe_open(str(self.src_dir / shard), framework="pt", device="cpu") as f:
            return f.get_tensor(key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Qwen4-35B-A3B"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Qwen4-35B-A3B-HTR-SO4"))
    args = ap.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    t0 = time.perf_counter()

    wm = json.loads((src_dir / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg["text_config"]
    H = int(tc["hidden_size"])
    I_moe = int(tc["moe_intermediate_size"])
    n_experts = int(tc["num_experts"])

    cb_i8 = np.load(out_dir / "codebook_i8.npy")
    cb_f = cb_i8.astype(np.float32) / S_CB
    cb_u32 = np.ascontiguousarray(cb_i8, dtype=np.int8).view(np.uint32).reshape(2048)

    loader = ShardedLoader(src_dir, wm)

    # 1. MoE experts (256 experts -> exact same format as weights_moe_L*.bin!)
    w13_b = (2 * I_moe * H * 3) // 8
    w2_b = (H * I_moe * 3) // 8
    moe_stride_b = w13_b + w2_b
    sc_floats = H + 2 * I_moe * 2 + I_moe + H * 2
    wsum_ints = 2 * I_moe + H

    wf = out_dir / "weights_mtp_moe.bin"
    sf = out_dir / "scales_mtp_moe.bin"
    wsf = out_dir / "wsum_mtp_moe.bin"
    if not (wf.exists() and sf.exists() and wsf.exists()
            and wf.stat().st_size == n_experts * moe_stride_b):
        tl0 = time.perf_counter()
        w13_all = loader.load_tensor("mtp.layers.0.mlp.experts.gate_up_proj").float().numpy()
        w2_all = loader.load_tensor("mtp.layers.0.mlp.experts.down_proj").float().numpy()
        w_buf = np.empty(n_experts * moe_stride_b, dtype=np.uint8)
        sc_arr = np.empty((n_experts, sc_floats), dtype=np.float32)
        ws_arr = np.empty((n_experts, wsum_ints), dtype=np.int32)
        err13_sum = 0.0
        err2_sum = 0.0
        for e in range(n_experts):
            s13, su13, sv13, rs13, ws13, e13 = encode_so4_unified(
                w13_all[e], cb_f, cb_u32, seed=500000 + e * 2
            )
            s2, su2, sv2, rs2, ws2, e2 = encode_so4_unified(
                w2_all[e], cb_f, cb_u32, seed=500000 + e * 2 + 1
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
        w_buf.tofile(wf.with_suffix(".tmp")); os.replace(wf.with_suffix(".tmp"), wf)
        sc_arr.tofile(sf.with_suffix(".tmp")); os.replace(sf.with_suffix(".tmp"), sf)
        ws_arr.tofile(wsf.with_suffix(".tmp")); os.replace(wsf.with_suffix(".tmp"), wsf)
        del w13_all, w2_all, w_buf, sc_arr, ws_arr
        print(
            f"[MTP MoE] 256 experts in {time.perf_counter()-tl0:.1f}s | "
            f"mean rel_err: w13={err13_sum/n_experts:.4f}, w2={err2_sum/n_experts:.4f}",
            flush=True,
        )
    else:
        print("[MTP MoE] Already complete, skipping.", flush=True)

    # 2. MTP dense SO4 projections + INT8 fc_embedding/fc_hidden + aux BF16 + params_mtp.npz
    tl0 = time.perf_counter()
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

    # Fusion norms + lossless BF16 fc_embedding & fc_hidden (8.39 MB each -> 0.0000 rel_err, avoids diagonal outlier crush!)
    params["pre_fc_norm_embedding"] = loader.load_tensor("mtp.pre_fc_norm_embedding.weight").float().numpy()
    params["pre_fc_norm_hidden"] = loader.load_tensor("mtp.pre_fc_norm_hidden.weight").float().numpy()
    add_aux_bf16("fc_embedding", loader.load_tensor("mtp.fc_embedding.weight"))
    add_aux_bf16("fc_hidden", loader.load_tensor("mtp.fc_hidden.weight"))
    e_fe = 0.0
    e_fh = 0.0
    old_fc = out_dir / "weights_mtp_fc_i8.bin"
    if old_fc.exists():
        old_fc.unlink()

    # MTP final hyper_connection_mixer
    params["final_hc.norm"] = loader.load_tensor("mtp.hyper_connection_mixer.hc_norm.weight").float().numpy()
    add_aux_bf16("final_hc.down", loader.load_tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight"))
    add_aux_bf16("final_hc.up", loader.load_tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight"))

    # MTP layer 0 attn_hc & mlp_hc
    lp = "mtp.layers.0"
    for role in ("attn", "mlp"):
        hp = f"{lp}.{role}_hyper_connection"
        params[f"L0.{role}_hc.norm"] = loader.load_tensor(f"{hp}.hc_norm.weight").float().numpy()
        params[f"L0.{role}_hc.inject"] = loader.load_tensor(f"{hp}.block_inject_weight.weight").float().numpy()
        add_aux_bf16(f"L0.{role}_hc.down", loader.load_tensor(f"{hp}.input_mix_weight_down.weight"))
        add_aux_bf16(f"L0.{role}_hc.up", loader.load_tensor(f"{hp}.input_mix_weight_up.weight"))

    # MTP layer 0 QSA
    ap = f"{lp}.self_attn"
    params["L0.qsa.q_norm"] = loader.load_tensor(f"{ap}.q_norm.weight").float().numpy()
    params["L0.qsa.k_norm"] = loader.load_tensor(f"{ap}.k_norm.weight").float().numpy()
    params["L0.qsa.idx_q_norm"] = loader.load_tensor(f"{ap}.indexer.q_layernorm.weight").float().numpy()
    params["L0.qsa.idx_k_norm"] = loader.load_tensor(f"{ap}.indexer.k_layernorm.weight").float().numpy()
    add_aux_bf16("L0.qsa.idx_qk_proj", loader.load_tensor(f"{ap}.indexer.index_qk_proj.weight"))

    qw = loader.load_tensor(f"{ap}.q_proj.weight").float()
    kw = loader.load_tensor(f"{ap}.k_proj.weight").float()
    vw = loader.load_tensor(f"{ap}.v_proj.weight").float()
    qkv = torch.cat([qw, kw, vw], dim=0).numpy()
    del qw, kw, vw
    e_qkv = add_dense("L0.qkv", qkv, seed=550001)
    del qkv
    ow = loader.load_tensor(f"{ap}.o_proj.weight").float().numpy()
    e_o = add_dense("L0.o_proj", ow, seed=550002)
    del ow

    # MTP layer 0 router + shared expert
    mp = f"{lp}.mlp"
    params["L0.router_w"] = loader.load_tensor(f"{mp}.gate.weight").float().numpy()
    params["L0.sh_gate_w"] = loader.load_tensor(f"{mp}.shared_expert_gate.weight").float().reshape(-1).numpy()
    sg = loader.load_tensor(f"{mp}.shared_expert.gate_proj.weight").float()
    su_ = loader.load_tensor(f"{mp}.shared_expert.up_proj.weight").float()
    sh13 = torch.cat([sg, su_], dim=0).numpy()
    del sg, su_
    e_sh13 = add_dense("L0.sh_w13", sh13, seed=550003)
    del sh13
    sh2 = loader.load_tensor(f"{mp}.shared_expert.down_proj.weight").float().numpy()
    e_sh2 = add_dense("L0.sh_w2", sh2, seed=550004)
    del sh2

    dense_bin = out_dir / "weights_mtp_dense_so4.bin"
    wsum_dense_bin = out_dir / "wsum_mtp_dense.bin"
    aux_bf16_bin = out_dir / "weights_mtp_aux_bf16.bin"
    params_npz = out_dir / "params_mtp.npz"
    manifest_path = out_dir / "manifest_mtp.json"

    with open(dense_bin.with_suffix(".tmp"), "wb") as fh:
        for ch in dense_chunks: fh.write(ch.tobytes())
    os.replace(dense_bin.with_suffix(".tmp"), dense_bin)

    with open(wsum_dense_bin.with_suffix(".tmp"), "wb") as fh:
        for ch in wsum_chunks: fh.write(ch.tobytes())
    os.replace(wsum_dense_bin.with_suffix(".tmp"), wsum_dense_bin)

    with open(aux_bf16_bin.with_suffix(".tmp"), "wb") as fh:
        for ch in aux_chunks: fh.write(ch.tobytes())
    os.replace(aux_bf16_bin.with_suffix(".tmp"), aux_bf16_bin)

    tmp_npz = out_dir / "params_mtp_tmp.npz"
    np.savez(str(tmp_npz), **params)
    os.replace(tmp_npz, params_npz)

    manifest = {
        "model_type": "qwen4_moe_mtp",
        "format": "HTR-XDNA-SO4-3.00+FC-BF16",
        "num_mtp_layers": 1,
        "hidden_size": H,
        "hc_count": int(tc["hc_count"]),
        "hc_lowrank": int(tc["hc_lowrank"]),
        "num_experts": n_experts,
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

    tot_mb = sum(p.stat().st_size for p in [wf, sf, wsf, dense_bin, wsum_dense_bin, aux_bf16_bin, params_npz]) / 1e6
    print(
        f"[MTP DENSE] {time.perf_counter()-tl0:.1f}s | err: fc_emb={e_fe:.5f} fc_hid={e_fh:.5f} "
        f"qkv={e_qkv:.4f} out={e_o:.4f} sh13={e_sh13:.4f} sh2={e_sh2:.4f}",
        flush=True,
    )
    print(f"=== MTP QUANTIZATION COMPLETE in {time.perf_counter()-t0:.1f}s | TOTAL DISK = {tot_mb:.1f} MB ===", flush=True)


if __name__ == "__main__":
    main()
