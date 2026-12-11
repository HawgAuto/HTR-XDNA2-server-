#!/usr/bin/env python3
"""
Fast C-accelerated SO4-3.00 quantizer for thinkingmachines/Inkling-2-Mini (Inkling2LoopForCausalLM).
Dequantizes NVFP4 (layers 0..19) and MXFP8 (layers 20..23) bit-identically to Hugging Face transformers,
deinterleaves w13 -> [gate, up], encodes all dense projections + lm_head + all 24x128=3072 MoE experts
into unified AIE2P XDNA2 SO4-3.00 slabs (N=2048/3072/1024/100352) + compact 256-row Zen 5 VNNI tails.
Resumable per layer!
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.environ.get("HTR_UPSTREAM_DIR", "."))
from htr.xdna_so4 import (
    S_CB,
    blk_had_cols,
    blk_had_rows,
    build_vldb4x32_lut,
    run_so4_viterbi,
)

PACK_LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libinkling2_pack.so"))
PACK_LIB.pack_so4_unified_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
PACK_LIB.pack_so4_tail_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_BYTE_IDX = torch.arange(256, dtype=torch.long)
BYTE_TO_E2M1 = torch.stack((E2M1_TABLE[_BYTE_IDX & 0xF], E2M1_TABLE[_BYTE_IDX >> 4]), dim=-1)


def dequant_experts_layer(f, layer_idx: int, which: str) -> torch.Tensor:
    """Bit-exact match to Hugging Face Inkling2LoopDequantizeExperts (+ Interleave(dim=1) for w13)."""
    pref = f"model.llm.layers.{layer_idx}.mlp.experts.{which}"
    w = f.get_tensor(f"{pref}_weight")
    sc = f.get_tensor(f"{pref}_weight_scale")
    amax_key = f"{pref}_weight_amax"
    keys = set(f.keys())
    has_amax = amax_key in keys

    num_experts, rows = w.shape[:2]
    cols = w.shape[2] * 2 if has_amax else w.shape[2]
    out = torch.empty((num_experts, rows, cols), dtype=torch.float32)

    if has_amax:
        amax = f.get_tensor(amax_key).float()
        denom = f.get_tensor(f"{pref}_weight_outer_scale_denominator").float()
        efac = amax / denom
        for s in range(0, num_experts, 16):
            sl = slice(s, min(s + 16, num_experts))
            bs = sc[sl].float()
            codes = w[sl].to(torch.uint8).long()
            vals = BYTE_TO_E2M1[codes].view(*bs.shape, 16) * bs[..., None]
            vals = vals * efac[sl, None, None, None]
            out[sl] = vals.reshape(-1, rows, cols)
    else:
        for s in range(0, num_experts, 16):
            sl = slice(s, min(s + 16, num_experts))
            bs = sc[sl].float()
            vals = w[sl].float().view(*bs.shape, 32) * torch.exp2(bs - 127.0)[..., None]
            out[sl] = vals.reshape(-1, rows, cols)

    if which == "w13":
        # Interleave(dim=1): [128, 2304, 2304] -> [128, 1152, 2, 2304] -> transpose(1,2) -> [128, 2304, 2304] = [gate, up]
        out = out.reshape(num_experts, rows // 2, 2, cols).transpose(1, 2).reshape(num_experts, rows, cols).contiguous()
    return out


def encode_so4_fast(
    W: np.ndarray,
    cb_f: np.ndarray,
    seed: int,
    shared_su: np.ndarray | None = None,
    unified: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fast isotropic SO4-3.00 Viterbi encode using C Viterbi + C slab packer.
    unified=True requires N % 512 == 0, K % 256 == 0 (NPU unified slab).
    unified=False requires N % 128 == 0, K % 256 == 0 (compact 256-row VNNI tail).
    """
    N, K = W.shape
    if unified:
        assert N % 512 == 0 and K % 256 == 0, f"Bad unified shape {(N, K)}"
    else:
        assert N % 128 == 0 and K % 256 == 0, f"Bad tail shape {(N, K)}"

    rng = np.random.default_rng(seed)
    su = shared_su if shared_su is not None else rng.choice([-1.0, 1.0], size=K).astype(np.float32)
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
    # Compute relative Frobenius error directly in rotated domain (Hadamard is orthogonal!)
    rec_wt = rec.reshape(nb8, n32, 4, 8, 8) * rs_blk
    diff = rec_wt - W_blk
    rel_err = float(np.sqrt(np.sum(diff * diff) / (np.sum(W_blk * W_blk) + 1e-12)))

    all_states = np.ascontiguousarray(states.reshape(nb8, n32, 64), dtype=np.int32)
    all_negs = np.ascontiguousarray(negs.reshape(nb8, n32, 64, 4), dtype=np.uint8)

    if unified:
        slab_bytes = (N * K * 3) // 8
        slab = np.empty(slab_bytes, dtype=np.uint8)
        PACK_LIB.pack_so4_unified_c(all_states.ctypes.data, all_negs.ctypes.data, slab.ctypes.data, N, K)
    else:
        slab_bytes = nb8 * n32 * 96
        slab = np.empty(slab_bytes, dtype=np.uint8)
        PACK_LIB.pack_so4_tail_c(all_states.ctypes.data, all_negs.ctypes.data, slab.ctypes.data, N, K)

    return slab, su, sv, rs, rel_err


def main():
    src_dir = Path(os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Inkling-2-Mini"))
    out_dir = Path(os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Inkling-2-Mini-HTR-SO4"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cb_i8 = np.load(os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "so4_L11_cb.npy"))
    cb_f = cb_i8.astype(np.float32) / S_CB
    lut = build_vldb4x32_lut(cb_i8)
    np.save(out_dir / "codebook_i8.npy", cb_i8)
    lut.tofile(out_dir / "lut_vldb4x32.bin")

    for fn in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"]:
        if (src_dir / fn).exists():
            shutil.copy2(src_dir / fn, out_dir / fn)

    sf_path = src_dir / "model-00001-of-00001.safetensors"
    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg["text_config"]
    n_layers = tc["num_hidden_layers"]
    n_experts = tc["n_routed_experts"]
    H = tc["hidden_size"]
    I_moe = tc["intermediate_size"]
    unpadded_V = tc["unpadded_vocab_size"]
    local_set = set(tc["local_layer_ids"])

    t_global = time.perf_counter()
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        # 1. Export embed_tokens.bf16.bin
        emb_path = out_dir / "embed_tokens.bf16.bin"
        if not emb_path.exists():
            emb = f.get_tensor("model.llm.embed.weight").contiguous()
            emb.view(torch.uint16).numpy().tofile(emb_path)
            print(f"[EMBED] Exported {tuple(emb.shape)} BF16 -> {emb_path.stat().st_size/1e6:.1f} MB", flush=True)
            del emb

        # 2. Export dense projections + lm_head -> weights_dense_so4.bin + params_inkling2.npz
        dense_bin = out_dir / "weights_dense_so4.bin"
        params_npz = out_dir / "params_inkling2.npz"
        manifest_path = out_dir / "manifest_inkling2.json"

        if not (dense_bin.exists() and params_npz.exists()):
            print("[DENSE] Encoding 24 layers of attention dense projections + lm_head...", flush=True)
            params: dict[str, np.ndarray] = {}
            dense_manifest: dict[str, dict] = {}
            dense_chunks: list[np.ndarray] = []
            offset = 0

            def add_dense(name: str, W_np: np.ndarray, seed: int):
                nonlocal offset
                t0 = time.perf_counter()
                slab, su, sv, rs, err = encode_so4_fast(W_np, cb_f, seed=seed, unified=True)
                # 4096-byte align each matrix in weights_dense_so4.bin
                pad = (4096 - (len(slab) % 4096)) % 4096
                dense_manifest[name] = {
                    "shape": [int(W_np.shape[0]), int(W_np.shape[1])],
                    "offset": int(offset),
                    "nbytes": int(len(slab)),
                    "rel_err": round(err, 6),
                }
                dense_chunks.append(slab)
                if pad:
                    dense_chunks.append(np.zeros(pad, dtype=np.uint8))
                offset += len(slab) + pad
                params[f"{name}.su"] = su
                params[f"{name}.sv"] = sv
                params[f"{name}.rs"] = rs
                return err, (time.perf_counter() - t0) * 1000.0

            # Global non-layer params
            params["embed_norm"] = f.get_tensor("model.llm.embed_norm.weight").float().numpy()
            params["norm"] = f.get_tensor("model.llm.norm.weight").float().numpy()
            params["attn_res.output_query"] = f.get_tensor("model.llm.attn_res.output_query").float().numpy()

            # Merge middle_cycle_cross_pass queries -> [12, 4, 2304] (query, key, value, mlp)
            mq = f.get_tensor("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
            mkv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
            params["message_queries"] = torch.cat([mq[:, :1], mkv, mq[:, 1:]], dim=1).contiguous().numpy()

            for l in range(n_layers):
                is_local = l in local_set
                p = f"model.llm.layers.{l}"
                if l > 0:
                    # attn_queries.{l-1} -> layers.{l}.attention_input.query
                    params[f"L{l}.attn_res_q"] = f.get_tensor(f"model.llm.attn_res.attn_queries.{l-1}").float().numpy()
                params[f"L{l}.mlp_res_q"] = f.get_tensor(f"model.llm.attn_res.mlp_queries.{l}").float().numpy()

                if is_local:
                    params[f"L{l}.attn_norm"] = f.get_tensor(f"{p}.attn_norm.weight").float().numpy()
                    params[f"L{l}.k_sconv_w"] = f.get_tensor(f"{p}.attn.k_sconv.weight").float().squeeze(1).numpy()
                    params[f"L{l}.v_sconv_w"] = f.get_tensor(f"{p}.attn.v_sconv.weight").float().squeeze(1).numpy()
                else:
                    params[f"L{l}.q_input_norm"] = f.get_tensor(f"{p}.q_input_norm.weight").float().numpy()
                    params[f"L{l}.k_input_norm"] = f.get_tensor(f"{p}.k_input_norm.weight").float().numpy()
                    params[f"L{l}.v_input_norm"] = f.get_tensor(f"{p}.v_input_norm.weight").float().numpy()
                    params[f"L{l}.k_sconv_static"] = f.get_tensor(f"{p}.attn.k_sconv.static_w").float().numpy()
                    params[f"L{l}.k_sconv_proj"] = f.get_tensor(f"{p}.attn.k_sconv.weight_proj").float().numpy()
                    params[f"L{l}.v_sconv_static"] = f.get_tensor(f"{p}.attn.v_sconv.static_w").float().numpy()
                    params[f"L{l}.v_sconv_proj"] = f.get_tensor(f"{p}.attn.v_sconv.weight_proj").float().numpy()

                params[f"L{l}.mlp_norm"] = f.get_tensor(f"{p}.mlp_norm.weight").float().numpy()
                params[f"L{l}.attn_sconv_w"] = f.get_tensor(f"{p}.attn_sconv.weight").float().squeeze(1).numpy()
                params[f"L{l}.mlp_sconv_w"] = f.get_tensor(f"{p}.mlp_sconv.weight").float().squeeze(1).numpy()
                params[f"L{l}.q_l2_scale"] = f.get_tensor(f"{p}.attn.q_l2_clip.scale").float().numpy()
                params[f"L{l}.rel_l2_scale"] = f.get_tensor(f"{p}.attn.rel_l2_clip.scale").float().numpy()
                params[f"L{l}.wr_du"] = f.get_tensor(f"{p}.attn.wr_du.weight").float().numpy()
                params[f"L{l}.rel_proj"] = f.get_tensor(f"{p}.attn.rel_logits_proj.proj").float().numpy()
                params[f"L{l}.sink_proj"] = f.get_tensor(f"{p}.attn.attn_sink_proj.weight").float().numpy()
                params[f"L{l}.router_w"] = f.get_tensor(f"{p}.mlp.gate.weight").float().numpy()
                params[f"L{l}.router_b"] = f.get_tensor(f"{p}.mlp.gate.bias").float().numpy()

                # Loop controllers (layers 6..17)
                if 6 <= l < 18:
                    for ck in ("attn", "k", "v", "mlp"):
                        params[f"L{l}.ctrl.{ck}.down"] = f.get_tensor(f"{p}.controllers.{ck}.down_weight").float().numpy()
                        params[f"L{l}.ctrl.{ck}.forget"] = f.get_tensor(f"{p}.controllers.{ck}.forget_weight").float().numpy()
                        params[f"L{l}.ctrl.{ck}.gain"] = f.get_tensor(f"{p}.controllers.{ck}.gain_weight").float().numpy()

                # Encode dense projections to SO4-3.00
                e_q, _ = add_dense(f"L{l}.wq_du", f.get_tensor(f"{p}.attn.wq_du.weight").float().numpy(), 1000 + l * 10 + 0)
                e_g, _ = add_dense(f"L{l}.gate_attn", f.get_tensor(f"{p}.attn.gate_attn.weight").float().numpy(), 1000 + l * 10 + 1)
                e_k, _ = add_dense(f"L{l}.wk_dv", f.get_tensor(f"{p}.attn.wk_dv.weight").float().numpy(), 1000 + l * 10 + 2)
                e_v, _ = add_dense(f"L{l}.wv_dv", f.get_tensor(f"{p}.attn.wv_dv.weight").float().numpy(), 1000 + l * 10 + 3)
                wo = f.get_tensor(f"{p}.attn.wo_ud.weight").float().numpy()
                e_o, _ = add_dense(f"L{l}.wo_ud_top", np.ascontiguousarray(wo[:2048]), 1000 + l * 10 + 4)
                params[f"L{l}.wo_ud_tail"] = np.ascontiguousarray(wo[2048:2304], dtype=np.float32)
                print(f"  [DENSE L{l:02d}] rel_err: q={e_q:.4f} g={e_g:.4f} k={e_k:.4f} v={e_v:.4f} o={e_o:.4f}", flush=True)

            # Encode lm_head (unembed[:200058]) split into 2 x [100352, 2304]
            lm = f.get_tensor("model.llm.unembed.weight")[:unpadded_V].float().numpy()
            lm_pad = np.zeros((200704, H), dtype=np.float32)
            lm_pad[:unpadded_V] = lm
            del lm
            e_lm0, ms0 = add_dense("lm_head_0", np.ascontiguousarray(lm_pad[:100352]), 9001)
            e_lm1, ms1 = add_dense("lm_head_1", np.ascontiguousarray(lm_pad[100352:200704]), 9002)
            del lm_pad
            print(f"  [LM_HEAD] half0 err={e_lm0:.4f} ({ms0:.0f}ms), half1 err={e_lm1:.4f} ({ms1:.0f}ms)", flush=True)

            with open(dense_bin, "wb") as bf:
                for ch in dense_chunks:
                    bf.write(ch.tobytes())
            np.savez(params_npz, **params)
            manifest_path.write_text(json.dumps({
                "model_type": "inkling2_loop_so4",
                "hidden_size": H,
                "num_hidden_layers": n_layers,
                "n_routed_experts": n_experts,
                "intermediate_size": I_moe,
                "unpadded_vocab_size": unpadded_V,
                "dense_matrices": dense_manifest,
                "moe_w13_top_bytes": (2048 * 2304 * 3) // 8,
                "moe_w2_top_bytes": (2048 * 1280 * 3) // 8,
                "moe_w13_tail_bytes": (2304 // 8) * (256 // 32) * 96,
                "moe_w2_tail_bytes": (1280 // 8) * (256 // 32) * 96,
                "moe_scales_floats_per_expert": 2304 * 3 + 1280 + 2304 * 2,
            }, indent=2))
            print(f"[DENSE DONE] weights_dense_so4.bin={dense_bin.stat().st_size/1e6:.1f} MB, params={params_npz.stat().st_size/1e6:.1f} MB in {time.perf_counter()-t_global:.1f}s", flush=True)

        # 3. Quantize MoE experts per layer (resumable!)
        w13_top_b = (2048 * 2304 * 3) // 8
        w2_top_b  = (2048 * 1280 * 3) // 8
        w13_tail_b = (2304 // 8) * (256 // 32) * 96
        w2_tail_b  = (1280 // 8) * (256 // 32) * 96

        for l in range(n_layers):
            top_f = out_dir / f"weights_moe_L{l:02d}.bin"
            tail_f = out_dir / f"weights_moe_tail_L{l:02d}.bin"
            sc_f = out_dir / f"scales_moe_L{l:02d}.bin"
            if top_f.exists() and tail_f.exists() and sc_f.exists() and top_f.stat().st_size == n_experts * (w13_top_b + w2_top_b):
                print(f"[MOE L{l:02d}] Already complete, skipping.", flush=True)
                continue

            tl0 = time.perf_counter()
            w13_all = dequant_experts_layer(f, l, "w13").numpy()  # [128, 2304, 2304]
            w2_all  = dequant_experts_layer(f, l, "w2").numpy()   # [128, 2304, 1152]

            top_buf = np.empty(n_experts * (w13_top_b + w2_top_b), dtype=np.uint8)
            tail_buf = np.empty(n_experts * (w13_tail_b + w2_tail_b), dtype=np.uint8)
            sc_arr = np.empty((n_experts, 2304 * 3 + 1280 + 2304 * 2), dtype=np.float32)

            err13_sum = 0.0
            err2_sum = 0.0
            w2_pad = np.zeros((2304, 1280), dtype=np.float32)

            for e in range(n_experts):
                # w13 [2304, 2304] -> top [2048, 2304] + tail [256, 2304] sharing su[2304]
                W13 = w13_all[e]
                s13_top, su13, sv13_top, rs13_top, e13t = encode_so4_fast(W13[:2048], cb_f, seed=100000 + l * 1000 + e * 2, unified=True)
                s13_tail, _, sv13_tail, rs13_tail, _ = encode_so4_fast(W13[2048:2304], cb_f, seed=200000 + l * 1000 + e * 2, shared_su=su13, unified=False)

                # w2 [2304, 1152] -> pad K to 1280 -> top [2048, 1280] + tail [256, 1280] sharing su[1280]
                w2_pad[:, :1152] = w2_all[e]
                w2_pad[:, 1152:] = 0.0
                s2_top, su2, sv2_top, rs2_top, e2t = encode_so4_fast(w2_pad[:2048], cb_f, seed=100000 + l * 1000 + e * 2 + 1, unified=True)
                s2_tail, _, sv2_tail, rs2_tail, _ = encode_so4_fast(w2_pad[2048:2304], cb_f, seed=200000 + l * 1000 + e * 2 + 1, shared_su=su2, unified=False)

                err13_sum += e13t
                err2_sum += e2t

                t_off = e * (w13_top_b + w2_top_b)
                top_buf[t_off : t_off + w13_top_b] = s13_top
                top_buf[t_off + w13_top_b : t_off + w13_top_b + w2_top_b] = s2_top

                tl_off = e * (w13_tail_b + w2_tail_b)
                tail_buf[tl_off : tl_off + w13_tail_b] = s13_tail
                tail_buf[tl_off + w13_tail_b : tl_off + w13_tail_b + w2_tail_b] = s2_tail

                pos = 0
                sc_arr[e, pos:pos+2304] = su13; pos += 2304
                sc_arr[e, pos:pos+2048] = sv13_top; pos += 2048
                sc_arr[e, pos:pos+256]  = sv13_tail; pos += 256
                sc_arr[e, pos:pos+2048] = rs13_top; pos += 2048
                sc_arr[e, pos:pos+256]  = rs13_tail; pos += 256
                sc_arr[e, pos:pos+1280] = su2; pos += 1280
                sc_arr[e, pos:pos+2048] = sv2_top; pos += 2048
                sc_arr[e, pos:pos+256]  = sv2_tail; pos += 256
                sc_arr[e, pos:pos+2048] = rs2_top; pos += 2048
                sc_arr[e, pos:pos+256]  = rs2_tail; pos += 256

            # Atomic writes per layer
            top_buf.tofile(top_f.with_suffix(".tmp"))
            os.replace(top_f.with_suffix(".tmp"), top_f)
            tail_buf.tofile(tail_f.with_suffix(".tmp"))
            os.replace(tail_f.with_suffix(".tmp"), tail_f)
            sc_arr.tofile(sc_f.with_suffix(".tmp"))
            os.replace(sc_f.with_suffix(".tmp"), sc_f)
            del w13_all, w2_all, top_buf, tail_buf, sc_arr

            dt_l = time.perf_counter() - tl0
            elap = time.perf_counter() - t_global
            rem = dt_l * (n_layers - 1 - l)
            print(
                f"[MOE L{l:02d}/23] 128 experts in {dt_l:.1f}s | mean rel_err: w13={err13_sum/n_experts:.4f}, w2={err2_sum/n_experts:.4f} | elapsed={elap/60:.1f}m, ETA={rem/60:.1f}m",
                flush=True,
            )

    print(f"=== ALL 24 LAYERS QUANTIZED TO SO4-3.00 IN {(time.perf_counter()-t_global)/60:.1f} MINUTES! ===", flush=True)


if __name__ == "__main__":
    main()
