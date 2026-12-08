#!/usr/bin/env python3
"""
Python loader & runtime wrapper for LFM3-1.7B-DSpark SO4-K5.0 (Zero-GPU Zen 5 AVX-512 VNNI).
"""
from __future__ import annotations

import ctypes
import json
import os
import time
from typing import Callable

import numpy as np


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.uint32) << 16
    return np.ascontiguousarray(u32.view(np.float32), dtype=np.float32)


def bind_dspark_apis(lib: ctypes.CDLL) -> None:
    lib.so4_engine_enable_aux_capture.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.so4_engine_enable_aux_capture.restype = None

    lib.dspark_create.argtypes = [
        ctypes.c_void_p,  # target_handle
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.dspark_create.restype = ctypes.c_void_p

    lib.dspark_set_heads.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.dspark_set_heads.restype = None

    lib.dspark_set_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.dspark_set_layer.restype = None

    lib.dspark_reset.argtypes = [ctypes.c_void_p]
    lib.dspark_reset.restype = None

    lib.dspark_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.dspark_rollback.restype = None

    lib.dspark_ingest_ctx.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.dspark_ingest_ctx.restype = None

    lib.dspark_draft_block.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.dspark_draft_block.restype = ctypes.c_int

    lib.dspark_get_timing.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.dspark_get_timing.restype = None

    lib.dspark_destroy.argtypes = [ctypes.c_void_p]
    lib.dspark_destroy.restype = None


class DsparkDraftEngine:
    def __init__(
        self,
        dspark_dir: str,
        lib: ctypes.CDLL,
        target_eng: ctypes.c_void_p,
        embed_fn: Callable[[list[int]], np.ndarray],
        max_seq: int,
    ):
        t0 = time.perf_counter()
        self.dspark_dir = os.path.abspath(dspark_dir)
        self.lib = lib
        self.target_eng = target_eng
        self.max_seq = int(max_seq)
        bind_dspark_apis(lib)

        with open(os.path.join(self.dspark_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        with open(os.path.join(self.dspark_dir, "manifest_dspark_so4.json"), "r", encoding="utf-8") as f:
            man = json.load(f)

        tcfg = cfg["transformer_layer_config"]
        self.n_layers = int(tcfg["num_hidden_layers"])
        self.H = int(tcfg["hidden_size"])
        self.I = int(tcfg["intermediate_size"])
        self.n_q = int(tcfg["num_attention_heads"])
        self.n_kv = int(tcfg["num_key_value_heads"])
        self.hd = int(tcfg["head_dim"])
        self.draft_V = int(cfg["draft_vocab_size"])
        self.draft_V_pad = int(man["matrices"]["lm_head"]["shape"][0])
        self.target_V = int(tcfg["vocab_size"])
        self.markov_rank = int(cfg.get("markov_rank", 256))
        self.swa_win = int(tcfg.get("sliding_window", 256))
        self.eps = float(tcfg.get("rms_norm_eps", 1e-5))
        self.rope_theta = float(tcfg.get("rope_parameters", {}).get("rope_theta", 10000.0))
        self.mask_token_id = int(cfg["mask_token_id"])
        self.aux_layers = [int(i) - 1 for i in cfg["aux_hidden_state_layer_ids"]]
        assert len(self.aux_layers) == 4, f"Expected 4 aux layers, got {self.aux_layers}"

        w_path = os.path.join(self.dspark_dir, "weights_dspark_so4.bin")
        w_bytes = np.fromfile(w_path, dtype=np.uint8)
        npz = np.load(os.path.join(self.dspark_dir, "params_dspark_so4.npz"))

        # Keep every numpy array referenced by C pointers pinned for engine lifetime!
        self._pins: list[np.ndarray] = []

        def pin_f32(key: str) -> np.ndarray:
            arr = npz[key]
            out = _bf16_u16_to_f32(arr) if arr.dtype == np.uint16 else np.ascontiguousarray(arr, dtype=np.float32)
            self._pins.append(out)
            return out

        def pin_u16(key: str) -> np.ndarray:
            out = np.ascontiguousarray(npz[key], dtype=np.uint16)
            self._pins.append(out)
            return out

        # Enable target aux hidden-state capture for layers [2, 10, 18, 22]
        lib.so4_engine_enable_aux_capture(
            target_eng, self.aux_layers[0], self.aux_layers[1], self.aux_layers[2], self.aux_layers[3]
        )

        self.eng = lib.dspark_create(
            target_eng,
            self.max_seq,
            self.n_layers,
            self.H,
            self.I,
            self.n_q,
            self.n_kv,
            self.hd,
            self.draft_V,
            self.draft_V_pad,
            self.target_V,
            self.markov_rank,
            self.swa_win,
            self.eps,
            self.rope_theta,
            w_bytes.ctypes.data,
            int(w_bytes.nbytes),
        )
        if not self.eng:
            raise RuntimeError("dspark_create returned NULL")

        mats = man["matrices"]
        fc_su, fc_sv, fc_rs = pin_f32("fc.su"), pin_f32("fc.sv"), pin_f32("fc.rs")
        lm_su, lm_sv, lm_rs = pin_f32("lm_head.su"), pin_f32("lm_head.sv"), pin_f32("lm_head.rs")
        hidden_norm = pin_f32("hidden_norm.weight")
        final_norm = pin_f32("norm.weight")
        mw1 = pin_u16("markov_head.markov_w1.weight")
        mw2 = pin_u16("markov_head.markov_w2.weight")
        conf_w = pin_f32("confidence_head.proj.weight") if "confidence_head.proj.weight" in npz.files else None
        conf_b = float(_bf16_u16_to_f32(npz["confidence_head.proj.bias"])[0]) if "confidence_head.proj.bias" in npz.files else 0.0
        d2t_abs = np.ascontiguousarray(
            np.arange(self.draft_V, dtype=np.int64) + npz["d2t"].astype(np.int64), dtype=np.int32
        )
        self._pins.append(d2t_abs)

        lib.dspark_set_heads(
            self.eng,
            int(mats["fc"]["offset"]), int(mats["fc"]["nbytes"]),
            fc_su.ctypes.data, fc_sv.ctypes.data, fc_rs.ctypes.data,
            hidden_norm.ctypes.data, final_norm.ctypes.data,
            int(mats["lm_head"]["offset"]), int(mats["lm_head"]["nbytes"]),
            lm_su.ctypes.data, lm_sv.ctypes.data, lm_rs.ctypes.data,
            mw1.ctypes.data, mw2.ctypes.data,
            conf_w.ctypes.data if conf_w is not None else 0,
            conf_b,
            d2t_abs.ctypes.data,
        )

        layer_types = list(tcfg["layer_types"])
        for l in range(self.n_layers):
            lt = 0 if layer_types[l] == "sliding_attention" else 1
            in_ln = pin_f32(f"layers.{l}.input_layernorm.weight")
            pa_ln = pin_f32(f"layers.{l}.post_attention_layernorm.weight")
            qn = pin_f32(f"layers.{l}.self_attn.q_norm.weight")
            kn = pin_f32(f"layers.{l}.self_attn.k_norm.weight")

            names = [f"L{l}.q_proj", f"L{l}.kv_proj", f"L{l}.o_proj", f"L{l}.w13", f"L{l}.w2"]
            offs = (ctypes.c_size_t * 5)(*[int(mats[n]["offset"]) for n in names])
            lens = (ctypes.c_size_t * 5)(*[int(mats[n]["nbytes"]) for n in names])
            sus = (ctypes.c_void_p * 5)(*[pin_f32(f"{n}.su").ctypes.data for n in names])
            svs = (ctypes.c_void_p * 5)(*[pin_f32(f"{n}.sv").ctypes.data for n in names])
            rss = (ctypes.c_void_p * 5)(*[pin_f32(f"{n}.rs").ctypes.data for n in names])
            lib.dspark_set_layer(
                self.eng, l, lt,
                in_ln.ctypes.data, pa_ln.ctypes.data, qn.ctypes.data, kn.ctypes.data,
                offs, lens, sus, svs, rss,
            )

        # Precompute reusable [8, H] block embedding buffer (rows 1..7 permanently hold mask_token_id embedding!)
        mask_emb = np.ascontiguousarray(embed_fn([self.mask_token_id])[0], dtype=np.float32)
        self._block_emb = np.empty((8, self.H), dtype=np.float32)
        self._block_emb[1:] = mask_emb
        self._out_ids = (ctypes.c_int * 8)()

        self.ctx_tokens: list[int] = []
        self.synced: bool = False
        dt_ms = (time.perf_counter() - t0) * 1e3
        print(
            f"[DSPARK] Loaded {os.path.basename(self.dspark_dir)} in {dt_ms:.1f}ms "
            f"(SO4-K5 {w_bytes.nbytes / 1e6:.1f} MB, layers={self.n_layers}, aux={self.aux_layers}, "
            f"draft_V={self.draft_V}, markov_rank={self.markov_rank}, max_seq={self.max_seq})",
            flush=True,
        )

    def reset(self) -> None:
        if self.eng:
            self.lib.dspark_reset(self.eng)
        self.ctx_tokens = []
        self.synced = True

    def rollback(self, new_len: int) -> None:
        if self.eng:
            self.lib.dspark_rollback(self.eng, int(new_len))
        del self.ctx_tokens[new_len:]
        self.synced = True

    def invalidate(self) -> None:
        self.synced = False

    def ingest(self, start_pos: int, token_ids: list[int]) -> None:
        if not self.eng or not token_ids:
            return
        n = len(token_ids)
        self.lib.dspark_ingest_ctx(self.eng, int(start_pos), int(n))
        if start_pos == len(self.ctx_tokens):
            self.ctx_tokens.extend(token_ids)
        else:
            self.ctx_tokens = self.ctx_tokens[:start_pos] + list(token_ids)

    def draft(self, anchor_emb: np.ndarray, anchor_pos: int, anchor_tok_id: int, max_draft: int = 7) -> list[int]:
        if not self.eng or not self.synced or max_draft <= 0 or anchor_pos <= 0:
            return []
        self._block_emb[0] = anchor_emb
        k = self.lib.dspark_draft_block(
            self.eng,
            self._block_emb.ctypes.data,
            int(anchor_pos),
            int(anchor_tok_id),
            int(min(max_draft, 7)),
            self._out_ids,
        )
        return [int(self._out_ids[i]) for i in range(k)]

    def timing(self) -> dict[str, float | int]:
        if not self.eng:
            return {"ingest_ms": 0.0, "draft_ms": 0.0, "calls": 0, "ctx_len": 0}
        ti = ctypes.c_double(0.0)
        td = ctypes.c_double(0.0)
        calls = ctypes.c_int(0)
        clen = ctypes.c_int(0)
        self.lib.dspark_get_timing(
            self.eng, ctypes.byref(ti), ctypes.byref(td), ctypes.byref(calls), ctypes.byref(clen)
        )
        c = int(calls.value)
        return {
            "ingest_ms": round(ti.value * 1e3, 2),
            "draft_ms": round(td.value * 1e3, 2),
            "avg_draft_ms": round((td.value * 1e3) / max(1, c), 2),
            "calls": c,
            "ctx_len": int(clen.value),
        }

    def close(self) -> None:
        if self.eng:
            try:
                self.lib.so4_engine_enable_aux_capture(self.target_eng, -1, -1, -1, -1)
            except Exception:
                pass
            self.lib.dspark_destroy(self.eng)
            self.eng = None
        self._pins.clear()
        self.ctx_tokens.clear()
        self.synced = False
