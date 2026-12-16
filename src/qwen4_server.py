#!/usr/bin/env python3
"""
OpenAI-Compatible Continuous-Batching API Server for Qwen/Qwen4-35B-A3B (HTR-XDNA SO4-3.00)
on AMD Strix Halo XDNA2 NPU + Zen 5 AVX-512.

Features:
  - True Continuous Batching (B = 1..8 concurrent active slots via q4_engine_decode_batch)
  - Single dedicated engine worker thread (clean 16-core OpenMP pool, zero thread-pool thrashing)
  - 32-core XDNA2 NPU i8_pf512_128 prefill (740+ tok/s) + concurrent NPU||Zen5 LM head + 16+ TOP/s L2-fused MoE
  - Zero-copy NVMe SSD PLE offload (38.15 GiB table) + bounded O(1) hot-row LRU RAM cache
  - OpenAI API: GET /health, GET /v1/models, GET /v1/stats, POST /v1/chat/completions, POST /v1/completions
"""
from __future__ import annotations

import os

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import asyncio
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
import threading
import time
import traceback
from typing import Any
import uuid

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel, ConfigDict
import uvicorn

from qwen4_runner import Q4_MAX_SLOTS, Q4_MAX_VERIFY_M, BoundedSAM, DualSAMDrafter, NgramIndex, Qwen4NpuModel, draft_ngram_tokens, make_suffix_drafter, sample_token
from qwen4_vision import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    PreparedVisionPrompt,
    Qwen4VisionEncoder,
    build_vision_prompt,
    extract_images_from_messages,
)

MODEL_ID = "Qwen4-35B-A3B"
MODEL_ALIASES = ["Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B", "qwen4-35b-a3b", "qwen4"]

_THINK_CLOSE_SHORT = "\n</think>\n"
_THINK_CLOSE_LONG = (
    "\n\nI have reached my thinking budget, so I will stop reasoning here and act on what I have.\n</think>\n\n"
)


def compute_think_budget_limit(start_in_think: bool, cfg_budget: int, max_tokens: int) -> int:
    """Q4.3a (wave22e): Bound <think> tokens so small/medium max_tokens never truncate mid-thought.
    cfg_budget < 0 disables; cfg_budget == 0 uses automatic half/capped budget; cfg_budget > 0 sets explicit cap.
    """
    if (not start_in_think) or cfg_budget < 0 or max_tokens <= 32:
        return 0
    if max_tokens <= 256:
        answer_reserve = max(64, (max_tokens * 2) // 3)
    else:
        answer_reserve = min(256, max(64, max_tokens // 2))
    cap = max(0, max_tokens - answer_reserve)
    raw_limit = cfg_budget if cfg_budget > 0 else (max_tokens // 2)
    return max(0, min(raw_limit, cap))


@dataclass
class _GenRequest:
    req_id: str
    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    stop_seqs: list[str]
    rng: np.random.Generator
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[tuple[str, Any]]
    slot: int = -1
    seen_ids: list[int] = field(default_factory=list)
    gen_ids: list[int] = field(default_factory=list)
    prev_text: str = ""
    last_tok: int = -1
    emitted: int = 0
    cancelled: bool = False
    submitted_t: float = field(default_factory=time.perf_counter)
    prefill_ms: float = 0.0
    ngram_idx: NgramIndex | DualSAMDrafter | None = None
    max_stop_len: int = 0
    dec_anchor: int = 0
    dec_prefix: str = ""
    pf_pos: int = 0
    pf_splits: list[int] = field(default_factory=list)
    pf_t0: float = 0.0
    cache_keys: list[int] | None = None
    vision: PreparedVisionPrompt | None = None
    _seen_np: np.ndarray | None = None
    _seen_np_len: int = 0
    in_think: bool = False
    think_limit: int = 0
    think_used: int = 0
    think_close_id: int = -1
    think_forced_ids: list[int] = field(default_factory=list)
    spec_ema_acc: float = 1.5
    spec_ema_ms_tok: float = 0.0
    spec_steps: int = 0
    spec_m1_probe: int = 0

    @property
    def need_logits(self) -> bool:
        return (self.temperature > 1e-6) or (self.repetition_penalty != 1.0)

    def seen_for_sampler(self) -> list[int] | np.ndarray:
        """X2a: Lazily maintained int64 view of seen_ids when repetition_penalty != 1.0 (O(1) incremental sync)."""
        if self.repetition_penalty == 1.0:
            return self.seen_ids
        n = len(self.seen_ids)
        if self._seen_np is None or self._seen_np.size < n:
            cap = max(n + 64, 256, (self._seen_np.size * 2) if self._seen_np is not None else 0)
            new_arr = np.empty(cap, dtype=np.int64)
            if self._seen_np is not None and self._seen_np_len > 0:
                new_arr[:self._seen_np_len] = self._seen_np[:self._seen_np_len]
            self._seen_np = new_arr
        if self._seen_np_len < n:
            if self._seen_np_len == 0:
                self._seen_np[:n] = self.seen_ids
            else:
                for i in range(self._seen_np_len, n):
                    self._seen_np[i] = self.seen_ids[i]
            self._seen_np_len = n
        return self._seen_np[:n]


class Qwen4Scheduler:
    """Dedicated single-thread continuous-batching scheduler managing up to Q4_MAX_SLOTS=8 slots."""

    def __init__(
        self,
        model_dir: str,
        repo_root: str,
        max_seq: int = 8192,
        ple_cache_bytes: int | None = None,
        ple_storage: str = "ssd",
        ple_format: str = "auto",
        max_batch: int = Q4_MAX_SLOTS,
        moe_dec_mode: int = 0,
        lm_mode: int = 2,
        prefix_cache_bytes: int | None = None,
        spec_enable: bool = True,
        mspec_enable: bool = True,
        mtp_enable: bool = True,
        mtp_k: int = 3,
        mtp_min_margin: float = 1.2,
        chunk_prefill_size: int = 1024,
        default_think_budget: int = 0,
        dfly2_path: str | None = None,
        photon_adapter: str | None = None,
        photon_min_len: int = 8192,
        photon_dsa_budget: int = 2048,
        photon_hops: int = 1,
        kv_cache_dir: str | None = None,
        kv_cache_gb: float = 16.0,
    ):
        self.model_dir = model_dir
        self.repo_root = repo_root
        self.max_seq = int(max_seq)
        self.ple_cache_bytes = ple_cache_bytes
        self.ple_storage = ple_storage
        self.ple_format = ple_format
        self.prefix_cache_bytes = prefix_cache_bytes
        self.spec_enable = bool(spec_enable)
        self.mspec_enable = bool(mspec_enable) and bool(spec_enable)
        self._sam_ring = BoundedSAM(max_toks=131072) if os.environ.get("HTR_SAM_RING", "1").strip() != "0" else None
        self.mtp_enable = bool(mtp_enable)
        self.mtp_k = max(0, min(int(mtp_k), 7))
        self.mtp_min_margin = float(mtp_min_margin)
        # Nefon 9ab90f7 transfer: 4-bucket context AdaptiveSpecController (<2K, 2K..32K, 32K..128K, >=128K)
        self.adapt_spec_enable = os.environ.get('HTR_ADAPT_SPEC', '1').strip() != '0'
        self._calibrated_m1_ms: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.chunk_prefill_size = max(0, int(chunk_prefill_size))
        self.default_think_budget = int(default_think_budget)
        self.dfly2_path = (dfly2_path or '').strip() or None
        self.photon_adapter = (photon_adapter or '').strip() or None
        self.photon_min_len = int(photon_min_len)
        self.photon_dsa_budget = int(photon_dsa_budget)
        self.photon_hops = max(0, min(3, int(photon_hops)))
        self.kv_cache_dir = kv_cache_dir or None
        self.kv_cache_gb = float(kv_cache_gb)
        self._think_close_id: int = -1
        self._think_forced_short: list[int] = []
        self._think_forced_long: list[int] = []
        self.max_batch = max(1, min(int(max_batch), Q4_MAX_SLOTS))
        self.moe_dec_mode = int(moe_dec_mode)
        self.lm_mode = int(lm_mode)

        self.model: Qwen4NpuModel | None = None
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._stop = threading.Event()

        self._cv = threading.Condition()
        self._engine_lock = threading.Lock()  # Serialize CPU BF16 ViT between closed NPU epochs (prevents amdxdna TDR timeout)
        self._pending: deque[_GenRequest] = deque()
        self._prefilling: deque[_GenRequest] = deque()
        self._active: list[_GenRequest] = []
        self._free_slots: list[int] = list(range(self.max_batch - 1, -1, -1))

        self.completed_requests = 0
        self.chunked_prefill_chunks = 0
        self.batch_steps: dict[int, int] = {b: 0 for b in range(1, Q4_MAX_SLOTS + 1)}
        prev_stack = None
        try:
            prev_stack = threading.stack_size(64 * 1024 * 1024)
        except (ValueError, RuntimeError):
            pass
        try:
            self._thread = threading.Thread(target=self._worker_loop, name="qwen4-engine", daemon=True)
            self._thread.start()
        finally:
            if prev_stack is not None:
                try:
                    threading.stack_size(prev_stack)
                except (ValueError, RuntimeError):
                    pass

    def wait_ready(self) -> Qwen4NpuModel:
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error
        assert self.model is not None
        return self.model

    def submit(
        self,
        req_id: str,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        stop_seqs: list[str],
        seed: int | None,
        loop: asyncio.AbstractEventLoop,
        cache_keys: list[int] | None = None,
        vision: PreparedVisionPrompt | None = None,
        start_in_think: bool = False,
        think_budget: int | None = None,
    ) -> _GenRequest:
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        stops = [s for s in stop_seqs if s]
        mt = max(1, int(max_tokens))
        cfg_tb = self.default_think_budget if think_budget is None else int(think_budget)
        tb_lim = compute_think_budget_limit(bool(start_in_think), cfg_tb, mt)
        tb_close_id = -1
        tb_forced: list[int] = []
        if tb_lim > 0 and self.model is not None:
            if self._think_close_id < 0:
                c_ids = self.model.protocol.encode("</think>")
                self._think_close_id = int(c_ids[0]) if len(c_ids) == 1 else -1
                self._think_forced_short = [int(x) for x in self.model.protocol.encode(_THINK_CLOSE_SHORT)]
                self._think_forced_long = [int(x) for x in self.model.protocol.encode(_THINK_CLOSE_LONG)]
            tb_close_id = self._think_close_id
            tb_forced = list(self._think_forced_short if mt <= 256 else self._think_forced_long)
            if tb_close_id < 0 or not tb_forced:
                tb_lim = 0
        req = _GenRequest(
            req_id=req_id,
            prompt_ids=list(prompt_ids),
            max_tokens=mt,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            stop_seqs=stops,
            rng=rng,
            loop=loop,
            queue=asyncio.Queue(),
            seen_ids=list(prompt_ids),
            max_stop_len=max((len(s) for s in stops), default=0),
            cache_keys=list(cache_keys) if cache_keys is not None else None,
            vision=vision,
            in_think=bool(start_in_think and tb_lim > 0),
            think_limit=tb_lim,
            think_used=0,
            think_close_id=tb_close_id,
            think_forced_ids=tb_forced,
        )
        with self._cv:
            self._pending.append(req)
            self._cv.notify()
        return req

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._thread.join(timeout=15.0)

    def _emit(self, req: _GenRequest, kind: str, payload: Any) -> None:
        try:
            req.loop.call_soon_threadsafe(req.queue.put_nowait, (kind, payload))
        except RuntimeError:
            req.cancelled = True

    def _finish_req(self, req: _GenRequest, reason: str = "stop", error: str | None = None) -> None:
        if self._sam_ring is not None and error is None and req.emitted > 4:
            for _t in req.seen_ids[len(req.prompt_ids):]:
                self._sam_ring.extend(int(_t))
        slot = req.slot
        req.slot = -1
        if error is not None:
            self._emit(req, "error", error)
        else:
            self.completed_requests += 1
            raw_text = (
                self.model.protocol.decode(req.gen_ids, skip_special=False)
                if (self.model is not None and req.gen_ids)
                else req.prev_text
            )
            self._emit(req, "done", {
                "finish_reason": reason,
                "completion_tokens": req.emitted,
                "prefill_ms": round(req.prefill_ms, 2),
                "text": req.prev_text,
                "raw_text": raw_text,
            })
        if slot >= 0:
            # Wave 49: Zero-TTFT post-finish turn snapshot AFTER emitting "done" (0.0 ms added to finished req,
            # eliminates eviction-snapshot pause on next req's TTFT, and caches full Turn-1 reply for interleaved multi-turn!)
            if (
                error is None
                and req.emitted >= 16
                and self.model is not None
                and self.model.prefix_cache_max_bytes > 0
                and len(self.model._slot_tokens[slot]) >= 64
            ):
                self.model._put_prefix_snapshot(
                    slot, self.model._slot_last_am[slot], self.model._slot_last_lg[slot]
                )
            self._free_slots.append(slot)

    def _accept_tokens(self, req: _GenRequest, toks: list[int]) -> bool:
        """Wave 42B: O(1) incremental ByteLevel detokenization + batched spec token emit.
        Processes 1..8 tokens in a single bounded decode + stop_seqs scan + SSE delta frame.
        Returns True if req is still active, False if finished.
        """
        assert self.model is not None
        if req.cancelled:
            self._finish_req(req, "cancelled")
            return False

        stop_ids = self.model.protocol.stop_ids
        hit_eos = False
        hit_len = False
        added = 0
        for tok in toks:
            if tok in stop_ids:
                hit_eos = True
                break
            req.gen_ids.append(tok)
            req.seen_ids.append(tok)
            req.last_tok = tok
            req.emitted += 1
            added += 1
            if req.in_think:
                if tok == req.think_close_id:
                    req.in_think = False
                else:
                    req.think_used += 1
            if req.emitted >= req.max_tokens or len(req.seen_ids) >= self.max_seq - 1:
                hit_len = True
                break

        if added > 0 or (hit_eos and req.dec_anchor < len(req.gen_ids)):
            tail_text = self.model.protocol.decode(req.gen_ids[req.dec_anchor:], skip_special=False)
            hold_utf8 = (
                tail_text.endswith("\ufffd")
                and (len(req.gen_ids) - req.dec_anchor) < 6
                and not (hit_eos or hit_len)
            )
            if hold_utf8:
                cur_visible = req.dec_prefix + tail_text.rstrip("\ufffd")
            else:
                cur_visible = req.dec_prefix + tail_text
                req.dec_prefix = cur_visible
                req.dec_anchor = len(req.gen_ids)

            if req.stop_seqs:
                search_from = max(0, len(req.prev_text) - req.max_stop_len)
                best_pos = -1
                for s in req.stop_seqs:
                    idx = cur_visible.find(s, search_from)
                    if idx >= 0 and (best_pos < 0 or idx < best_pos):
                        best_pos = idx
                if best_pos >= 0:
                    cut = cur_visible[:best_pos]
                    delta = cut[len(req.prev_text):]
                    req.prev_text = cut
                    if delta:
                        self._emit(req, "delta", delta)
                    self._finish_req(req, "stop")
                    return False

            if len(cur_visible) > len(req.prev_text):
                delta = cur_visible[len(req.prev_text):]
                req.prev_text = cur_visible
                if delta:
                    self._emit(req, "delta", delta)

        if hit_eos:
            self._finish_req(req, "stop")
            return False
        if hit_len:
            self._finish_req(req, "length")
            return False
        if req.in_think and req.think_limit > 0 and req.think_used >= req.think_limit and req.think_forced_ids:
            return self._force_close_think(req)
        return True

    def _force_close_think(self, req: _GenRequest) -> bool:
        """Q4.3a: Cleanly inject </think> on an exact uncommitted token boundary and sample first answer token."""
        assert self.model is not None
        req.in_think = False
        forced = req.think_forced_ids
        rem = min(req.max_tokens - req.emitted, self.max_seq - 1 - len(req.seen_ids))
        if rem <= len(forced):
            return True
        feed = [int(req.last_tok)] + forced
        try:
            am, lg = self.model.forward(feed, slot_id=req.slot, return_logits=req.need_logits)
        except Exception as exc:
            self._finish_req(req, error=str(exc))
            return False
        post_tok = (
            sample_token(lg, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
            if (req.need_logits and lg is not None) else int(am)
        )
        return self._accept_tokens(req, forced + [post_tok])

    def _accept_token(self, req: _GenRequest, tok: int) -> bool:
        return self._accept_tokens(req, [tok])

    def _step_prefill_chunk(self) -> None:
        """Wave 42B / Spec Q8.0 (X4): Advance head of _prefilling by ONE <=chunk_prefill_size (default 1024-tok Layer-Outer) chunk so active streaming
        clients interleave decode steps instead of stalling behind multi-thousand-token arrivals.
        Automatically collapses to a single full Layer-Outer pass if _active becomes empty!
        """
        assert self.model is not None
        while self._prefilling:
            req = self._prefilling[0]
            if req.cancelled:
                self._prefilling.popleft()
                self._finish_req(req, "cancelled")
                continue
            try:
                n_tot = len(req.prompt_ids)
                while req.pf_splits and req.pf_splits[0] <= req.pf_pos:
                    req.pf_splits.pop(0)

                # If no active decode streams need latency protection, finish in 1 pass when <= idle_lim (2048);
                # otherwise yield every <=2048 tokens (~1.1s at peak prefill tok/s) so newly arriving requests never starve!
                ck = req.cache_keys
                photon_full = bool(self.model.photon_enabled and (n_tot - req.pf_pos) >= self.photon_min_len)
                idle_lim = max(self.chunk_prefill_size, 2048) if self.chunk_prefill_size > 0 else n_tot
                if not self._active and (photon_full or self.chunk_prefill_size <= 0 or (n_tot - req.pf_pos) <= idle_lim):
                    while req.pf_splits:
                        split_at = req.pf_splits.pop(0)
                        if split_at > req.pf_pos:
                            self.model.forward(
                                req.prompt_ids[req.pf_pos:split_at],
                                slot_id=req.slot, return_logits=False, compute_lm=False,
                                cache_keys=(ck[req.pf_pos:split_at] if ck is not None else None),
                            )
                            self.model._put_prefix_snapshot(req.slot, -1, None)
                            req.pf_pos = split_at
                    am, lg = self.model.forward(
                        req.prompt_ids[req.pf_pos:], slot_id=req.slot, return_logits=req.need_logits,
                        cache_keys=(ck[req.pf_pos:] if ck is not None else None),
                    )
                    if req.vision is not None:
                        self.model.clear_slot_vision_embeds(req.slot)
                    req.pf_pos = n_tot
                    req.prefill_ms = (time.perf_counter() - req.pf_t0) * 1000.0
                    self._prefilling.popleft()
                    tok = (
                        sample_token(lg, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                        if req.need_logits else am
                    )
                    sn_slot = req.slot
                    if self._accept_token(req, tok):
                        self._active.append(req)
                    if n_tot >= 32:
                        self.model._put_prefix_snapshot(sn_slot, am, lg if req.need_logits else None)
                    return

                chunk_lim = (idle_lim if not self._active else self.chunk_prefill_size) if self.chunk_prefill_size > 0 else n_tot
                end = min(req.pf_pos + chunk_lim, n_tot)
                if req.pf_splits and req.pf_splits[0] <= end:
                    split_at = req.pf_splits.pop(0)
                    self.model.forward(
                        req.prompt_ids[req.pf_pos:split_at],
                        slot_id=req.slot, return_logits=False, compute_lm=False,
                        cache_keys=(ck[req.pf_pos:split_at] if ck is not None else None),
                    )
                    self.model._put_prefix_snapshot(req.slot, -1, None)
                    req.pf_pos = split_at
                    self.chunked_prefill_chunks += 1
                    return
                if end < n_tot:
                    self.model.forward(
                        req.prompt_ids[req.pf_pos:end],
                        slot_id=req.slot, return_logits=False, compute_lm=False,
                        cache_keys=(ck[req.pf_pos:end] if ck is not None else None),
                    )
                    req.pf_pos = end
                    self.chunked_prefill_chunks += 1
                    return

                # Final chunk -> compute LM head, emit first SSE token, then deferred prefix snapshot!
                am, lg = self.model.forward(
                    req.prompt_ids[req.pf_pos:n_tot], slot_id=req.slot, return_logits=req.need_logits,
                    cache_keys=(ck[req.pf_pos:n_tot] if ck is not None else None),
                )
                if req.vision is not None:
                    self.model.clear_slot_vision_embeds(req.slot)
                req.pf_pos = n_tot
                self.chunked_prefill_chunks += 1
                req.prefill_ms = (time.perf_counter() - req.pf_t0) * 1000.0
                self._prefilling.popleft()
                tok = (
                    sample_token(lg, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                    if req.need_logits else am
                )
                sn_slot = req.slot
                if self._accept_token(req, tok):
                    self._active.append(req)
                if n_tot >= 32:
                    self.model._put_prefix_snapshot(sn_slot, am, lg if req.need_logits else None)
                return
            except Exception as exc:
                traceback.print_exc()
                self._prefilling.popleft()
                self._finish_req(req, error=f"{type(exc).__name__}: {str(exc)[:500]}")

    def _admit_pending(self) -> None:
        assert self.model is not None
        batch_reqs: list[_GenRequest] = []
        with self._cv:
            while self._pending and len(batch_reqs) < len(self._free_slots):
                cand = self._pending.popleft()
                if cand.cancelled:
                    self._finish_req(cand, "cancelled")
                    continue
                if len(cand.prompt_ids) >= self.max_seq - 1:
                    self._finish_req(cand, error=f"Prompt length {len(cand.prompt_ids)} exceeds max_seq={self.max_seq}")
                    continue
                batch_reqs.append(cand)
        if not batch_reqs:
            return

        # Idle single short arrival (<320 toks): full smart select_and_prefill (0 ms idle TTFT overhead!)
        # Wave 39A + 73C: defer post-prefill snapshot until AFTER emitting first SSE token;
        # long arrivals (>=320 toks) use the unified split + post-split pending re-drain path so
        # concurrent Shared-RAG peers arriving during prefix prefill coalesce into ONE prefill_batch wave!
        if len(batch_reqs) == 1 and not self._active and not self._prefilling and len(batch_reqs[0].prompt_ids) < 320 and batch_reqs[0].vision is None:
            req = batch_reqs[0]
            try:
                t0 = time.perf_counter()
                slot, am, lg, _saved = self.model.select_and_prefill(
                    self._free_slots, req.prompt_ids, return_logits=req.need_logits, defer_snapshot=True
                )
                self._free_slots.remove(slot)
                req.slot = slot
                req.prefill_ms = (time.perf_counter() - t0) * 1000.0
                tok = (
                    sample_token(lg, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                    if req.need_logits else am
                )
                if self._accept_token(req, tok):
                    self._active.append(req)
                self.model.flush_deferred_snapshot()
            except Exception as exc:
                traceback.print_exc()
                self._finish_req(req, error=f"{type(exc).__name__}: {str(exc)[:500]}")
            return

        # Wave 9 + 42B + 45B: Multi-arrival burst with Burst Shared-Prefix LCP Auto-Split & multi-wave packing!
        t_burst0 = time.perf_counter()
        # Wave 45B: Detect >=64-tok shared prefixes across concurrent burst peers (even inside RAG/user prompts!)
        # so cluster leader snapshots at exact LCP and peers hit prefix cache in ~0.7 ms instead of re-prefilling!
        burst_lcp_splits: dict[int, list[int]] = {}
        if len(batch_reqs) >= 2 and self.model.prefix_cache_max_bytes > 0:
            clusters: dict[tuple[int, ...], list[int]] = {}
            for bi, breq in enumerate(batch_reqs):
                ks = breq.cache_keys if breq.cache_keys is not None else breq.prompt_ids
                if len(ks) >= 64:
                    clusters.setdefault(tuple(ks[:64]), []).append(bi)
            for idxs in clusters.values():
                if len(idxs) < 2:
                    continue
                leader = idxs[0]
                p0 = batch_reqs[leader].cache_keys if batch_reqs[leader].cache_keys is not None else batch_reqs[leader].prompt_ids
                n0 = len(p0)
                lcps: set[int] = set()
                for peer_i in idxs[1:]:
                    pp = batch_reqs[peer_i].cache_keys if batch_reqs[peer_i].cache_keys is not None else batch_reqs[peer_i].prompt_ids
                    lim = min(n0, len(pp))
                    # Fast 64-tok stride probe + exact mismatch scan
                    k = 64
                    while k + 64 <= lim and p0[k:k + 64] == pp[k:k + 64]:
                        k += 64
                    while k < lim and p0[k] == pp[k]:
                        k += 1
                    if 64 <= k < n0:
                        lcps.add(k)
                if lcps:
                    burst_lcp_splits[leader] = sorted(lcps)

        ready_waves: list[list[tuple[_GenRequest, list[int], list[int] | None]]] = []
        ready_pack: list[tuple[_GenRequest, list[int], list[int] | None]] = []
        pack_tokens = 0
        long_reqs: list[tuple[_GenRequest, int, list[int]]] = []

        def _enqueue_pack(req_i: _GenRequest, delta_i: list[int], dkeys_i: list[int] | None) -> None:
            nonlocal ready_pack, pack_tokens
            if ready_pack and pack_tokens + len(delta_i) > 512:
                ready_waves.append(ready_pack)
                ready_pack = []
                pack_tokens = 0
            ready_pack.append((req_i, delta_i, dkeys_i))
            pack_tokens += len(delta_i)

        ran_split_prefill = False
        admit_queue: deque[tuple[int, _GenRequest]] = deque(enumerate(batch_reqs))
        next_bi = len(batch_reqs)
        while admit_queue:
            bi, req = admit_queue.popleft()
            try:
                slot, matched, exact_am, exact_lg = self.model.prepare_slot_prefix(
                    self._free_slots, req.prompt_ids, return_logits=req.need_logits, cache_keys=req.cache_keys
                )
                self._free_slots.remove(slot)
                req.slot = slot
                if matched == len(req.prompt_ids):
                    req.prefill_ms = (time.perf_counter() - t_burst0) * 1000.0
                    tok = (
                        sample_token(exact_lg, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                        if req.need_logits else exact_am
                    )
                    if self._accept_token(req, tok):
                        self._active.append(req)
                    continue
                if req.vision is not None:
                    self.model.set_slot_vision(
                        slot, req.vision.pos3d, req.vision.rope_delta,
                        req.vision.img_positions, req.vision.img_embeds,
                    )
                delta = req.prompt_ids[matched:]
                dkeys = req.cache_keys[matched:] if req.cache_keys is not None else None
                splits = self.model._find_boundary_splits(req.prompt_ids, matched)
                extra_lcps = burst_lcp_splits.get(bi)
                if extra_lcps:
                    # Merge exact burst LCP split points so subsequent peers in this burst get 100% cache hit!
                    merged = sorted(set(splits) | {c for c in extra_lcps if matched < c < len(req.prompt_ids)})
                    # Drop redundant boundary splits within 32 tokens of an exact burst LCP to avoid extra forward passes
                    splits = []
                    for c in merged:
                        if c in extra_lcps or all(abs(c - lc) >= 32 for lc in extra_lcps):
                            splits.append(c)
                # Wave 42B + Q3.2: Always chunk long arrivals (>512 when active, >2048 when idle) so newly arriving
                # requests never stall behind multi-thousand-token prefills (keep burst LCP split fast-path when peers share prefix)!
                photon_full = bool(self.model.photon_enabled and not (self._active or self._prefilling) and len(delta) >= self.photon_min_len)
                if photon_full and not extra_lcps:
                    # Keep the full prompt intact so PHOTON-DSA sees the closing question/intent in the tail!
                    splits = []
                idle_lim = max(self.chunk_prefill_size, 2048) if self.chunk_prefill_size > 0 else 0
                eff_lim = self.chunk_prefill_size if (self._active or self._prefilling) else idle_lim
                if not photon_full and eff_lim > 0 and len(delta) > eff_lim and not extra_lcps:
                    req.pf_pos = matched
                    req.pf_splits = splits
                    req.pf_t0 = time.perf_counter()
                    self._prefilling.append(req)
                    continue
                if splits:
                    # Wave 16C + 45B + 73C: Multi-boundary & exact burst-LCP snapshots (zero LM-head overhead)!
                    t0 = time.perf_counter()
                    cur_m = matched
                    ck = req.cache_keys
                    for split_at in splits:
                        if split_at > cur_m:
                            self.model.forward(
                                req.prompt_ids[cur_m:split_at], slot_id=req.slot, return_logits=False, compute_lm=False,
                                cache_keys=(ck[cur_m:split_at] if ck is not None else None),
                            )
                            self.model._put_prefix_snapshot(req.slot, -1, None)
                            cur_m = split_at
                            ran_split_prefill = True
                    rem_delta = req.prompt_ids[cur_m:]
                    rem_keys = ck[cur_m:] if ck is not None else None
                    if len(rem_delta) <= 512:
                        _enqueue_pack(req, rem_delta, rem_keys)
                    else:
                        am, lg = self.model.forward(
                            rem_delta, slot_id=req.slot, return_logits=req.need_logits, cache_keys=rem_keys
                        )
                        if req.vision is not None:
                            self.model.clear_slot_vision_embeds(req.slot)
                        req.prefill_ms = (time.perf_counter() - t0) * 1000.0
                        tok = (
                            sample_token(lg, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                            if req.need_logits else am
                        )
                        sn_slot = req.slot
                        if self._accept_token(req, tok):
                            self._active.append(req)
                        if len(req.prompt_ids) >= 32:
                            self.model._put_prefix_snapshot(sn_slot, am, lg if req.need_logits else None)
                elif len(delta) <= 512:
                    _enqueue_pack(req, delta, dkeys)
                else:
                    long_reqs.append((req, matched, splits))
            except Exception as exc:
                traceback.print_exc()
                self._finish_req(req, error=f"{type(exc).__name__}: {str(exc)[:500]}")

            # Wave 73C: After running a long prefix split+snapshot, re-drain any concurrent peers that
            # arrived during the prefix forward so they hit the fresh snapshot and join the SAME prefill_batch wave!
            if not admit_queue and ran_split_prefill and self._free_slots:
                ran_split_prefill = False
                with self._cv:
                    while self._pending and len(admit_queue) < len(self._free_slots):
                        cand = self._pending.popleft()
                        if cand.cancelled:
                            self._finish_req(cand, "cancelled")
                            continue
                        if len(cand.prompt_ids) >= self.max_seq - 1:
                            self._finish_req(cand, error=f"Prompt length {len(cand.prompt_ids)} exceeds max_seq={self.max_seq}")
                            continue
                        admit_queue.append((next_bi, cand))
                        next_bi += 1

        if ready_pack:
            ready_waves.append(ready_pack)

        # Execute packed variable-length prefill_batch waves (<=512 toks/wave) across all short burst requests!
        for wave in ready_waves:
            try:
                t0 = time.perf_counter()
                if len(wave) == 1:
                    req, d_toks, d_keys = wave[0]
                    am, lg = self.model.forward(
                        d_toks, slot_id=req.slot, return_logits=req.need_logits, cache_keys=d_keys
                    )
                    ams, lgs = [am], ([lg] if req.need_logits else None)
                else:
                    s_ids = [r.slot for r, _, _ in wave]
                    t_lists = [d for _, d, _ in wave]
                    k_lists = [k if k is not None else d for _, d, k in wave]
                    any_lg = any(r.need_logits for r, _, _ in wave)
                    ams, lgs = self.model.prefill_batch(s_ids, t_lists, return_logits=any_lg, key_lists=k_lists)
                for req, _, _ in wave:
                    if req.vision is not None:
                        self.model.clear_slot_vision_embeds(req.slot)
                pf_ms = (time.perf_counter() - t0) * 1000.0
                snap_todo: list[tuple[int, int, np.ndarray | None]] = []
                for idx, (req, d_toks, _) in enumerate(wave):
                    req.prefill_ms = pf_ms
                    lg_i = lgs[idx] if (lgs is not None and req.need_logits) else None
                    tok = (
                        sample_token(lg_i, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                        if req.need_logits else ams[idx]
                    )
                    if len(req.prompt_ids) >= 32 and len(d_toks) >= 64:
                        snap_todo.append((req.slot, ams[idx], lg_i))
                    if self._accept_token(req, tok):
                        self._active.append(req)
                # Wave 42B: Save deferred prefix snapshots AFTER emitting first SSE tokens (0 ms TTFT hit!)
                for sn_slot, sn_am, sn_lg in snap_todo:
                    if sn_slot >= 0 and len(self.model._slot_tokens[sn_slot]) >= 32:
                        self.model._put_prefix_snapshot(sn_slot, sn_am, sn_lg)
            except Exception as exc:
                traceback.print_exc()
                for req, _, _ in wave:
                    self._finish_req(req, error=f"{type(exc).__name__}: {str(exc)[:500]}")

        # Handle any overflow (>512 token) requests: first runs full Layer-Outer if idle, rest interleave!
        for req, matched, splits in long_reqs:
            try:
                already = len(self.model._slot_tokens[req.slot])
                rem_len = len(req.prompt_ids) - already
                photon_full = bool(self.model.photon_enabled and not (self._active or self._prefilling) and rem_len >= self.photon_min_len)
                idle_lim = max(self.chunk_prefill_size, 2048) if self.chunk_prefill_size > 0 else 0
                eff_lim = self.chunk_prefill_size if (self._active or self._prefilling) else idle_lim
                if not photon_full and eff_lim > 0 and rem_len > eff_lim:
                    req.pf_pos = already
                    req.pf_splits = splits
                    req.pf_t0 = time.perf_counter()
                    self._prefilling.append(req)
                    continue
                t0 = time.perf_counter()
                ck = req.cache_keys
                am, lg = self.model.forward(
                    req.prompt_ids[already:], slot_id=req.slot, return_logits=req.need_logits,
                    cache_keys=(ck[already:] if ck is not None else None),
                )
                if req.vision is not None:
                    self.model.clear_slot_vision_embeds(req.slot)
                req.prefill_ms = (time.perf_counter() - t0) * 1000.0
                tok = (
                    sample_token(lg, req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                    if req.need_logits else am
                )
                sn_slot = req.slot
                if self._accept_token(req, tok):
                    self._active.append(req)
                if len(req.prompt_ids) >= 32:
                    self.model._put_prefix_snapshot(sn_slot, am, lg if req.need_logits else None)
            except Exception as exc:
                self._finish_req(req, error=str(exc))

    def _step_active_batch(self) -> None:
        assert self.model is not None
        # Drop any cancelled requests before stepping
        still: list[_GenRequest] = []
        for req in self._active:
            if req.cancelled:
                self._finish_req(req, "cancelled")
            else:
                still.append(req)
        self._active = still
        if not self._active:
            return

        B = len(self._active)
        # Wave 7 + 12A + 36B: Lossless Stacked N-gram + Fused 1-Epoch Native MTP Speculative Decoding (greedy & sampled B=1)!
        if B == 1 and self.spec_enable:
            req = self._active[0]
            rem_toks = min(req.max_tokens - req.emitted, self.max_seq - 1 - len(req.seen_ids))
            if req.in_think and req.think_limit > 0:
                rem_toks = min(rem_toks, max(1, req.think_limit - req.think_used))
            if rem_toks >= 2:
                use_mtp = self.mtp_enable and (self.model.mtp_enabled or self.model.dfly2_enabled) and self.mtp_k > 0
                if req.ngram_idx is None:
                    req.ngram_idx = make_suffix_drafter(req.seen_ids, min_n=4 if use_mtp else 3, ring_sam=getattr(self, "_sam_ring", None))
                # Wave 44A: 4-gram >=3 draft threshold (+37 t/s on code editing/refactoring, 0 false hits on novel code!)
                ngram_d = req.ngram_idx.draft(
                    req.seen_ids,
                    stop_ids=self.model.protocol.stop_ids,
                    max_draft=min(Q4_MAX_VERIFY_M - 1, rem_toks - 1),
                    min_n=4 if use_mtp else 3,
                ) if rem_toks >= 3 else []
                emitted: list[int] | None = None
                try:
                    if len(ngram_d) >= (3 if use_mtp else 1):
                        if req.need_logits:
                            emitted, _acc = self.model.spec_step_sampled(
                                req.slot, req.last_tok, ngram_d,
                                temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                                repetition_penalty=req.repetition_penalty,
                                seen_tokens=req.seen_for_sampler(), rng=req.rng,
                                source="ngram",
                            )
                        else:
                            emitted, _acc = self.model.spec_step_greedy(
                                req.slot, req.last_tok, ngram_d, source="ngram"
                            )
                    elif use_mtp:
                        ctx_n = len(req.seen_ids)
                        ctx_bkt = 0 if ctx_n < 2048 else (1 if ctx_n < 32768 else (2 if ctx_n < 131072 else 3))
                        k_use = min(self.mtp_k, rem_toks - 1)
                        if self.adapt_spec_enable and req.spec_steps >= 4:
                            if req.spec_m1_probe > 0:
                                req.spec_m1_probe -= 1
                                k_use = 0
                            else:
                                m1_ref = self._calibrated_m1_ms[ctx_bkt]
                                if req.spec_ema_acc < 0.35 or (m1_ref > 0.0 and req.spec_ema_ms_tok > m1_ref * 1.06):
                                    if k_use > 2:
                                        k_use = max(2, k_use - 1)
                                    elif req.spec_ema_acc < 0.25 or (m1_ref > 0.0 and req.spec_ema_ms_tok > m1_ref * 1.12):
                                        req.spec_m1_probe = 12
                                        k_use = 0
                                elif req.spec_ema_acc < 0.85 and k_use > 3:
                                    k_use = 3
                        if k_use >= 1:
                            # Wave 70B: Hybrid Stacked N-gram + Native MTP Preset Padding!
                            preset_d = ngram_d[:k_use] if ngram_d else None
                            t_sp0 = time.perf_counter()
                            if req.need_logits:
                                res = self.model.mtp_spec_step_sampled(
                                    req.slot, req.last_tok, k=k_use, min_margin=self.mtp_min_margin,
                                    temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                                    repetition_penalty=req.repetition_penalty,
                                    seen_tokens=req.seen_for_sampler(), rng=req.rng,
                                    preset_draft=preset_d,
                                )
                            else:
                                res = self.model.mtp_spec_step_greedy(
                                    req.slot, req.last_tok, k=k_use, min_margin=self.mtp_min_margin,
                                    preset_draft=preset_d,
                                )
                            if res is not None:
                                emitted, _acc = res
                                sp_ms_tok = ((time.perf_counter() - t_sp0) * 1000.0) / max(1, len(emitted))
                                if req.spec_steps == 0:
                                    req.spec_ema_acc = float(_acc)
                                    req.spec_ema_ms_tok = sp_ms_tok
                                else:
                                    req.spec_ema_acc = 0.8 * req.spec_ema_acc + 0.2 * float(_acc)
                                    req.spec_ema_ms_tok = 0.8 * req.spec_ema_ms_tok + 0.2 * sp_ms_tok
                                req.spec_steps += 1
                    elif ngram_d:
                        if req.need_logits:
                            emitted, _acc = self.model.spec_step_sampled(
                                req.slot, req.last_tok, ngram_d,
                                temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                                repetition_penalty=req.repetition_penalty,
                                seen_tokens=req.seen_for_sampler(), rng=req.rng,
                                source="ngram",
                            )
                        else:
                            emitted, _acc = self.model.spec_step_greedy(
                                req.slot, req.last_tok, ngram_d, source="ngram"
                            )
                except Exception as exc:
                    self._finish_req(req, error=str(exc))
                    self._active.clear()
                    return
                if emitted is not None:
                    self.batch_steps[1] = self.batch_steps.get(1, 0) + 1
                    if not self._accept_tokens(req, emitted):
                        self._active.clear()
                    return

        slot_ids = [r.slot for r in self._active]
        tok_ids = [r.last_tok for r in self._active]
        any_need_logits = any(r.need_logits for r in self._active)

        # Concurrent Multi-Slot Speculative Decoding with Per-Slot Ragged M<=12 Water-Filling!
        if 2 <= B <= Q4_MAX_SLOTS and self.mspec_enable:
            rooms = [
                min(
                    r.max_tokens - r.emitted,
                    self.max_seq - 1 - len(r.seen_ids),
                    max(1, r.think_limit - r.think_used) if (r.in_think and r.think_limit > 0) else 10**9,
                )
                for r in self._active
            ]
            if max(rooms) >= 2:
                use_mtp = self.mtp_enable and self.model.mtp_enabled and self.mtp_k > 0
                # Per-slot asymmetric K_s cap within M<=12 water-filling budget (e.g. B=4 -> K_s<=6, sum(1+K_s)<=12!)
                k_lim_b = min(self.mtp_k, 5 if B == 2 else max(1, Q4_MAX_VERIFY_M - B)) if use_mtp else min(3 if B == 2 else 2, max(1, Q4_MAX_VERIFY_M - B))
                max_k_slots = [max(0, min(k_lim_b, rm - 1)) for rm in rooms]
                k_mspec = max(max_k_slots)
                mm_mspec = self.mtp_min_margin if (k_mspec >= 2 and use_mtp) else 0.0
                preset_rows: list[list[int]] = []
                can_mspec = (k_mspec >= 1)
                for req, mk_s in zip(self._active, max_k_slots):
                    if req.ngram_idx is None:
                        req.ngram_idx = make_suffix_drafter(req.seen_ids, min_n=4 if use_mtp else 3, ring_sam=getattr(self, "_sam_ring", None))
                    ng = req.ngram_idx.draft(
                        req.seen_ids,
                        stop_ids=self.model.protocol.stop_ids,
                        max_draft=mk_s,
                        min_n=4 if use_mtp else 3,
                    ) if mk_s >= 1 else []
                    row = list(ng[:k_mspec])
                    if len(row) < k_mspec:
                        if use_mtp:
                            row.extend([-1] * (k_mspec - len(row)))
                        else:
                            # Non-MTP n-gram only: cap this slot to its n-gram length!
                            max_k_slots[len(preset_rows)] = len(row)
                            row.extend([-1] * (k_mspec - len(row)))
                    preset_rows.append(row)
                if not use_mtp and max(max_k_slots) == 0:
                    can_mspec = False
                if can_mspec:
                    try:
                        mres = self.model.spec_step_multi_batch(
                            slot_ids=slot_ids,
                            last_toks=tok_ids,
                            preset_drafts=preset_rows,
                            need_logits_flags=[r.need_logits for r in self._active],
                            temperatures=[r.temperature for r in self._active],
                            top_ps=[r.top_p for r in self._active],
                            top_ks=[r.top_k for r in self._active],
                            repetition_penalties=[r.repetition_penalty for r in self._active],
                            seen_lists=[r.seen_for_sampler() for r in self._active],
                            rngs=[r.rng for r in self._active],
                            k_per_slot=k_mspec,
                            min_margin=mm_mspec,
                            max_k_per_slot=max_k_slots,
                        )
                    except Exception as exc:
                        for req in self._active:
                            self._finish_req(req, error=str(exc))
                        self._active.clear()
                        return
                    if mres is not None:
                        emitted_per_slot, _accs = mres
                        self.batch_steps[B] = self.batch_steps.get(B, 0) + 1
                        next_active: list[_GenRequest] = []
                        for idx, req in enumerate(self._active):
                            if self._accept_tokens(req, emitted_per_slot[idx]):
                                next_active.append(req)
                        self._active = next_active
                        return

        try:
            t_m1_0 = time.perf_counter() if (B == 1 and self.adapt_spec_enable) else 0.0
            ams, lgs = self.model.step_batch(slot_ids, tok_ids, return_logits=any_need_logits, reuse_buf=True)
            if B == 1 and self.adapt_spec_enable:
                m1_ms = (time.perf_counter() - t_m1_0) * 1000.0
                cn = len(self._active[0].seen_ids)
                cb = 0 if cn < 2048 else (1 if cn < 32768 else (2 if cn < 131072 else 3))
                prev = self._calibrated_m1_ms[cb]
                self._calibrated_m1_ms[cb] = m1_ms if prev <= 0.0 else (0.85 * prev + 0.15 * m1_ms)
            self.batch_steps[B] = self.batch_steps.get(B, 0) + 1
        except Exception as exc:
            for req in self._active:
                self._finish_req(req, error=str(exc))
            self._active.clear()
            return

        next_active: list[_GenRequest] = []
        for idx, req in enumerate(self._active):
            tok = (
                sample_token(lgs[idx], req.temperature, req.top_p, req.top_k, req.repetition_penalty, req.seen_for_sampler(), req.rng)
                if req.need_logits else ams[idx]
            )
            if self._accept_token(req, tok):
                next_active.append(req)
        self._active = next_active

    def _worker_loop(self) -> None:
        try:
            self.model = Qwen4NpuModel(
                model_dir=self.model_dir,
                repo_root=self.repo_root,
                max_seq=self.max_seq,
                ple_cache_bytes=self.ple_cache_bytes,
                ple_storage=self.ple_storage,
                ple_format=self.ple_format,
                moe_dec_mode=self.moe_dec_mode,
                lm_mode=self.lm_mode,
                prefix_cache_bytes=self.prefix_cache_bytes,
                enable_mtp=self.mtp_enable,
                dfly2_path=self.dfly2_path,
                photon_adapter=self.photon_adapter,
                photon_min_len=self.photon_min_len,
                photon_dsa_budget=self.photon_dsa_budget,
                photon_hops=self.photon_hops,
                kv_cache_dir=self.kv_cache_dir,
                kv_cache_gb=self.kv_cache_gb,
            )
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
            return
        self._ready.set()

        try:
            while not self._stop.is_set():
                if not self._active and not self._prefilling:
                    with self._cv:
                        if not self._pending and not self._stop.is_set():
                            self._cv.wait(timeout=0.5)
                    if self._stop.is_set():
                        break
                with self._engine_lock:
                    self._admit_pending()
                if self._prefilling:
                    with self._engine_lock:
                        self._step_prefill_chunk()
                if self._active:
                    with self._engine_lock:
                        self._step_active_batch()
        finally:
            if self.model is not None:
                self.model.close()
                self.model = None

    def stats(self) -> dict[str, Any]:
        base = self.model.get_stats() if self.model is not None else {}
        with self._cv:
            pending = len(self._pending)
        base.update({
            "max_batch": self.max_batch,
            "active_slots": len(self._active),
            "prefilling_slots": len(self._prefilling),
            "pending_requests": pending,
            "completed_requests": self.completed_requests,
            "chunk_prefill_size": self.chunk_prefill_size,
            "chunked_prefill_chunks": self.chunked_prefill_chunks,
            "batch_steps_histogram": {str(k): v for k, v in self.batch_steps.items() if v > 0},
            "continuous_batching": True,
            "photon_enabled": bool(self.model is not None and self.model.photon_enabled),
        })
        return base


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL_ID
    messages: list[dict[str, Any]]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = 1.0
    top_p: float | None = 0.95
    top_k: int | None = 20
    repetition_penalty: float | None = 1.0
    stop: str | list[str] | None = None
    stream: bool | None = False
    seed: int | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    think_budget: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = MODEL_ID
    prompt: str
    max_tokens: int | None = 256
    temperature: float | None = 0.7
    top_p: float | None = 0.95
    top_k: int | None = 20
    repetition_penalty: float | None = 1.0
    stop: str | list[str] | None = None
    stream: bool | None = False
    seed: int | None = None


def _norm_stop(stop: str | list[str] | None) -> list[str]:
    if not stop:
        return []
    return [stop] if isinstance(stop, str) else [str(s) for s in stop if s]



class _QwenToolCallStreamer:
    """Incremental XML->JSON streaming parser for Qwen4 <tool_call><function=...> blocks.

    Streams string-typed parameters (e.g. write.content, edit.new_text) live token-by-token
    as valid JSON string deltas while holding back only the <=12-char tag-prefix lookahead
    and a single trailing newline before </parameter>. Non-string parameters are coerced
    upon </parameter>, and JSON-style <tool_call>{...}</tool_call> blocks fall back cleanly
    to protocol.parse_assistant_output() in finish().
    """

    _FN_RE = re.compile(r"<function=([^>\r\n]+)>")
    _PARAM_RE = re.compile(r"<parameter=([^>\r\n]+)>")
    _CLOSE_PARAM_TAGS = ("</parameter>", "</function>", "</tool_call>")

    def __init__(self, tools: list[dict[str, Any]] | None = None) -> None:
        self.param_types: dict[str, dict[str, str]] = {}
        if tools:
            for t in tools:
                fn = t.get("function", t) if isinstance(t, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    fname = str(fn["name"])
                    props = (fn.get("parameters") or {}).get("properties") or {}
                    self.param_types[fname] = {
                        str(k): str(v.get("type", ""))
                        for k, v in props.items()
                        if isinstance(v, dict)
                    }
        self.state = "IDLE"  # IDLE | IN_FN | IN_STR_PARAM | IN_VAL_PARAM
        self.buf = ""
        self.next_idx = 0
        self.cur_idx = -1
        self.cur_fn = ""
        self.cur_param = ""
        self.first_param = True
        self.str_leading_nl = False
        self.str_pending_nl = False
        self.val_buf = ""

    @staticmethod
    def _safe_split(text: str, markers: tuple[str, ...]) -> tuple[str, str]:
        hold = 0
        for m in markers:
            max_k = min(len(text), len(m) - 1)
            for k in range(max_k, 0, -1):
                if text.endswith(m[:k]) and k > hold:
                    hold = k
                    break
        if hold:
            return text[:-hold], text[-hold:]
        return text, ""

    def _coerce_val(self, fn_name: str, p_name: str, raw_v: str) -> Any:
        v_s = raw_v
        if v_s.startswith("\n"):
            v_s = v_s[1:]
        if v_s.endswith("\n"):
            v_s = v_s[:-1]
        expected = self.param_types.get(fn_name, {}).get(p_name, "")
        if expected == "string":
            return v_s
        st = v_s.strip()
        if expected in ("integer", "number", "boolean", "array", "object") or (
            st and (st[0] in "{[" or st in ("true", "false", "null"))
        ):
            try:
                return json.loads(st)
            except Exception:
                pass
        if not expected and st:
            if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", st):
                try:
                    return json.loads(st)
                except Exception:
                    pass
        return v_s

    def _emit_arg(self, arg_delta: str) -> dict[str, Any]:
        return {
            "tool_calls": [
                {"index": self.cur_idx, "function": {"arguments": arg_delta}}
            ]
        }

    def feed(self, text: str) -> list[dict[str, Any]]:
        if not text:
            return []
        self.buf += text
        out: list[dict[str, Any]] = []
        while self.buf:
            if self.state == "IDLE":
                m = self._FN_RE.search(self.buf)
                if not m:
                    # Keep only a tail that could start "<function=..."
                    pos = self.buf.rfind("<")
                    if pos >= 0:
                        self.buf = self.buf[pos:]
                    else:
                        self.buf = ""
                    break
                self.cur_fn = m.group(1).strip()
                self.cur_idx = self.next_idx
                self.next_idx += 1
                self.first_param = True
                self.buf = self.buf[m.end():]
                self.state = "IN_FN"
                out.append(
                    {
                        "tool_calls": [
                            {
                                "index": self.cur_idx,
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": self.cur_fn, "arguments": "{"},
                            }
                        ]
                    }
                )
            elif self.state == "IN_FN":
                pm = self._PARAM_RE.search(self.buf)
                cf = self.buf.find("</function>")
                ct = self.buf.find("</tool_call>")
                close_pos = -1
                close_len = 0
                for pos, ln in ((cf, len("</function>")), (ct, len("</tool_call>"))):
                    if pos >= 0 and (close_pos < 0 or pos < close_pos):
                        close_pos = pos
                        close_len = ln
                if close_pos >= 0 and (pm is None or close_pos < pm.start()):
                    out.append(self._emit_arg("}"))
                    self.buf = self.buf[close_pos + close_len:]
                    self.state = "IDLE"
                    continue
                if pm is not None:
                    self.cur_param = pm.group(1).strip()
                    expected = self.param_types.get(self.cur_fn, {}).get(self.cur_param, "")
                    prefix = ("" if self.first_param else ",") + json.dumps(self.cur_param, ensure_ascii=False) + ":"
                    self.first_param = False
                    self.buf = self.buf[pm.end():]
                    if expected == "string":
                        out.append(self._emit_arg(prefix + '"'))
                        self.str_leading_nl = True
                        self.str_pending_nl = False
                        self.state = "IN_STR_PARAM"
                    else:
                        out.append(self._emit_arg(prefix))
                        self.val_buf = ""
                        self.state = "IN_VAL_PARAM"
                    continue
                # Need more chars to finish <parameter=...> or </function>
                pos = self.buf.rfind("<")
                if pos >= 0:
                    self.buf = self.buf[pos:]
                else:
                    self.buf = ""
                break
            elif self.state == "IN_STR_PARAM":
                if self.str_leading_nl:
                    self.str_leading_nl = False
                    if self.buf.startswith("\n"):
                        self.buf = self.buf[1:]
                        if not self.buf:
                            break
                close_pos = -1
                close_tag = ""
                for tag in self._CLOSE_PARAM_TAGS:
                    pos = self.buf.find(tag)
                    if pos >= 0 and (close_pos < 0 or pos < close_pos):
                        close_pos = pos
                        close_tag = tag
                if close_pos >= 0:
                    chunk = self.buf[:close_pos]
                    self.buf = self.buf[close_pos + len(close_tag):]
                    if chunk:
                        if self.str_pending_nl:
                            chunk = "\n" + chunk
                            self.str_pending_nl = False
                        if chunk.endswith("\n"):
                            chunk = chunk[:-1]
                    else:
                        # Single trailing newline right before </parameter> is stripped
                        self.str_pending_nl = False
                    escaped = json.dumps(chunk, ensure_ascii=False)[1:-1] if chunk else ""
                    if close_tag == "</parameter>":
                        out.append(self._emit_arg(escaped + '"'))
                        self.state = "IN_FN"
                    else:
                        out.append(self._emit_arg(escaped + '"}'))
                        self.state = "IDLE"
                    continue
                emit, self.buf = self._safe_split(self.buf, self._CLOSE_PARAM_TAGS)
                if not emit:
                    break
                if self.str_pending_nl:
                    emit = "\n" + emit
                    self.str_pending_nl = False
                if emit.endswith("\n"):
                    emit = emit[:-1]
                    self.str_pending_nl = True
                if emit:
                    out.append(self._emit_arg(json.dumps(emit, ensure_ascii=False)[1:-1]))
                break
            elif self.state == "IN_VAL_PARAM":
                close_pos = -1
                close_tag = ""
                for tag in self._CLOSE_PARAM_TAGS:
                    pos = self.buf.find(tag)
                    if pos >= 0 and (close_pos < 0 or pos < close_pos):
                        close_pos = pos
                        close_tag = tag
                if close_pos >= 0:
                    self.val_buf += self.buf[:close_pos]
                    self.buf = self.buf[close_pos + len(close_tag):]
                    val = self._coerce_val(self.cur_fn, self.cur_param, self.val_buf)
                    self.val_buf = ""
                    encoded = json.dumps(val, ensure_ascii=False)
                    if close_tag == "</parameter>":
                        out.append(self._emit_arg(encoded))
                        self.state = "IN_FN"
                    else:
                        out.append(self._emit_arg(encoded + "}"))
                        self.state = "IDLE"
                    continue
                emit, self.buf = self._safe_split(self.buf, self._CLOSE_PARAM_TAGS)
                if emit:
                    self.val_buf += emit
                break
        return out

    def finish(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if self.state == "IN_STR_PARAM":
            rem = self.buf
            self.buf = ""
            if self.str_leading_nl and rem.startswith("\n"):
                rem = rem[1:]
            if self.str_pending_nl:
                rem = "\n" + rem
                self.str_pending_nl = False
            escaped = json.dumps(rem, ensure_ascii=False)[1:-1] if rem else ""
            out.append(self._emit_arg(escaped + '"}'))
            self.state = "IDLE"
        elif self.state == "IN_VAL_PARAM":
            self.val_buf += self.buf
            self.buf = ""
            val = self._coerce_val(self.cur_fn, self.cur_param, self.val_buf)
            self.val_buf = ""
            out.append(self._emit_arg(json.dumps(val, ensure_ascii=False) + "}"))
            self.state = "IDLE"
        elif self.state == "IN_FN":
            out.append(self._emit_arg("}"))
            self.state = "IDLE"
        return out

def create_app(args: argparse.Namespace) -> FastAPI:
    sched_box: dict[str, Qwen4Scheduler | None] = {"sched": None}
    vis_path = Path(args.vision_weights) if getattr(args, "vision_weights", None) else Qwen4VisionEncoder.find_weights(Path(args.model_dir))
    vision_enc: Qwen4VisionEncoder | None = (
        Qwen4VisionEncoder(
            vis_path,
            min_pixels=int(getattr(args, "vision_min_pixels", DEFAULT_MIN_PIXELS)),
            max_pixels=int(getattr(args, "vision_max_pixels", DEFAULT_MAX_PIXELS)),
        )
        if (vis_path is not None and vis_path.is_file() and not getattr(args, "no_vision", False))
        else None
    )
    vis_lru: OrderedDict[str, tuple[np.ndarray, tuple[int, int, int]]] = OrderedDict()
    vis_lru_lock = threading.Lock()

    def _encode_images_cached(raw_imgs: list[tuple[Any, str]]) -> list[tuple[np.ndarray, tuple[int, int, int], str]]:
        assert vision_enc is not None
        encoded: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
        for img, sha in raw_imgs:
            with vis_lru_lock:
                hit = vis_lru.get(sha)
                if hit is not None:
                    vis_lru.move_to_end(sha)
            if hit is not None:
                emb, thw = hit
            else:
                sched_cur = sched_box.get("sched")
                if sched_cur is not None:
                    with sched_cur._engine_lock:
                        emb, thw = vision_enc.encode_image(img)
                else:
                    emb, thw = vision_enc.encode_image(img)
                with vis_lru_lock:
                    vis_lru[sha] = (emb, thw)
                    while len(vis_lru) > 32:
                        vis_lru.popitem(last=False)
            encoded.append((emb, thw, sha))
        return encoded

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        sched = Qwen4Scheduler(
            model_dir=args.model_dir,
            repo_root=args.repo_root,
            max_seq=args.max_seq,
            ple_cache_bytes=args.ple_cache_mb * 1024 * 1024,
            ple_storage=args.ple_storage,
            ple_format=args.ple_format,
            max_batch=args.max_batch,
            moe_dec_mode=args.moe_dec_mode,
            lm_mode=args.lm_mode,
            prefix_cache_bytes=args.prefix_cache_mb * 1024 * 1024,
            spec_enable=not args.no_spec,
            mspec_enable=(not args.no_spec) and (not args.no_mspec),
            mtp_enable=(not args.no_spec) and (not args.no_mtp),
            mtp_k=args.mtp_k,
            mtp_min_margin=args.mtp_min_margin,
            chunk_prefill_size=args.chunk_prefill_size,
            default_think_budget=int(getattr(args, "think_budget", 0)),
            dfly2_path=(getattr(args, "dfly2_path", "") or None),
            photon_adapter=(getattr(args, "photon_adapter", "") or None),
            photon_min_len=int(getattr(args, "photon_min_len", 8192)),
            photon_dsa_budget=int(getattr(args, "photon_dsa_budget", 2048)),
            photon_hops=int(getattr(args, "photon_hops", 1)),
            kv_cache_dir=(getattr(args, "kv_cache_dir", "") or None),
            kv_cache_gb=float(getattr(args, "kv_cache_gb", 16.0)),
        )
        await asyncio.to_thread(sched.wait_ready)
        if vision_enc is not None and getattr(args, "preload_vision", False):
            await asyncio.to_thread(vision_enc.ensure_loaded)
        sched_box["sched"] = sched
        yield
        sched.stop()
        sched_box["sched"] = None

    app = FastAPI(title="HTR-XDNA Qwen4-35B-A3B Continuous-Batching NPU Server", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/health")
    def health():
        s = sched_box["sched"]
        return {
            "status": "ok" if s is not None else "starting",
            "model": MODEL_ID,
            "ready": s is not None,
            "max_batch": args.max_batch,
            "continuous_batching": True,
            "vision": vision_enc is not None,
            "vision_loaded": bool(vision_enc and vision_enc._loaded),
        }

    @app.get("/v1/models")
    def list_models():
        mods = ["text", "image"] if vision_enc is not None else ["text"]
        return {
            "object": "list",
            "data": [{
                "id": m,
                "object": "model",
                "owned_by": "hawgauto-xdna",
                "max_model_len": args.max_seq,
                "continuous_batching": True,
                "max_batch": args.max_batch,
                "vision": vision_enc is not None,
                "architecture": {"input_modalities": mods, "output_modalities": ["text"]},
            } for m in MODEL_ALIASES],
        }

    @app.get("/v1/stats")
    def stats():
        s = sched_box["sched"]
        assert s is not None
        st = s.stats()
        st["vision_available"] = vision_enc is not None
        st["vision_loaded"] = bool(vision_enc and vision_enc._loaded)
        return st

    @app.get("/metrics")
    async def metrics():
        s = sched_box["sched"]
        if s is None or s.model is None:
            return PlainTextResponse("", media_type="text/plain; version=0.0.4")
        st = s.get_stats()
        lines = [
            "# HELP htr_xdna_decode_tokens_total Cumulative decoded tokens.",
            "# TYPE htr_xdna_decode_tokens_total counter",
            f"htr_xdna_decode_tokens_total {int(st.get('total_decode_tokens', 0))}",
            "# HELP htr_xdna_prefill_tokens_total Cumulative prefilled tokens.",
            "# TYPE htr_xdna_prefill_tokens_total counter",
            f"htr_xdna_prefill_tokens_total {int(st.get('total_prefill_tokens', 0))}",
            "# HELP htr_xdna_active_slots Currently active decode slots.",
            "# TYPE htr_xdna_active_slots gauge",
            f"htr_xdna_active_slots {int(st.get('active_slots', 0))}",
            "# HELP htr_xdna_mtp_accept_rate Cumulative MTP speculative acceptance rate.",
            "# TYPE htr_xdna_mtp_accept_rate gauge",
            f"htr_xdna_mtp_accept_rate {float(st.get('mtp_accept_rate', 0.0)):.6f}",
            "# HELP htr_xdna_prefix_hit_rate Cumulative prefix cache hit rate.",
            "# TYPE htr_xdna_prefix_hit_rate gauge",
            f"htr_xdna_prefix_hit_rate {float(st.get('prefix_hit_rate', 0.0)):.6f}",
            "",
        ]
        return PlainTextResponse("\n".join(lines), media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, raw_request: Request):
        s = sched_box["sched"]
        assert s is not None and s.model is not None
        ctk = req.chat_template_kwargs or {}
        eff = req.reasoning_effort or ctk.get("reasoning_effort") or getattr(args, "reasoning_effort", None)
        if req.enable_thinking is not None:
            et: bool | None = bool(req.enable_thinking)
        elif "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
            et = bool(ctk["enable_thinking"])
        elif eff is not None:
            et = (eff != "off")
        else:
            et = True if getattr(args, "default_thinking", False) else False
        rendered, base_prompt_ids = s.model.protocol.render_prompt(
            req.messages, tools=req.tools, enable_thinking=et, reasoning_effort=eff
        )
        raw_imgs = extract_images_from_messages(req.messages)
        vision_prep: PreparedVisionPrompt | None = None
        cache_keys: list[int] | None = None
        prompt_ids = base_prompt_ids
        if raw_imgs:
            if vision_enc is None:
                return JSONResponse(
                    {
                        "error": {
                            "message": "Image input received, but vision_bf16.safetensors was not found in model_dir (or --no-vision was set).",
                            "type": "invalid_request_error",
                        }
                    },
                    status_code=400,
                )
            encoded_imgs = await asyncio.to_thread(_encode_images_cached, raw_imgs)
            vision_prep = build_vision_prompt(base_prompt_ids, encoded_imgs)
            prompt_ids = vision_prep.token_ids
            cache_keys = vision_prep.cache_keys
        thinking_prefilled = rendered.endswith("<think>")
        req_max = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
        if req_max is None or int(req_max) <= 0:
            max_toks = max(1, min(16384, s.max_seq - len(prompt_ids) - 1))
        else:
            max_toks = int(req_max)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        gen = s.submit(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=max_toks,
            temperature=float(req.temperature if req.temperature is not None else 1.0),
            top_p=float(req.top_p if req.top_p is not None else 0.95),
            top_k=int(req.top_k if req.top_k is not None else 20),
            repetition_penalty=float(req.repetition_penalty if req.repetition_penalty is not None else 1.0),
            stop_seqs=_norm_stop(req.stop),
            seed=req.seed,
            loop=loop,
            cache_keys=cache_keys,
            vision=vision_prep,
            start_in_think=thinking_prefilled,
            think_budget=req.think_budget,
        )

        if not req.stream:
            while True:
                kind, payload = await gen.queue.get()
                if kind == "error":
                    return JSONResponse({"error": {"message": str(payload), "type": "server_error"}}, status_code=400)
                if kind == "done":
                    content, reasoning, tool_calls = s.model.protocol.parse_assistant_output(
                        payload.get("raw_text", payload["text"]),
                        thinking_prefilled=thinking_prefilled,
                        tools=req.tools,
                    )
                    msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if reasoning is not None:
                        msg["reasoning_content"] = reasoning
                    fin_reason = payload["finish_reason"]
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                        if not content:
                            msg["content"] = None
                        if fin_reason == "stop":
                            fin_reason = "tool_calls"
                    return JSONResponse({
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": req.model or MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": fin_reason,
                        }],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": payload["completion_tokens"],
                            "total_tokens": len(prompt_ids) + payload["completion_tokens"],
                        },
                    })

        async def _sse():
            in_think = bool(thinking_prefilled)
            in_tool = False
            buf = ""
            saw_open_think = bool(thinking_prefilled)

            def _mk_chunk(delta_obj: dict[str, Any], fin_reason: str | None = None, usage: dict[str, Any] | None = None) -> str:
                obj: dict[str, Any] = {
                    "id": req_id, "object": "chat.completion.chunk",
                    "created": created, "model": req.model or MODEL_ID,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": fin_reason}],
                }
                if usage is not None:
                    obj["usage"] = usage
                return f"data: {json.dumps(obj)}\n\n"

            def _safe_split(text: str, markers: tuple[str, ...]) -> tuple[str, str]:
                # Hold back the shortest suffix that could be a prefix of any marker
                hold = 0
                for m in markers:
                    max_k = min(len(text), len(m) - 1)
                    for k in range(max_k, 0, -1):
                        if text.endswith(m[:k]) and k > hold:
                            hold = k
                            break
                if hold:
                    return text[:-hold], text[-hold:]
                return text, ""

            strip_post_think_nl = False
            tool_streamer = _QwenToolCallStreamer(req.tools)
            declared_tool_names: set[str] = set()
            if req.tools:
                for _t in req.tools:
                    _fn = _t.get("function", _t) if isinstance(_t, dict) else None
                    if isinstance(_fn, dict) and _fn.get("name"):
                        declared_tool_names.add(str(_fn["name"]))
            bare_fn_markers = tuple(f"<function={n}>" for n in declared_tool_names)

            def _find_tool_start(text: str) -> int:
                idx = text.find("<tool_call>")
                for m in bare_fn_markers:
                    pos = text.find(m)
                    if pos >= 0 and (idx < 0 or pos < idx):
                        idx = pos
                return idx

            try:
                while True:
                    if await raw_request.is_disconnected():
                        gen.cancelled = True
                        break
                    kind, payload = await gen.queue.get()
                    if kind == "delta":
                        if in_tool:
                            clean_p = payload.replace("<|im_end|>", "").replace("<|endoftext|>", "").replace("<|im_start|>", "")
                            for tc_delta in tool_streamer.feed(clean_p):
                                yield _mk_chunk(tc_delta)
                            continue
                        buf = (buf + payload).replace("<|im_end|>", "").replace("<|endoftext|>", "").replace("<|im_start|>", "")
                        while buf:
                            if in_think:
                                if not saw_open_think and buf.lstrip().startswith("<think>"):
                                    buf = buf.lstrip()[len("<think>"):]
                                    saw_open_think = True
                                end_t = buf.find("</think>")
                                tc_pos = _find_tool_start(buf) if req.tools else buf.find("<tool_call>")
                                if end_t >= 0 and (tc_pos < 0 or end_t < tc_pos):
                                    before = buf[:end_t]
                                    after = buf[end_t + len("</think>"):]
                                    if before:
                                        yield _mk_chunk({"reasoning_content": before})
                                    in_think = False
                                    strip_post_think_nl = True
                                    buf = after.lstrip("\r\n")
                                    if buf:
                                        strip_post_think_nl = False
                                    continue
                                if tc_pos >= 0:
                                    before = buf[:tc_pos]
                                    if before:
                                        yield _mk_chunk({"reasoning_content": before})
                                    in_think = False
                                    in_tool = True
                                    for tc_delta in tool_streamer.feed(buf[tc_pos:]):
                                        yield _mk_chunk(tc_delta)
                                    buf = ""
                                    break
                                t_markers = ("</think>", "<tool_call>", "<|im_end|>", "<|endoftext|>", "<|im_start|>") + bare_fn_markers
                                emit, buf = _safe_split(buf, t_markers)
                                if emit:
                                    yield _mk_chunk({"reasoning_content": emit})
                                break
                            else:
                                if strip_post_think_nl:
                                    buf = buf.lstrip("\r\n")
                                    if not buf:
                                        break
                                    strip_post_think_nl = False
                                tc_pos = _find_tool_start(buf) if req.tools else buf.find("<tool_call>")
                                if tc_pos >= 0:
                                    before = buf[:tc_pos]
                                    if before:
                                        yield _mk_chunk({"content": before})
                                    in_tool = True
                                    for tc_delta in tool_streamer.feed(buf[tc_pos:]):
                                        yield _mk_chunk(tc_delta)
                                    buf = ""
                                    break
                                if not saw_open_think and "<think>" in buf:
                                    before, after = buf.split("<think>", 1)
                                    if before:
                                        yield _mk_chunk({"content": before})
                                    in_think = True
                                    saw_open_think = True
                                    buf = after
                                    continue
                                base_m = ("<tool_call>", "<|im_end|>", "<|endoftext|>", "<|im_start|>")
                                markers = (base_m + bare_fn_markers) if req.tools else (base_m + ("<think>",))
                                emit, buf = _safe_split(buf, markers)
                                if emit:
                                    yield _mk_chunk({"content": emit})
                                break
                    elif kind == "done":
                        fin_reason = payload["finish_reason"]
                        # Flush any held-back non-tool buffer
                        if buf and not in_tool:
                            clean_tail = buf.replace("<|im_end|>", "").replace("<|endoftext|>", "").replace("<|im_start|>", "")
                            if clean_tail:
                                yield _mk_chunk({"reasoning_content": clean_tail} if in_think else {"content": clean_tail})
                            buf = ""
                        raw_text = payload.get("raw_text", payload["text"])
                        if in_tool:
                            for tc_delta in tool_streamer.finish():
                                yield _mk_chunk(tc_delta)
                        if tool_streamer.next_idx > 0:
                            if fin_reason == "stop":
                                fin_reason = "tool_calls"
                        elif in_tool or (req.tools and ("<tool_call>" in raw_text or "<function=" in raw_text)):
                            _, _, tool_calls = s.model.protocol.parse_assistant_output(
                                raw_text,
                                thinking_prefilled=thinking_prefilled,
                                tools=req.tools,
                            )
                            if tool_calls:
                                tc_deltas = [
                                    {"index": idx, "id": tc["id"], "type": "function", "function": tc["function"]}
                                    for idx, tc in enumerate(tool_calls)
                                ]
                                yield _mk_chunk({"tool_calls": tc_deltas})
                                if fin_reason == "stop":
                                    fin_reason = "tool_calls"
                        yield _mk_chunk(
                            {},
                            fin_reason=fin_reason,
                            usage={
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": payload["completion_tokens"],
                                "total_tokens": len(prompt_ids) + payload["completion_tokens"],
                            },
                        )
                        yield "data: [DONE]\n\n"
                        break
                    elif kind == "error":
                        yield f"data: {json.dumps({'error': str(payload)})}\n\n"
                        break
            finally:
                gen.cancelled = True

        return StreamingResponse(_sse(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, raw_request: Request):
        s = sched_box["sched"]
        assert s is not None and s.model is not None
        prompt_ids = s.model.protocol.encode(req.prompt)
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        gen = s.submit(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=int(req.max_tokens or 256),
            temperature=float(req.temperature if req.temperature is not None else 0.7),
            top_p=float(req.top_p if req.top_p is not None else 0.95),
            top_k=int(req.top_k if req.top_k is not None else 20),
            repetition_penalty=float(req.repetition_penalty if req.repetition_penalty is not None else 1.0),
            stop_seqs=_norm_stop(req.stop),
            seed=req.seed,
            loop=loop,
        )

        if not req.stream:
            while True:
                kind, payload = await gen.queue.get()
                if kind == "error":
                    return JSONResponse({"error": {"message": str(payload), "type": "server_error"}}, status_code=400)
                if kind == "done":
                    return JSONResponse({
                        "id": req_id, "object": "text_completion", "created": created,
                        "model": req.model or MODEL_ID,
                        "choices": [{"text": payload["text"], "index": 0, "finish_reason": payload["finish_reason"]}],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": payload["completion_tokens"],
                            "total_tokens": len(prompt_ids) + payload["completion_tokens"],
                        },
                    })

        async def _sse():
            try:
                while True:
                    if await raw_request.is_disconnected():
                        gen.cancelled = True
                        break
                    kind, payload = await gen.queue.get()
                    if kind == "delta":
                        chunk = {
                            "id": req_id, "object": "text_completion",
                            "created": created, "model": req.model or MODEL_ID,
                            "choices": [{"text": payload, "index": 0, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif kind == "done":
                        fin = {
                            "id": req_id, "object": "text_completion",
                            "created": created, "model": req.model or MODEL_ID,
                            "choices": [{"text": "", "index": 0, "finish_reason": payload["finish_reason"]}],
                        }
                        yield f"data: {json.dumps(fin)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
                    elif kind == "error":
                        yield f"data: {json.dumps({'error': str(payload)})}\n\n"
                        break
            finally:
                gen.cancelled = True

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8102)
    ap.add_argument("--model-dir", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Qwen4-35B-A3B-HTR-SO4"))
    ap.add_argument("--repo-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--max-batch", type=int, default=Q4_MAX_SLOTS)
    ap.add_argument("--ple-cache-mb", type=int, default=2048, help="Hot-row LRU cache for SSD PLE (MiB, 0 disables; ignored for --ple-storage ram)")
    ap.add_argument("--ple-storage", choices=["ssd", "ram"], default="ssd", help="Keep PLE on NVMe SSD (default) or load into UMA RAM")
    ap.add_argument("--ple-format", choices=["auto", "lm4", "fp8g", "bf16"], default="auto", help="PLE table format (auto prefers 4-bit lm4)")
    ap.add_argument("--prefix-cache-mb", type=int, default=3072)
    ap.add_argument("--kv-cache-dir", type=str, default=os.environ.get("HTR_Q4_KV_CACHE_DIR", ""), help="Optional NVMe Tier-2 persistent prefix snapshot cache directory (.q4snap)")
    ap.add_argument("--kv-cache-gb", type=float, default=float(os.environ.get("HTR_Q4_KV_CACHE_GB", "16.0")), help="Max NVMe Tier-2 prefix cache size in GiB (default 16.0)")
    ap.add_argument("--moe-dec-mode", type=int, default=0)
    ap.add_argument("--lm-mode", type=int, default=2)
    ap.add_argument("--no-spec", action="store_true", help="Disable speculative decoding")
    ap.add_argument("--no-mspec", action="store_true", help="Disable B=2..4 multi-slot speculative decoding")
    ap.add_argument("--no-mtp", action="store_true", help="Disable Native MTP drafting (keep n-gram)")
    ap.add_argument("--mtp-k", type=int, default=3, help="Native MTP speculative draft depth (1..7)")
    ap.add_argument("--mtp-min-margin", type=float, default=1.2, help="MTP top1-top2 logit margin early-stop threshold")
    ap.add_argument("--chunk-prefill-size", type=int, default=int(os.environ.get("HTR_CHUNK_PREFILL_SIZE", "1024")), help="Max prefill tokens per chunk when active decode streams exist (default 1024 Layer-Outer; 0=disable)")
    ap.add_argument("--default-thinking", action="store_true", help="Enable Qwen4 thinking (<think>) by default when not specified in request")
    ap.add_argument("--reasoning-effort", default=None, choices=["xhigh", "high", "low", "off"], help="Default Qwen4 reasoning effort")
    ap.add_argument("--think-budget", type=int, default=int(os.environ.get("HTR_THINK_BUDGET", "0")), help="Max <think> tokens (0=auto capped half, >0=explicit, -1=disabled)")
    ap.add_argument("--dfly2-path", type=str, default=os.environ.get("HTR_DFLY2_PATH", ""), help="Optional path to DFly2 .hfd drafter (116 MiB, 0 B draft KV, replaces MTP-3)")
    ap.add_argument("--photon-adapter", type=str, default=os.environ.get("HTR_PHOTON_ADAPTER", ""), help="Optional path to PHOTON v3 .hfp adapter for long-context Mode-A + PHOTON-DSA prefill")
    ap.add_argument("--photon-min-len", type=int, default=int(os.environ.get("HTR_PHOTON_MIN_LEN", "8192")), help="Minimum prompt token count to activate PHOTON v3 prefill (default 8192)")
    ap.add_argument("--photon-dsa-budget", type=int, default=int(os.environ.get("HTR_PHOTON_DSA_BUDGET", "2048")), help="PHOTON-DSA exact 1x refresh token budget (default 2048, 0 disables DSA)")
    ap.add_argument("--photon-hops", type=int, choices=[0, 1, 2, 3], default=int(os.environ.get("HTR_PHOTON_HOPS", "1")), help="PHOTON-DSA demand-paged retrieval hops: 0=pure Mode-A, 1=single-hop (default), 2/3=multi-hop bridge+QSA semantic")
    ap.add_argument("--vision-weights", default=None, help="Optional path to vision_bf16.safetensors (auto-detected in --model-dir)")
    ap.add_argument("--vision-min-pixels", type=int, default=DEFAULT_MIN_PIXELS, help="Minimum image pixels for Qwen4 vision smart_resize")
    ap.add_argument("--vision-max-pixels", type=int, default=DEFAULT_MAX_PIXELS, help="Maximum image pixels for Qwen4 vision smart_resize (default 1024x1024 = 1024 tokens)")
    ap.add_argument("--preload-vision", action="store_true", help="Preload vision_bf16.safetensors at startup instead of lazy-loading on first image")
    ap.add_argument("--no-vision", action="store_true", help="Disable vision encoder even if vision_bf16.safetensors is present")
    args = ap.parse_args()
    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
