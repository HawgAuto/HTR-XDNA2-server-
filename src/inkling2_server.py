#!/usr/bin/env python3
"""
Wave 3 Continuous-Batching OpenAI-Compatible API Server for thinkingmachines/Inkling-2-Mini (SO4-3.00).
ZERO GPU touch — runs 100% on AMD Strix Halo XDNA2 NPU (32 AIE2P cores) + 16-core Zen 5 AVX-512.

Features:
  - True Continuous Batching (B = 1..8 concurrent active slots, shared dense/lm_head/MoE batching)
  - 16-Token Block Radix Prefix Cache + 3.66 MiB ShortConv Snapshots (prefill + incremental decode caching)
  - MoE-Aware Lossless M=4..8 Speculative Decoding (when B == 1) with exact ShortConv rollback
  - Full OpenAI API: GET /health, GET /v1/stats, GET /v1/models,
    POST /v1/chat/completions (SSE + non-streaming, reasoning_content, tool_calls, reasoning_effort, cached_tokens),
    POST /v1/completions (SSE + non-streaming)
"""
from __future__ import annotations

import os

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
import sys
import threading
import time
import traceback
from typing import Any
import uuid

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict
import uvicorn

from inkling2_runner import (
    INK_KV_BLK,
    INK_MAX_SLOTS,
    Inkling2ChatProtocol,
    Inkling2NpuModel,
    Inkling2StreamParser,
    NgramDraftProposer,
    _logits_to_probs,
    sample_token,
)

MODEL_ID = "Inkling-2-Mini"
MODEL_ALIASES = [
    "Inkling-2-Mini",
    "thinkingmachines/Inkling-2-Mini",
    "inkling-2-mini",
    "inkling2-mini",
    "inkling2",
]


# =========================================================================
# Continuous-Batching Engine Scheduler (Single Dedicated Worker Thread)
# =========================================================================
@dataclass
class _GenRequest:
    req_id: str
    prompt_ids: list[int]
    extra_boundaries: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repetition_penalty: float
    seed: int | None
    spec_decode: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    cancel_ev: threading.Event

    # Runtime slot state (owned exclusively by scheduler worker thread!)
    slot: int = -1
    slot_blks: list[int] = field(default_factory=list)
    pos: int = 0
    fed_toks: list[int] = field(default_factory=list)
    registered_blks: int = 0
    cur_key: bytes = b"\x00" * 16
    cached_tokens: int = 0
    last_tok: int = -1
    emitted: int = 0
    seen_tokens: list[int] = field(default_factory=list)
    rng: np.random.Generator | None = None
    proposer: NgramDraftProposer | None = None
    prefill_ms: float = 0.0
    t_decode_start: float = 0.0
    done: bool = False

    @property
    def need_logits(self) -> bool:
        return (self.temperature > 1e-6) or (self.repetition_penalty != 1.0)

    @property
    def can_spec(self) -> bool:
        return self.spec_decode and (self.repetition_penalty == 1.0)


class Inkling2Scheduler:
    """Background continuous-batching scheduler managing up to INK_MAX_SLOTS=8 concurrent requests.
    Loads and owns Inkling2NpuModel INSIDE its single worker thread so libgomp creates ONLY ONE
    OpenMP thread pool (zero duplicate spinning pools!).
    """

    def __init__(
        self,
        model_kwargs: dict[str, Any],
        max_batch: int = INK_MAX_SLOTS,
        spec_decode: bool = True,
    ):
        self._model_kwargs = dict(model_kwargs)
        self.model: Inkling2NpuModel | None = None
        self.max_batch = max(1, min(int(max_batch), INK_MAX_SLOTS))
        self.spec_decode_default = bool(spec_decode)

        self._mu = threading.Lock()
        self._cond = threading.Condition(self._mu)
        self._pending: deque[_GenRequest] = deque()
        self._stop = False
        self._ready_ev = threading.Event()
        self._init_error: Exception | None = None

        # Owned exclusively by worker thread
        self._active: list[_GenRequest] = []
        self._free_slots: list[int] = list(range(self.max_batch - 1, -1, -1))

        # Telemetry
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_generated_tokens = 0
        self.batch_steps: dict[int, int] = {b: 0 for b in range(1, INK_MAX_SLOTS + 1)}
        self.spec_steps = 0
        self.spec_drafts_proposed = 0
        self.spec_tokens_accepted = 0
        self.active_count = 0
        self.pending_count = 0

        self._thread = threading.Thread(target=self._worker_loop, name="inkling2-sched", daemon=True)
        self._thread.start()

    def wait_ready(self) -> Inkling2NpuModel:
        self._ready_ev.wait()
        if self._init_error is not None:
            raise self._init_error
        assert self.model is not None
        return self.model

    def submit(
        self,
        req_id: str,
        prompt_ids: list[int],
        extra_boundaries: list[int],
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        spec_decode: bool | None = None,
    ) -> tuple[asyncio.Queue, threading.Event]:
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        cancel_ev = threading.Event()
        req = _GenRequest(
            req_id=req_id,
            prompt_ids=list(prompt_ids),
            extra_boundaries=list(extra_boundaries),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            min_p=float(min_p),
            repetition_penalty=float(repetition_penalty),
            seed=seed,
            spec_decode=self.spec_decode_default if spec_decode is None else bool(spec_decode),
            loop=loop,
            out_q=out_q,
            cancel_ev=cancel_ev,
        )
        with self._cond:
            self._pending.append(req)
            self.pending_count = len(self._pending)
            self._cond.notify()
        return out_q, cancel_ev

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=10.0)

    def _emit(self, req: _GenRequest, item: tuple) -> None:
        try:
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, item)
        except RuntimeError:
            # Event loop already closed (client disconnected)
            req.cancel_ev.set()

    def _finish_req(self, req: _GenRequest, reason: str = "stop", error: str | None = None) -> None:
        if req.done:
            return
        req.done = True
        if req.slot_blks:
            self.model.kv_mgr.release_blocks(req.slot_blks)
            req.slot_blks = []
        if req.slot >= 0:
            self._free_slots.append(req.slot)
            req.slot = -1
        dec_ms = (time.perf_counter() - req.t_decode_start) * 1000.0 if req.t_decode_start > 0 else 0.0
        self.total_requests += 1
        self.total_prompt_tokens += len(req.prompt_ids)
        self.total_generated_tokens += req.emitted
        if error is not None:
            self._emit(req, ("error", error))
        else:
            self._emit(req, ("done", reason, req.cached_tokens, req.prefill_ms, dec_ms))

    def _register_completed_blocks(self, req: _GenRequest) -> None:
        """Incrementally register newly finalized 16-token generated blocks (+ ShortConv snapshot at exact boundaries)
        so multi-turn follow-ups reuse BOTH prompt AND generated assistant response KV blocks!"""
        completed = req.pos // INK_KV_BLK
        while req.registered_blks < completed:
            bi = req.registered_blks
            c_snap = self.model.slot_save_conv(req.slot) if (req.pos == (bi + 1) * INK_KV_BLK) else None
            req.cur_key, _ = self.model.kv_mgr.register_block(
                req.cur_key,
                req.fed_toks[bi * INK_KV_BLK : (bi + 1) * INK_KV_BLK],
                req.slot_blks[bi],
                conv_state=c_snap,
            )
            req.registered_blks += 1

    def _admit_pending(self) -> None:
        """Wave 6C-1: Admit queued requests into free slots, packing 2..8 concurrent arrivals
        into ONE batched multi-slot prefill forward pass (1x MoE + 1x LM head read for the whole burst!)."""
        batch: list[_GenRequest] = []
        reserved_blks = 0
        while self._free_slots:
            with self._mu:
                if not self._pending:
                    self.pending_count = 0
                    break
                peek = self._pending[0]
                if peek.cancel_ev.is_set():
                    self._pending.popleft()
                    self.pending_count = len(self._pending)
                    self._finish_req(peek, reason="cancelled")
                    continue
                need_blks = (len(peek.prompt_ids) + INK_KV_BLK - 1) // INK_KV_BLK + 2
                avail = self.model.kv_mgr.num_free_or_evictable() - reserved_blks
                if avail < need_blks and (len(self._active) > 0 or len(batch) > 0):
                    break
                req = self._pending.popleft()
                self.pending_count = len(self._pending)

            slot = self._free_slots.pop()
            req.slot = slot
            req.rng = np.random.default_rng(req.seed) if req.seed is not None else np.random.default_rng()
            if req.repetition_penalty != 1.0:
                req.seen_tokens = list(req.prompt_ids)
            reserved_blks += need_blks
            batch.append(req)

        if not batch:
            self.active_count = len(self._active)
            return

        try:
            t0 = time.perf_counter()
            if len(batch) == 1:
                r0 = batch[0]
                res_list = [self.model.prefill_slot_cached(
                    r0.slot, r0.prompt_ids, need_logits=r0.need_logits, extra_boundaries=r0.extra_boundaries
                )]
            else:
                res_list = self.model.prefill_slots_cached_batch([
                    (r.slot, r.prompt_ids, r.need_logits, r.extra_boundaries) for r in batch
                ])
            batch_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            traceback.print_exc()
            for req in batch:
                self._finish_req(req, error=f"Prefill error: {exc}")
            self.active_count = len(self._active)
            return

        t_dec_now = time.perf_counter()
        for req, (am, logits, slot_blks, cached_toks, cur_key) in zip(batch, res_list):
            req.prefill_ms = batch_ms
            req.t_decode_start = t_dec_now
            req.slot_blks = slot_blks
            req.cached_tokens = cached_toks
            req.cur_key = cur_key
            req.pos = len(req.prompt_ids)
            req.fed_toks = list(req.prompt_ids)
            req.registered_blks = req.pos // INK_KV_BLK

            first_tok = am if not req.need_logits else sample_token(
                logits,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=req.min_p,
                repetition_penalty=req.repetition_penalty,
                seen_tokens=req.seen_tokens,
                rng=req.rng,
            )

            self._emit(req, ("prefill", req.cached_tokens, req.prefill_ms))
            if first_tok in self.model.protocol.stop_ids:
                self._finish_req(req, reason="stop")
                continue

            req.emitted = 1
            req.last_tok = first_tok
            if req.repetition_penalty != 1.0:
                req.seen_tokens.append(first_tok)
            if req.can_spec:
                req.proposer = NgramDraftProposer(req.prompt_ids)
                req.proposer.append([first_tok])
            self._emit(req, ("token", first_tok))

            if req.emitted >= req.max_tokens or req.pos >= self.model.max_seq - 1:
                self._finish_req(req, reason="length")
                continue

            self._active.append(req)

        self.active_count = len(self._active)

    def _step_spec_single(self, req: _GenRequest, drafts: list[int]) -> None:
        """Run lossless M=K (K<=8) speculative verification on a single active slot."""
        step_toks = [req.last_tok] + drafts
        K = len(step_toks)
        need_blks = (req.pos + K - 1) // INK_KV_BLK + 1
        if need_blks > len(req.slot_blks):
            req.slot_blks.extend(self.model.kv_mgr.alloc_blocks(need_blks - len(req.slot_blks)))
            self.model.slot_set_blocks(req.slot, req.slot_blks)

        ams, lgs = self.model.step_slot_m8(req.slot, step_toks, need_logits=req.need_logits)

        accepted_out: list[int] = []
        if not req.need_logits:
            for j in range(K - 1):
                pred = ams[j]
                accepted_out.append(pred)
                if pred != drafts[j]:
                    break
            else:
                accepted_out.append(ams[K - 1])
        else:
            for j in range(K - 1):
                probs = _logits_to_probs(
                    lgs[j], temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, min_p=req.min_p
                )
                d_tok = drafts[j]
                if req.rng.random() < float(probs[d_tok]):
                    accepted_out.append(d_tok)
                else:
                    probs[d_tok] = 0.0
                    s = float(np.sum(probs))
                    corr = int(req.rng.choice(len(probs), p=probs / s)) if s > 1e-12 else int(np.argmax(lgs[j]))
                    accepted_out.append(corr)
                    break
            else:
                probs = _logits_to_probs(
                    lgs[K - 1], temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, min_p=req.min_p
                )
                accepted_out.append(int(req.rng.choice(len(probs), p=probs)))

        n_acc = len(accepted_out)
        self.model.spec_commit(req.slot, n_acc)
        req.fed_toks.extend(step_toks[:n_acc])
        req.pos += n_acc
        self._register_completed_blocks(req)

        self.spec_steps += 1
        self.spec_drafts_proposed += len(drafts)
        self.spec_tokens_accepted += n_acc
        if req.proposer is not None:
            req.proposer.report_result(K, n_acc)

        # Emit all accepted tokens (stopping immediately on EOS or max_tokens)
        for idx, tok in enumerate(accepted_out):
            if tok in self.model.protocol.stop_ids:
                self._finish_req(req, reason="stop")
                return
            req.emitted += 1
            if req.proposer is not None:
                req.proposer.append([tok])
            self._emit(req, ("token", tok))
            if req.emitted >= req.max_tokens or req.pos >= self.model.max_seq - 1:
                self._finish_req(req, reason="length")
                return
            if idx == n_acc - 1:
                req.last_tok = tok

    def _step_active_batch(self) -> None:
        """Run one decode step across all active slots (spec M=4..8 if B==1 with match, else continuous batch B=1..8)."""
        # Prune cancelled slots first
        still_active: list[_GenRequest] = []
        for req in self._active:
            if req.cancel_ev.is_set():
                self._finish_req(req, reason="cancelled")
            else:
                still_active.append(req)
        self._active = still_active
        self.active_count = len(self._active)
        if not self._active:
            return

        # Fast path: single active slot with MoE-aware lossless n-gram spec decode!
        if len(self._active) == 1:
            req = self._active[0]
            rem = min(req.max_tokens - req.emitted, self.model.max_seq - req.pos - 1)
            if req.can_spec and req.proposer is not None and rem >= 2:
                drafts = req.proposer.propose(max_drafts=min(7, rem))
                if drafts:
                    try:
                        self._step_spec_single(req, drafts)
                    except Exception as exc:
                        traceback.print_exc()
                        self._finish_req(req, error=f"Spec step error: {exc}")
                    if req.done:
                        self._active.clear()
                        self.active_count = 0
                    return

        # Continuous batching step B = 1..8!
        B = len(self._active)
        slot_ids: list[int] = []
        tok_ids: list[int] = []
        any_need_logits = False
        for req in self._active:
            need_blks = req.pos // INK_KV_BLK + 1
            if need_blks > len(req.slot_blks):
                req.slot_blks.extend(self.model.kv_mgr.alloc_blocks(need_blks - len(req.slot_blks)))
                self.model.slot_set_blocks(req.slot, req.slot_blks)
            slot_ids.append(req.slot)
            tok_ids.append(req.last_tok)
            if req.need_logits:
                any_need_logits = True

        try:
            ams, lgs = self.model.step_batch(slot_ids, tok_ids, need_logits=any_need_logits)
            self.batch_steps[B] = self.batch_steps.get(B, 0) + 1
        except Exception as exc:
            traceback.print_exc()
            for req in list(self._active):
                self._finish_req(req, error=f"Batch step error: {exc}")
            self._active.clear()
            self.active_count = 0
            return

        next_active: list[_GenRequest] = []
        for i, req in enumerate(self._active):
            req.fed_toks.append(req.last_tok)
            req.pos += 1
            self._register_completed_blocks(req)

            nxt = ams[i] if not req.need_logits else sample_token(
                lgs[i],
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=req.min_p,
                repetition_penalty=req.repetition_penalty,
                seen_tokens=req.seen_tokens,
                rng=req.rng,
            )

            if nxt in self.model.protocol.stop_ids:
                self._finish_req(req, reason="stop")
                continue

            req.emitted += 1
            req.last_tok = nxt
            if req.repetition_penalty != 1.0:
                req.seen_tokens.append(nxt)
            if req.proposer is not None:
                req.proposer.append([nxt])
            self._emit(req, ("token", nxt))

            if req.emitted >= req.max_tokens or req.pos >= self.model.max_seq - 1:
                self._finish_req(req, reason="length")
                continue

            next_active.append(req)

        self._active = next_active
        self.active_count = len(self._active)

    def _worker_loop(self) -> None:
        try:
            self.model = Inkling2NpuModel(**self._model_kwargs)
        except Exception as exc:
            self._init_error = exc
            self._ready_ev.set()
            return
        self._ready_ev.set()

        try:
            while True:
                with self._cond:
                    while not self._stop and not self._pending and not self._active:
                        self._cond.wait(timeout=0.5)
                    if self._stop and not self._pending and not self._active:
                        break
                self._admit_pending()
                if self._active:
                    self._step_active_batch()
        finally:
            if self.model is not None:
                self.model.close()
                self.model = None

    def stats(self) -> dict[str, Any]:
        spec_avg = (self.spec_tokens_accepted / self.spec_steps) if self.spec_steps > 0 else 0.0
        return {
            "max_batch": self.max_batch,
            "active_slots": self.active_count,
            "pending_requests": self.pending_count,
            "total_requests": self.total_requests,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_generated_tokens": self.total_generated_tokens,
            "batch_steps_histogram": dict(self.batch_steps),
            "spec_decode_enabled": self.spec_decode_default,
            "spec_steps": self.spec_steps,
            "spec_drafts_proposed": self.spec_drafts_proposed,
            "spec_tokens_accepted": self.spec_tokens_accepted,
            "spec_avg_tokens_per_step": round(spec_avg, 3),
            "kv_prefix_cache": self.model.kv_mgr.stats(),
            "engine_stats": {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.model.get_stats().items()
            },
        }


# =========================================================================
# FastAPI OpenAI-Compatible Schemas & Endpoints
# =========================================================================
class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = MODEL_ID
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | float | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    spec_decode: bool | None = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = MODEL_ID
    prompt: str | list[str]
    max_tokens: int | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    echo: bool = False
    spec_decode: bool | None = None


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else [str(s) for s in stop if s]


def _openai_error(status_code: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type, "param": None, "code": None}},
    )


def create_app(
    model_dir: str,
    repo_root: str,
    max_seq: int,
    kv_blocks: int = 2048,
    max_batch: int = INK_MAX_SLOTS,
    spec_decode: bool = True,
) -> FastAPI:
    state: dict[str, Any] = {
        "model": None,
        "sched": None,
        "start_time": time.time(),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        sc = Inkling2Scheduler(
            model_kwargs={
                "model_dir": model_dir,
                "repo_root": repo_root,
                "max_seq": max_seq,
                "num_kv_blocks": kv_blocks,
            },
            max_batch=max_batch,
            spec_decode=spec_decode,
        )
        m = await asyncio.to_thread(sc.wait_ready)
        state["model"] = m
        state["sched"] = sc
        try:
            yield
        finally:
            if state["sched"] is not None:
                state["sched"].stop()
                state["sched"] = None
            state["model"] = None

    app = FastAPI(
        title="Inkling-2-Mini Wave 6 XDNA2 NPU Server",
        description="Continuous-Batching + Batched Multi-Slot Prefill + INT8-KV + Radix Prefix Cache + Lossless Spec Decode Server for thinkingmachines/Inkling-2-Mini",
        version="6.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health():
        m: Inkling2NpuModel | None = state["model"]
        sc: Inkling2Scheduler | None = state["sched"]
        return {
            "status": "ok" if (m is not None and sc is not None) else "loading",
            "model": MODEL_ID,
            "backend": "xdna2_npu_zen5_so4_wave6",
            "max_seq": max_seq,
            "max_batch": max_batch,
            "kv_blocks": kv_blocks,
            "spec_decode": spec_decode,
            "active_slots": sc.active_count if sc else 0,
            "pending_requests": sc.pending_count if sc else 0,
            "total_requests": sc.total_requests if sc else 0,
            "total_generated_tokens": sc.total_generated_tokens if sc else 0,
            "prefix_hit_rate": sc.model.kv_mgr.stats()["prefix_hit_rate"] if sc else 0.0,
            "uptime_sec": round(time.time() - state["start_time"], 2),
        }

    @app.get("/v1/stats")
    async def v1_stats():
        sc: Inkling2Scheduler | None = state["sched"]
        if sc is None:
            return _openai_error(503, "Model is still loading", err_type="server_error")
        return {
            "model": MODEL_ID,
            "uptime_sec": round(time.time() - state["start_time"], 2),
            **sc.stats(),
        }

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{
                "id": MODEL_ID,
                "object": "model",
                "created": int(state["start_time"]),
                "owned_by": "ThinkingMachines",
                "root": MODEL_ID,
                "active": True,
                "aliases": MODEL_ALIASES,
                "capabilities": {
                    "vision": False,
                    "tool_calling": True,
                    "reasoning": True,
                    "continuous_batching": True,
                    "prefix_caching": True,
                    "speculative_decoding": spec_decode,
                },
                "max_model_len": max_seq,
                "description": "Inkling-2-Mini (24L->48L Looped 128xTop8 MoE, XDNA2+Zen5 SO4-3.00 Wave 5)",
            }],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, raw_request: Request):
        m: Inkling2NpuModel | None = state["model"]
        sc: Inkling2Scheduler | None = state["sched"]
        if m is None or sc is None:
            return _openai_error(503, "Model is still loading", err_type="server_error")
        if not body.messages:
            return _openai_error(400, "`messages` must be a non-empty list")

        eff = body.reasoning_effort
        en_th = body.enable_thinking
        if body.chat_template_kwargs:
            if eff is None and "reasoning_effort" in body.chat_template_kwargs:
                eff = body.chat_template_kwargs["reasoning_effort"]
            if en_th is None and "enable_thinking" in body.chat_template_kwargs:
                en_th = body.chat_template_kwargs["enable_thinking"]

        try:
            _, prompt_ids, force_text = m.protocol.render_prompt(
                body.messages, tools=body.tools, reasoning_effort=eff, enable_thinking=en_th
            )
        except Exception as exc:
            return _openai_error(400, f"Prompt formatting error: {exc}")

        if len(prompt_ids) >= max_seq - 1:
            return _openai_error(400, f"Prompt too long ({len(prompt_ids)} >= {max_seq - 1})")

        bounds = m.protocol.find_message_boundaries(
            body.messages, prompt_ids, tools=body.tools, reasoning_effort=eff, enable_thinking=en_th
        )
        max_tok = body.max_completion_tokens if body.max_completion_tokens is not None else body.max_tokens
        if max_tok is None:
            max_tok = min(2048, max_seq - len(prompt_ids) - 1)
        max_tok = max(1, min(int(max_tok), max_seq - len(prompt_ids) - 1))
        stops = _normalize_stop(body.stop)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        out_q, cancel_ev = sc.submit(
            req_id=req_id,
            prompt_ids=prompt_ids,
            extra_boundaries=bounds,
            max_tokens=max_tok,
            temperature=float(body.temperature),
            top_p=float(body.top_p),
            top_k=int(body.top_k),
            min_p=float(body.min_p),
            repetition_penalty=float(body.repetition_penalty),
            seed=body.seed,
            spec_decode=body.spec_decode,
        )

        if body.stream:
            include_usage = bool((body.stream_options or {}).get("include_usage", False))

            async def event_stream():
                parser = Inkling2StreamParser()
                if force_text:
                    parser.mode = "text"
                    parser.raw_all = "<|message_model|><|content_text|>"
                gen_ids: list[int] = []
                prev_raw = ""
                cached_tokens = 0
                finish_reason = "stop"
                sent_role = False

                try:
                    while True:
                        if await raw_request.is_disconnected():
                            cancel_ev.set()
                            break
                        try:
                            ev = await asyncio.wait_for(out_q.get(), timeout=0.5)
                        except asyncio.TimeoutError:
                            continue

                        kind = ev[0]
                        if kind == "prefill":
                            cached_tokens = int(ev[1])
                            continue
                        if kind == "error":
                            err_chunk = {"error": {"message": ev[1], "type": "server_error"}}
                            yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                            break
                        if kind == "done":
                            finish_reason = ev[1]
                            cached_tokens = int(ev[2])
                            break
                        if kind == "token":
                            tid = int(ev[1])
                            gen_ids.append(tid)
                            full_raw = m.tokenizer.decode(gen_ids, skip_special_tokens=False)
                            piece = full_raw[len(prev_raw):]
                            prev_raw = full_raw
                            dc, dr = parser.feed(piece)

                            if stops and any(s in full_raw for s in stops):
                                cancel_ev.set()
                                finish_reason = "stop"
                                break

                            if dc or dr or not sent_role:
                                delta: dict[str, Any] = {}
                                if not sent_role:
                                    delta["role"] = "assistant"
                                    sent_role = True
                                if dr:
                                    delta["reasoning_content"] = dr
                                if dc:
                                    delta["content"] = dc
                                chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": MODEL_ID,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

                    rem_c, rem_r, tool_calls = parser.finalize()
                    if rem_c or rem_r or tool_calls:
                        delta = {}
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        if rem_r:
                            delta["reasoning_content"] = rem_r
                        if rem_c:
                            delta["content"] = rem_c
                        if tool_calls:
                            delta["tool_calls"] = [
                                {
                                    "index": i,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": tc["function"],
                                }
                                for i, tc in enumerate(tool_calls)
                            ]
                            finish_reason = "tool_calls"
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

                    final_chunk: dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(gen_ids),
                            "total_tokens": len(prompt_ids) + len(gen_ids),
                            "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        }
                    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    cancel_ev.set()

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # Non-streaming chat completion
        gen_ids: list[int] = []
        cached_tokens = 0
        pf_ms = 0.0
        dec_ms = 0.0
        finish_reason = "stop"
        try:
            while True:
                if await raw_request.is_disconnected():
                    cancel_ev.set()
                    return _openai_error(499, "Client disconnected", err_type="client_error")
                try:
                    ev = await asyncio.wait_for(out_q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                kind = ev[0]
                if kind == "prefill":
                    cached_tokens = int(ev[1])
                    pf_ms = float(ev[2])
                elif kind == "token":
                    gen_ids.append(int(ev[1]))
                    if stops:
                        txt = m.tokenizer.decode(gen_ids, skip_special_tokens=False)
                        if any(s in txt for s in stops):
                            cancel_ev.set()
                            finish_reason = "stop"
                            break
                elif kind == "error":
                    return _openai_error(500, str(ev[1]), err_type="server_error")
                elif kind == "done":
                    finish_reason = str(ev[1])
                    cached_tokens = int(ev[2])
                    pf_ms = float(ev[3])
                    dec_ms = float(ev[4])
                    break
        finally:
            cancel_ev.set()

        raw_out = m.tokenizer.decode(gen_ids, skip_special_tokens=False)
        if force_text:
            raw_out = "<|message_model|><|content_text|>" + raw_out
        content, reasoning, tool_calls = Inkling2ChatProtocol.parse_output(raw_out)
        for s in stops:
            idx = content.find(s)
            if idx != -1:
                content = content[:idx]
        if tool_calls:
            finish_reason = "tool_calls"
        elif len(gen_ids) >= max_tok:
            finish_reason = "length"

        msg: dict[str, Any] = {"role": "assistant", "content": content if (content or not tool_calls) else None}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls

        dec_tps = round(max(len(gen_ids) - 1, 0) / max(dec_ms / 1000.0, 1e-6), 2)
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
            "xdna_metrics": {
                "prefill_ms": round(pf_ms, 2),
                "cached_tokens": cached_tokens,
                "decode_ms": round(dec_ms, 2),
                "decode_tok_s": dec_tps,
            },
        }

    @app.post("/v1/completions")
    async def text_completions(body: CompletionRequest, raw_request: Request):
        m: Inkling2NpuModel | None = state["model"]
        sc: Inkling2Scheduler | None = state["sched"]
        if m is None or sc is None:
            return _openai_error(503, "Model is still loading", err_type="server_error")
        prompt_str = body.prompt[0] if isinstance(body.prompt, list) else body.prompt
        prompt_ids = m.tokenizer.encode(prompt_str, add_special_tokens=False).ids
        if not prompt_ids:
            return _openai_error(400, "Empty prompt")
        if len(prompt_ids) >= max_seq - 1:
            return _openai_error(400, f"Prompt too long ({len(prompt_ids)} >= {max_seq - 1})")

        max_tok = int(body.max_tokens) if body.max_tokens is not None else min(512, max_seq - len(prompt_ids) - 1)
        max_tok = max(1, min(max_tok, max_seq - len(prompt_ids) - 1))
        stops = _normalize_stop(body.stop)
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        out_q, cancel_ev = sc.submit(
            req_id=req_id,
            prompt_ids=prompt_ids,
            extra_boundaries=[],
            max_tokens=max_tok,
            temperature=float(body.temperature),
            top_p=float(body.top_p),
            top_k=int(body.top_k),
            min_p=float(body.min_p),
            repetition_penalty=float(body.repetition_penalty),
            seed=body.seed,
            spec_decode=body.spec_decode,
        )

        if body.stream:
            include_usage = bool((body.stream_options or {}).get("include_usage", False))

            async def cmpl_stream():
                gen_ids: list[int] = []
                prev_raw = ""
                cached_tokens = 0
                finish_reason = "stop"
                try:
                    if body.echo:
                        chunk = {
                            "id": req_id, "object": "text_completion", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "text": prompt_str, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    while True:
                        if await raw_request.is_disconnected():
                            cancel_ev.set()
                            break
                        try:
                            ev = await asyncio.wait_for(out_q.get(), timeout=0.5)
                        except asyncio.TimeoutError:
                            continue
                        kind = ev[0]
                        if kind == "prefill":
                            cached_tokens = int(ev[1])
                        elif kind == "token":
                            gen_ids.append(int(ev[1]))
                            full_raw = m.tokenizer.decode(gen_ids, skip_special_tokens=False)
                            piece = full_raw[len(prev_raw):]
                            prev_raw = full_raw
                            if stops and any(s in full_raw for s in stops):
                                cancel_ev.set()
                                finish_reason = "stop"
                                break
                            if piece:
                                chunk = {
                                    "id": req_id, "object": "text_completion", "created": created, "model": MODEL_ID,
                                    "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif kind == "done":
                            finish_reason = str(ev[1])
                            cached_tokens = int(ev[2])
                            break
                        elif kind == "error":
                            yield f"data: {json.dumps({'error': {'message': ev[1]}})}\n\n"
                            break
                    final_chunk: dict[str, Any] = {
                        "id": req_id, "object": "text_completion", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(gen_ids),
                            "total_tokens": len(prompt_ids) + len(gen_ids),
                            "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        }
                    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    cancel_ev.set()

            return StreamingResponse(cmpl_stream(), media_type="text/event-stream")

        gen_ids: list[int] = []
        cached_tokens = 0
        pf_ms = 0.0
        dec_ms = 0.0
        finish_reason = "stop"
        try:
            while True:
                if await raw_request.is_disconnected():
                    cancel_ev.set()
                    return _openai_error(499, "Client disconnected", err_type="client_error")
                try:
                    ev = await asyncio.wait_for(out_q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                kind = ev[0]
                if kind == "prefill":
                    cached_tokens = int(ev[1])
                    pf_ms = float(ev[2])
                elif kind == "token":
                    gen_ids.append(int(ev[1]))
                    if stops:
                        txt = m.tokenizer.decode(gen_ids, skip_special_tokens=False)
                        if any(s in txt for s in stops):
                            cancel_ev.set()
                            finish_reason = "stop"
                            break
                elif kind == "error":
                    return _openai_error(500, str(ev[1]), err_type="server_error")
                elif kind == "done":
                    finish_reason = str(ev[1])
                    cached_tokens = int(ev[2])
                    pf_ms = float(ev[3])
                    dec_ms = float(ev[4])
                    break
        finally:
            cancel_ev.set()

        text_out = m.tokenizer.decode(gen_ids, skip_special_tokens=False)
        for s in stops:
            idx = text_out.find(s)
            if idx != -1:
                text_out = text_out[:idx]
        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [{
                "index": 0,
                "text": (prompt_str if body.echo else "") + text_out,
                "finish_reason": "length" if len(gen_ids) >= max_tok else finish_reason,
            }],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
            "xdna_metrics": {
                "prefill_ms": round(pf_ms, 2),
                "cached_tokens": cached_tokens,
                "decode_ms": round(dec_ms, 2),
                "decode_tok_s": round(max(len(gen_ids) - 1, 0) / max(dec_ms / 1000.0, 1e-6), 2),
            },
        }

    return app


def main() -> None:
    default_root = os.path.dirname(os.path.abspath(_THIS_DIR))
    ap = argparse.ArgumentParser(description="Inkling-2-Mini Wave 3 XDNA2 NPU OpenAI API Server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8101)
    ap.add_argument("--model-dir", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Inkling-2-Mini-HTR-SO4"))
    ap.add_argument("--repo-root", default=default_root)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--kv-blocks", type=int, default=2048, help="Global 16-token KV blocks (2048 = 32K toks / 6 GiB)")
    ap.add_argument("--max-batch", type=int, default=INK_MAX_SLOTS, help="Max concurrent continuous-batching slots (1..8)")
    ap.add_argument("--no-spec-decode", action="store_true", help="Disable lossless M=4..8 speculative decoding")
    args = ap.parse_args()
    app = create_app(
        args.model_dir,
        args.repo_root,
        args.max_seq,
        kv_blocks=args.kv_blocks,
        max_batch=args.max_batch,
        spec_decode=not args.no_spec_decode,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
