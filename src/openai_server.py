#!/usr/bin/env python3
"""
Production OpenAI-Compatible Multimodal API Server for xdna-engine on AMD XDNA2 NPU (Strix Halo).
ZERO GPU touch — runs 100% on 32-core XDNA2 NPU + 16-core Zen 5 CPU.

Endpoints:
  GET  /health
  GET  /v1/models
  GET  /v1/models/{model_id}
  POST /v1/chat/completions   (streaming SSE + non-streaming, vision/video/audio in & out, tools, thinking, prefix cache)
  POST /v1/completions        (streaming SSE + non-streaming)

Default bind: 0.0.0.0:8098, default model: LFM3-Omni-2B (auto hot-swap to LFM3-1.7B & d1-Omni-2B).
"""
from __future__ import annotations

import os

# HARD INVARIANT: Mask ALL GPU runtimes BEFORE importing torch or any runtime module!
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Windows: torch/oneDNN ship libomp140, the engine DLL links LLVM libomp. Both
# initialize in-process, which trips OMP Error #15 unless this is set.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import asyncio
import atexit
import json
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx

# Ensure src/ is importable regardless of working directory
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = _THIS_DIR if os.path.basename(_THIS_DIR) == "src" else os.path.join(_THIS_DIR, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

from engine_scheduler import (
    MODEL_SPECS,
    DecisionRequest,
    EngineScheduler,
    GenerationRequest,
    SamplingParams,
    resolve_model_spec,
)


# ---------------------------------------------------------------------------
# Request Schemas (OpenAI-compatible + vLLM/Omni extensions, permissive extra)
# ---------------------------------------------------------------------------
class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    modalities: list[str] | None = None
    audio: dict[str, Any] | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    # Thinking / reasoning & multimodal extensions
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    use_audio_in_video: bool = False
    video_fps: float = 2.0
    video_max_frames: int = 16
    audio_temperature: float = 0.4
    audio_repetition_penalty: float = 1.2


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    prompt: str | list[str]
    max_tokens: int | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    echo: bool = False


class DecideRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = "d1-Omni-2B"
    state: Any = None
    questions: dict[str, Any]
    assets: dict[str, Any] | None = None
    media: list[Any] | None = None
    score_readout: str = "median"
    abstain_below: float | None = None
    set_size: int | None = None


class DecideBatchRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = "d1-Omni-2B"
    requests: list[DecideRequest]
    score_readout: str | None = None
    abstain_below: float | None = None
    set_size: int | None = None


class DecisionsModeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    mode: str = "toggle"  # "combined" | "split" | "toggle"
    port: int | None = None
    proxy: bool | None = None


class DecisionsSplitManager:
    """Manages runtime combined <-> split toggling of d1-Omni-2B onto a dedicated server process."""

    def __init__(
        self,
        scheduler: EngineScheduler,
        *,
        initial_mode: str = "combined",
        decisions_host: str = "0.0.0.0",
        decisions_port: int = 8099,
        proxy_decisions: bool = True,
        decisions_kv_blocks: int = 512,
        decisions_max_seq: int = 4096,
        is_child: bool = False,
    ):
        self.scheduler = scheduler
        self.initial_mode = initial_mode
        self.mode: str = "combined"
        self.decisions_host = decisions_host
        self.decisions_port = int(decisions_port)
        self.proxy_decisions = bool(proxy_decisions)
        self.decisions_kv_blocks = int(decisions_kv_blocks)
        self.decisions_max_seq = int(decisions_max_seq)
        self.is_child = bool(is_child)

        self._lock = asyncio.Lock()
        self._proc: subprocess.Popen | None = None
        self._log_fp = None
        self._log_path: str | None = None
        self._http: httpx.AsyncClient | None = None
        atexit.register(self._stop_child_sync)

    @property
    def internal_url(self) -> str:
        return f"http://127.0.0.1:{self.decisions_port}"

    @property
    def advertised_url(self) -> str:
        host = self.decisions_host
        return f"http://{host}:{self.decisions_port}"

    def _child_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _stop_child_sync(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    async def startup(self) -> None:
        self._http = httpx.AsyncClient(timeout=120.0)
        if not self.is_child and self.initial_mode == "split":
            await self.set_mode("split")

    async def shutdown(self) -> None:
        await asyncio.to_thread(self._stop_child_sync)
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    def health_fields(self) -> dict[str, Any]:
        if self.is_child:
            return {
                "decisions_mode": "dedicated_child",
            }
        fields: dict[str, Any] = {
            "decisions_mode": self.mode,
            "decisions_port": self.decisions_port,
            "decisions_proxy": self.proxy_decisions,
        }
        if self.mode == "split":
            fields["decisions_url"] = self.advertised_url
            fields["decisions_child_pid"] = self._proc.pid if self._proc is not None else None
            fields["decisions_child_running"] = self._child_running()
        return fields

    async def _spawn_and_wait(self, port: int) -> None:
        self._stop_child_sync()
        self.decisions_port = int(port)
        script_path = os.path.join(self.scheduler.repo_root, "openai_server.py")
        if not os.path.exists(script_path):
            script_path = os.path.abspath(__file__)

        cmd = [
            sys.executable,
            script_path,
            "--host", self.decisions_host,
            "--port", str(self.decisions_port),
            "--model", "d1-Omni-2B",
            "--models", "d1-Omni-2B",
            "--repo-root", self.scheduler.repo_root,
            "--models-dir", self.scheduler.models_dir,
            "--kv-dtype", self.scheduler.kv_dtype,
            "--max-seq", str(self.decisions_max_seq),
            "--kv-blocks", str(self.decisions_kv_blocks),
            "--max-resident", "1",
            "--no-auto-swap",
            "--decisions-mode", "combined",
            "--decisions-child",
        ]
        env = os.environ.copy()
        # Cap child OpenMP threads so concurrent 8098 + 8099 runs share 16 physical Zen 5 cores cleanly
        env["OMP_NUM_THREADS"] = os.environ.get("XDNA_DECISIONS_OMP_THREADS", "8")
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["CUDA_VISIBLE_DEVICES"] = ""

        self._log_path = os.path.join(self.scheduler.repo_root, f"decisions-{self.decisions_port}.log")
        self._log_fp = open(self._log_path, "a", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.scheduler.repo_root,
            env=env,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            **({"start_new_session": True} if os.name != "nt" else {}),
        )

        # Wait up to 30s for child /health == 200
        assert self._http is not None
        deadline = time.monotonic() + 30.0
        last_err = ""
        while time.monotonic() < deadline:
            if not self._child_running():
                rc = self._proc.returncode if self._proc else -1
                tail = ""
                try:
                    with open(self._log_path, "r", encoding="utf-8", errors="replace") as f:
                        tail = "".join(f.readlines()[-20:])
                except Exception:
                    pass
                self._stop_child_sync()
                raise RuntimeError(f"Dedicated d1-Omni-2B server exited early (rc={rc}): {tail}")
            try:
                r = await self._http.get(f"{self.internal_url}/health", timeout=2.0)
                if r.status_code == 200:
                    return
                last_err = f"HTTP {r.status_code}"
            except Exception as exc:
                last_err = str(exc)
            await asyncio.sleep(0.25)

        self._stop_child_sync()
        raise RuntimeError(f"Timed out waiting for dedicated d1-Omni-2B server on :{self.decisions_port} ({last_err})")

    async def set_mode(
        self,
        mode: str = "toggle",
        port: int | None = None,
        proxy: bool | None = None,
    ) -> dict[str, Any]:
        if self.is_child:
            raise ValueError("Cannot toggle decisions mode on a dedicated d1-Omni-2B child instance")

        async with self._lock:
            target = (mode or "toggle").strip().lower()
            if target == "toggle":
                target = "combined" if self.mode == "split" else "split"
            if target not in ("combined", "split"):
                raise ValueError(f"Invalid mode {mode!r}; expected 'combined', 'split', or 'toggle'")

            if proxy is not None:
                self.proxy_decisions = bool(proxy)
            target_port = int(port) if port is not None else self.decisions_port

            if target == "split":
                if self.mode != "split" or not self._child_running() or target_port != self.decisions_port:
                    await self._spawn_and_wait(target_port)
                await asyncio.to_thread(self.scheduler.set_model_enabled, "d1-Omni-2B", False)
                self.mode = "split"
            else:
                await asyncio.to_thread(self._stop_child_sync)
                await asyncio.to_thread(self.scheduler.set_model_enabled, "d1-Omni-2B", True)
                self.mode = "combined"

        return await self.status()

    async def status(self) -> dict[str, Any]:
        child_health = None
        child_ok = False
        if self.mode == "split" and self._child_running() and self._http is not None:
            try:
                r = await self._http.get(f"{self.internal_url}/health", timeout=2.0)
                if r.status_code == 200:
                    child_health = r.json()
                    child_ok = True
            except Exception:
                child_ok = False
        return {
            "mode": "dedicated_child" if self.is_child else self.mode,
            "decisions_host": self.decisions_host,
            "decisions_port": self.decisions_port,
            "decisions_url": self.advertised_url if self.mode == "split" else None,
            "proxy_decisions": self.proxy_decisions,
            "child_pid": self._proc.pid if (self._proc is not None and self._child_running()) else None,
            "child_running": self._child_running(),
            "child_healthy": child_ok,
            "child_log": self._log_path if self.mode == "split" else None,
            "child_health": child_health,
            "local_models": [s.canonical_id for s in self.scheduler.allowed_specs()],
        }

    async def proxy_post(self, path: str, payload: dict[str, Any]) -> JSONResponse | dict[str, Any]:
        if not self._child_running():
            return _openai_error(503, f"Dedicated d1-Omni-2B server on :{self.decisions_port} is not running", err_type="server_error")
        assert self._http is not None
        try:
            r = await self._http.post(f"{self.internal_url}{path}", json=payload)
            try:
                data = r.json()
            except Exception:
                data = {"error": {"message": r.text, "type": "server_error"}}
            if r.status_code == 200:
                return data
            return JSONResponse(status_code=r.status_code, content=data)
        except Exception as exc:
            return _openai_error(502, f"Failed to reach dedicated d1-Omni-2B server on :{self.decisions_port}: {exc}", err_type="server_error")


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if isinstance(s, str) and s]


def _resolve_enable_thinking(req: ChatCompletionRequest) -> bool | None:
    if req.enable_thinking is not None:
        return bool(req.enable_thinking)
    if req.chat_template_kwargs and "enable_thinking" in req.chat_template_kwargs:
        return bool(req.chat_template_kwargs["enable_thinking"])
    if req.reasoning_effort is not None:
        eff = req.reasoning_effort.strip().lower()
        if eff in ("none", "off", "false", "0"):
            return False
        return True
    return None


def _resolve_reasoning_effort(req: ChatCompletionRequest) -> str | float | None:
    eff: Any = req.reasoning_effort
    if eff is None and req.chat_template_kwargs and "reasoning_effort" in req.chat_template_kwargs:
        eff = req.chat_template_kwargs["reasoning_effort"]
    if isinstance(eff, str):
        norm = eff.strip().lower()
        if norm in ("", "none", "off", "false", "0"):
            return None
        return norm
    return eff


def _openai_error(status_code: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type, "param": None, "code": None}},
    )


def _build_usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }


def create_app(scheduler: EngineScheduler, split_mgr: DecisionsSplitManager | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        scheduler.start()
        if split_mgr is not None:
            await split_mgr.startup()
        try:
            yield
        finally:
            if split_mgr is not None:
                await split_mgr.shutdown()
            scheduler.stop()

    app = FastAPI(
        title="xdna-engine OpenAI API",
        description="AMD Strix Halo XDNA2 NPU Serving Stack (LFM3-Omni-2B, LFM3-1.7B, d1-Omni-2B)",
        version="1.0.0",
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
    async def get_health():
        snap = scheduler.health()
        if split_mgr is not None:
            snap.update(split_mgr.health_fields())
        return snap

    @app.get("/v1/decisions/mode")
    @app.get("/api/v1/decisions/mode")
    @app.get("/v1/admin/decisions-mode")
    async def get_decisions_mode():
        if split_mgr is None:
            return {"mode": "combined", "local_models": [s.canonical_id for s in scheduler.allowed_specs()]}
        return await split_mgr.status()

    @app.post("/v1/decisions/mode")
    @app.post("/api/v1/decisions/mode")
    @app.post("/v1/admin/decisions-mode")
    async def set_decisions_mode(body: DecisionsModeRequest | None = None):
        if split_mgr is None:
            return _openai_error(400, "Decisions split manager is not configured on this server")
        req = body or DecisionsModeRequest()
        try:
            return await split_mgr.set_mode(mode=req.mode, port=req.port, proxy=req.proxy)
        except ValueError as exc:
            return _openai_error(400, str(exc))
        except Exception as exc:
            return _openai_error(500, str(exc), err_type="server_error")

    @app.get("/v1/models")
    async def list_models():
        created = int(scheduler.start_time)
        data = []
        active_id = scheduler.active_spec.canonical_id if scheduler.active_spec else scheduler.default_model
        for sp in scheduler.allowed_specs():
            data.append({
                "id": sp.canonical_id,
                "object": "model",
                "created": created,
                "owned_by": "LiquidAI",
                "root": sp.canonical_id,
                "active": (sp.canonical_id == active_id),
                "aliases": list(sp.aliases),
                "capabilities": {
                    "vision": sp.is_omni,
                    "video": sp.is_omni,
                    "audio_input": sp.is_omni,
                    "audio_output": sp.has_audio_out,
                    "decisions": (sp.canonical_id == "d1-Omni-2B"),
                    "tool_calling": True,
                    "reasoning": True,
                },
                "max_model_len": scheduler.max_seq,
                "description": sp.description,
            })
        return {"object": "list", "data": data}

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str):
        try:
            sp = resolve_model_spec(model_id, scheduler.default_model)
        except ValueError as exc:
            return _openai_error(404, str(exc), err_type="invalid_request_error")
        if not scheduler.is_model_allowed(sp.canonical_id):
            hint = ""
            if sp.canonical_id == "d1-Omni-2B" and split_mgr is not None and split_mgr.mode == "split":
                hint = f" (currently running in split mode on {split_mgr.advertised_url})"
            return _openai_error(404, f"Model {sp.canonical_id!r} is not hosted on this server{hint}")
        active_id = scheduler.active_spec.canonical_id if scheduler.active_spec else scheduler.default_model
        return {
            "id": sp.canonical_id,
            "object": "model",
            "created": int(scheduler.start_time),
            "owned_by": "LiquidAI",
            "root": sp.canonical_id,
            "active": (sp.canonical_id == active_id),
            "aliases": list(sp.aliases),
            "capabilities": {
                "vision": sp.is_omni,
                "video": sp.is_omni,
                "audio_input": sp.is_omni,
                "audio_output": sp.has_audio_out,
                "decisions": (sp.canonical_id == "d1-Omni-2B"),
                "tool_calling": True,
                "reasoning": True,
            },
            "max_model_len": scheduler.max_seq,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, raw_request: Request):
        try:
            spec = resolve_model_spec(body.model, scheduler.default_model)
        except ValueError as exc:
            return _openai_error(404, str(exc))
        if not scheduler.is_model_allowed(spec.canonical_id):
            if spec.canonical_id == "d1-Omni-2B" and split_mgr is not None and split_mgr.mode == "split":
                return _openai_error(409, f"d1-Omni-2B is running in split mode on {split_mgr.advertised_url}")
            return _openai_error(404, f"Model {spec.canonical_id!r} is not enabled on this server")

        if not body.messages:
            return _openai_error(400, "`messages` must be a non-empty list")

        # Determine modalities
        if body.modalities is not None:
            modalities = [m.lower() for m in body.modalities]
        elif body.audio is not None:
            modalities = ["text", "audio"]
        else:
            modalities = ["text"]

        max_tok = body.max_completion_tokens if body.max_completion_tokens is not None else body.max_tokens
        if max_tok is None:
            max_tok = scheduler.max_seq - 1
        max_tok = max(1, min(int(max_tok), scheduler.max_seq - 1))

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()

        gen_req = GenerationRequest(
            req_id=req_id,
            model=spec.canonical_id,
            is_chat=True,
            messages=body.messages,
            tools=body.tools,
            tool_choice=body.tool_choice,
            enable_thinking=_resolve_enable_thinking(body),
            reasoning_effort=_resolve_reasoning_effort(body),
            chat_template_kwargs=body.chat_template_kwargs,
            modalities=modalities,
            use_audio_in_video=body.use_audio_in_video,
            video_fps=body.video_fps,
            video_max_frames=body.video_max_frames,
            sampling=SamplingParams(
                max_tokens=max_tok,
                temperature=float(body.temperature),
                top_p=float(body.top_p),
                top_k=int(body.top_k),
                min_p=float(body.min_p),
                repetition_penalty=float(body.repetition_penalty),
                frequency_penalty=float(body.frequency_penalty),
                presence_penalty=float(body.presence_penalty),
                stop=_normalize_stop(body.stop),
                seed=body.seed,
                audio_temperature=float(body.audio_temperature),
                audio_repetition_penalty=float(body.audio_repetition_penalty),
            ),
            loop=loop,
            out_queue=out_q,
        )
        scheduler.submit(gen_req)

        if body.stream:
            include_usage = bool((body.stream_options or {}).get("include_usage", False))

            async def event_stream():
                sent_role = False
                try:
                    while True:
                        if await raw_request.is_disconnected():
                            gen_req.cancel_event.set()
                            break
                        ev = await out_q.get()
                        if ev.kind == "error":
                            err_payload = {"error": {"message": ev.error, "type": "server_error"}}
                            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            return
                        if not sent_role:
                            sent_role = True
                            init_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": spec.canonical_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(init_chunk, ensure_ascii=False)}\n\n"

                        if ev.kind == "delta":
                            delta: dict[str, Any] = {}
                            if ev.reasoning_content:
                                delta["reasoning_content"] = ev.reasoning_content
                            if ev.content:
                                delta["content"] = ev.content
                            if ev.tool_calls:
                                delta["tool_calls"] = ev.tool_calls
                            if delta:
                                chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": spec.canonical_id,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif ev.kind == "done":
                            if ev.audio_wav_b64 is not None:
                                aud_chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": spec.canonical_id,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "audio": {
                                                "id": ev.audio_id,
                                                "expires_at": created + 3600,
                                                "data": ev.audio_wav_b64,
                                                "transcript": ev.audio_transcript or "",
                                            }
                                        },
                                        "finish_reason": None,
                                    }],
                                }
                                yield f"data: {json.dumps(aud_chunk, ensure_ascii=False)}\n\n"
                            fin_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": spec.canonical_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": ev.finish_reason}],
                            }
                            yield f"data: {json.dumps(fin_chunk, ensure_ascii=False)}\n\n"
                            if include_usage:
                                u_chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": spec.canonical_id,
                                    "choices": [],
                                    "usage": _build_usage(ev.prompt_tokens, ev.completion_tokens, ev.cached_tokens),
                                }
                                yield f"data: {json.dumps(u_chunk, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            return
                finally:
                    gen_req.cancel_event.set()

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # Non-streaming response
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_all: list[dict[str, Any]] = []
        done_ev = None
        while True:
            ev = await out_q.get()
            if ev.kind == "error":
                return _openai_error(400, ev.error or "Generation failed")
            if ev.kind == "delta":
                if ev.content:
                    content_parts.append(ev.content)
                if ev.reasoning_content:
                    reasoning_parts.append(ev.reasoning_content)
                if ev.tool_calls:
                    tool_calls_all.extend(ev.tool_calls)
            elif ev.kind == "done":
                done_ev = ev
                break

        content_str = "".join(content_parts)
        reasoning_str = "".join(reasoning_parts)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None if (tool_calls_all and not content_str) else content_str,
        }
        if reasoning_str:
            message["reasoning_content"] = reasoning_str
        if tool_calls_all:
            # Strip streaming-only `index` key in non-streaming tool_calls for strict OpenAI compliance
            message["tool_calls"] = [
                {"id": tc["id"], "type": tc["type"], "function": tc["function"]}
                for tc in tool_calls_all
            ]
        if done_ev.audio_wav_b64 is not None:
            message["audio"] = {
                "id": done_ev.audio_id,
                "expires_at": created + 3600,
                "data": done_ev.audio_wav_b64,
                "transcript": done_ev.audio_transcript or content_str,
            }

        dec_tps = round(done_ev.completion_tokens / (done_ev.decode_ms / 1000.0), 2) if done_ev.decode_ms > 0 else 0.0
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": spec.canonical_id,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": done_ev.finish_reason,
            }],
            "usage": _build_usage(done_ev.prompt_tokens, done_ev.completion_tokens, done_ev.cached_tokens),
            "xdna_metrics": {
                "prefill_ms": done_ev.prefill_ms,
                "decode_ms": done_ev.decode_ms,
                "decode_tok_s": dec_tps,
            },
        }

    @app.post("/v1/completions")
    async def text_completions(body: CompletionRequest, raw_request: Request):
        try:
            spec = resolve_model_spec(body.model, scheduler.default_model)
        except ValueError as exc:
            return _openai_error(404, str(exc))
        if not scheduler.is_model_allowed(spec.canonical_id):
            if spec.canonical_id == "d1-Omni-2B" and split_mgr is not None and split_mgr.mode == "split":
                return _openai_error(409, f"d1-Omni-2B is running in split mode on {split_mgr.advertised_url}")
            return _openai_error(404, f"Model {spec.canonical_id!r} is not enabled on this server")

        prompt_str = body.prompt[0] if isinstance(body.prompt, list) else body.prompt
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()

        gen_req = GenerationRequest(
            req_id=req_id,
            model=spec.canonical_id,
            is_chat=False,
            raw_prompt=prompt_str,
            sampling=SamplingParams(
                max_tokens=max(1, min(int(body.max_tokens) if body.max_tokens is not None else scheduler.max_seq - 1, scheduler.max_seq - 1)),
                temperature=float(body.temperature),
                top_p=float(body.top_p),
                top_k=int(body.top_k),
                min_p=float(body.min_p),
                repetition_penalty=float(body.repetition_penalty),
                frequency_penalty=float(body.frequency_penalty),
                presence_penalty=float(body.presence_penalty),
                stop=_normalize_stop(body.stop),
                seed=body.seed,
            ),
            loop=loop,
            out_queue=out_q,
        )
        scheduler.submit(gen_req)

        if body.stream:
            include_usage = bool((body.stream_options or {}).get("include_usage", False))

            async def event_stream():
                try:
                    while True:
                        if await raw_request.is_disconnected():
                            gen_req.cancel_event.set()
                            break
                        ev = await out_q.get()
                        if ev.kind == "error":
                            yield f"data: {json.dumps({'error': {'message': ev.error}})}\n\n"
                            yield "data: [DONE]\n\n"
                            return
                        if ev.kind == "delta" and ev.content:
                            chunk = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": spec.canonical_id,
                                "choices": [{"index": 0, "text": ev.content, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif ev.kind == "done":
                            fin = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": spec.canonical_id,
                                "choices": [{"index": 0, "text": "", "finish_reason": ev.finish_reason}],
                            }
                            yield f"data: {json.dumps(fin, ensure_ascii=False)}\n\n"
                            if include_usage:
                                u_chunk = {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": spec.canonical_id,
                                    "choices": [],
                                    "usage": _build_usage(ev.prompt_tokens, ev.completion_tokens, ev.cached_tokens),
                                }
                                yield f"data: {json.dumps(u_chunk, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            return
                finally:
                    gen_req.cancel_event.set()

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        parts: list[str] = []
        done_ev = None
        while True:
            ev = await out_q.get()
            if ev.kind == "error":
                return _openai_error(400, ev.error or "Generation failed")
            if ev.kind == "delta" and ev.content:
                parts.append(ev.content)
            elif ev.kind == "done":
                done_ev = ev
                break

        text_out = (prompt_str if body.echo else "") + "".join(parts)
        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": spec.canonical_id,
            "choices": [{"index": 0, "text": text_out, "finish_reason": done_ev.finish_reason}],
            "usage": _build_usage(done_ev.prompt_tokens, done_ev.completion_tokens, done_ev.cached_tokens),
        }

    async def _execute_decide(body: DecideRequest) -> dict[str, Any] | JSONResponse:
        try:
            spec = resolve_model_spec(body.model or "d1-Omni-2B", "d1-Omni-2B")
        except ValueError as exc:
            return _openai_error(404, str(exc))
        if spec.canonical_id != "d1-Omni-2B":
            return _openai_error(
                400,
                f"Decisions API requires d1-Omni-2B (or aliases 'd1', 'jev-latest'), got {spec.canonical_id!r}",
            )
        if not body.questions:
            return _openai_error(400, "`questions` must be a non-empty object")

        if split_mgr is not None and split_mgr.mode == "split":
            if split_mgr.proxy_decisions:
                return await split_mgr.proxy_post("/api/v1/decide", body.model_dump(exclude_none=True))
            return _openai_error(
                409,
                f"d1-Omni-2B Decisions API is running in split mode on {split_mgr.advertised_url}/api/v1/decide",
            )
        if not scheduler.is_model_allowed("d1-Omni-2B"):
            return _openai_error(404, "d1-Omni-2B is not enabled on this server instance")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        dreq = DecisionRequest(
            req_id=f"dec-{uuid.uuid4().hex[:16]}",
            model=spec.canonical_id,
            state=body.state,
            questions=body.questions,
            media=body.media,
            assets=body.assets,
            score_readout=body.score_readout,
            abstain_below=body.abstain_below,
            set_size=body.set_size,
            loop=loop,
            future=fut,
        )
        scheduler.submit_decision(dreq)
        try:
            return await fut
        except Exception as exc:
            return _openai_error(400, str(exc))

    @app.post("/api/v1/decide")
    @app.post("/v1/decide")
    @app.post("/v1/decisions")
    async def decide_endpoint(body: DecideRequest):
        return await _execute_decide(body)

    @app.post("/api/v1/decide/batch")
    @app.post("/v1/decide/batch")
    async def decide_batch_endpoint(body: DecideBatchRequest):
        if split_mgr is not None and split_mgr.mode == "split":
            if split_mgr.proxy_decisions:
                return await split_mgr.proxy_post("/api/v1/decide/batch", body.model_dump(exclude_none=True))
            return _openai_error(
                409,
                f"d1-Omni-2B Decisions API is running in split mode on {split_mgr.advertised_url}/api/v1/decide/batch",
            )
        results = []
        for item in body.requests:
            merged = DecideRequest(
                model=item.model or body.model or "d1-Omni-2B",
                state=item.state,
                questions=item.questions,
                assets=item.assets,
                media=item.media,
                score_readout=body.score_readout or item.score_readout,
                abstain_below=body.abstain_below if body.abstain_below is not None else item.abstain_below,
                set_size=body.set_size if body.set_size is not None else item.set_size,
            )
            res = await _execute_decide(merged)
            if isinstance(res, JSONResponse):
                return res
            results.append(res)
        return {"object": "list", "model": "d1-Omni-2B", "results": results}

    return app


def main() -> None:
    default_repo_root = os.path.dirname(os.path.abspath(_SRC_DIR))
    ap = argparse.ArgumentParser(description="HTR-XDNA Server: OpenAI-compatible Multimodal + Decisions API Server (AMD XDNA2 NPU)")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8098, help="Bind port (default: 8098)")
    ap.add_argument("--model", default="LFM3-Omni-2B", help="Default model (LFM3-Omni-2B | LFM3-1.7B | d1-Omni-2B)")
    ap.add_argument("--repo-root", default=default_repo_root, help="htr-xdna-server root directory (auto-detected)")
    ap.add_argument("--models-dir", default=None, help="Directory holding SO4-3.00 checkpoints (default: <repo-root>/models)")
    ap.add_argument("--model-dir", default=None, help="Load a single custom SO4-3.00 checkpoint directory directly")
    ap.add_argument("--max-seq", type=int, default=8192, help="Max context length per sequence (default: 8192)")
    ap.add_argument("--max-batch", type=int, default=8, help="Max concurrent sequences in continuous batch (1..8)")
    ap.add_argument("--kv-blocks", type=int, default=2048, help="Total 16-token KV pool blocks (default: 2048 = 32768 tok, ~377 MiB in int8)")
    ap.add_argument("--kv-dtype", choices=["int8", "bf16"], default="int8", help="Paged KV cache dtype: int8 (1.91x smaller, -0.001 PPL delta) or bf16 (default: int8)")
    ap.add_argument("--no-auto-swap", action="store_true", help="Disable automatic 3-way model hot-swapping")
    ap.add_argument("--max-resident", type=int, default=1, help="Max NPU engines kept resident simultaneously (1=low-RAM ~60ms warm-swap; 3=<1ms instant swap keeping prefix caches)")
    ap.add_argument("--no-warm-mm", action="store_true", help="Unload inactive Omni multimodal towers on swap to minimize CPU RAM")
    ap.add_argument("--preload-all", action="store_true", help="Pre-warm all available models at startup for fast first hot-swap")
    ap.add_argument("--no-spec", action="store_true", help="Disable single-sequence lossless M=8 speculative decode")
    ap.add_argument("--dspark-dir", default=None, help="Path to LFM3-1.7B-DSpark SO4-K5 draft checkpoint (auto-detected if present)")
    ap.add_argument("--no-dspark", action="store_true", help="Disable DSpark neural drafter (keep n-gram spec decode only)")
    ap.add_argument("--models", default=None, help="Comma-separated allowlist of models to serve (e.g. LFM3-Omni-2B,LFM3-1.7B)")
    ap.add_argument("--exclude-models", default=None, help="Comma-separated models to exclude (e.g. d1-Omni-2B)")
    ap.add_argument("--decisions-mode", choices=["combined", "split"], default="combined", help="Host d1-Omni-2B in-process ('combined') or on a separate server instance ('split')")
    ap.add_argument("--decisions-host", default=None, help="Bind host for split d1-Omni-2B server (default: same as --host)")
    ap.add_argument("--decisions-port", type=int, default=8099, help="Bind port for split d1-Omni-2B server (default: 8099)")
    ap.add_argument("--decisions-kv-blocks", type=int, default=512, help="KV blocks for split d1-Omni-2B server (default: 512)")
    ap.add_argument("--decisions-max-seq", type=int, default=4096, help="Max sequence length for split d1-Omni-2B server (default: 4096)")
    ap.add_argument("--no-decisions-proxy", action="store_true", help="In split mode, return 409 on :8098/api/v1/decide instead of proxying to --decisions-port")
    ap.add_argument("--decisions-child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    allowed_models: list[str] | None = None
    if args.models:
        allowed_models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.exclude_models:
        excluded = {resolve_model_spec(m.strip()).canonical_id for m in args.exclude_models.split(",") if m.strip()}
        base = allowed_models if allowed_models is not None else [s.canonical_id for s in MODEL_SPECS]
        allowed_models = [m for m in base if resolve_model_spec(m).canonical_id not in excluded]
    if args.decisions_mode == "split" and not args.decisions_child:
        base = allowed_models if allowed_models is not None else [s.canonical_id for s in MODEL_SPECS]
        allowed_models = [m for m in base if resolve_model_spec(m).canonical_id != "d1-Omni-2B"]

    dspark_dir = None
    if not args.no_spec and not args.no_dspark:
        if args.dspark_dir:
            dspark_dir = args.dspark_dir
        else:
            # Auto-detect calibrated LFM3-1.7B-DSpark-so4-v2 sibling checkpoint
            cands = []
            if args.model_dir:
                cands.append(os.path.join(os.path.abspath(args.model_dir), "dspark"))
                cands.append(os.path.join(os.path.dirname(os.path.abspath(args.model_dir)), "LFM3-1.7B-DSpark-so4-v2"))
            if args.models_dir:
                cands.append(os.path.join(os.path.abspath(args.models_dir), "LFM3-1.7B-HTR-SO4", "dspark"))
                cands.append(os.path.join(os.path.abspath(args.models_dir), "LFM3-1.7B-DSpark-so4-v2"))
            cands.append(os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "LFM3-1.7B-DSpark-so4-v2"))
            for c in cands:
                if os.path.exists(os.path.join(c, "manifest_dspark_so4.json")):
                    dspark_dir = c
                    break

    sched = EngineScheduler(
        repo_root=args.repo_root,
        models_dir=args.models_dir,
        model_dir=args.model_dir,
        default_model=args.model,
        max_seq=args.max_seq,
        max_batch=args.max_batch,
        num_kv_blocks=args.kv_blocks,
        kv_dtype=args.kv_dtype,
        auto_swap=not args.no_auto_swap,
        enable_spec=not args.no_spec,
        enable_dspark=not args.no_dspark,
        dspark_dir=dspark_dir,
        max_resident=args.max_resident,
        warm_mm=not args.no_warm_mm,
        preload_all=args.preload_all,
        allowed_models=allowed_models,
    )
    split_mgr = DecisionsSplitManager(
        sched,
        initial_mode=args.decisions_mode,
        decisions_host=args.decisions_host or args.host,
        decisions_port=args.decisions_port,
        proxy_decisions=not args.no_decisions_proxy,
        decisions_kv_blocks=args.decisions_kv_blocks,
        decisions_max_seq=args.decisions_max_seq,
        is_child=args.decisions_child,
    )
    app = create_app(sched, split_mgr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
