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
import json
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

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
    max_tokens: int = 256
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


def create_app(scheduler: EngineScheduler) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        scheduler.start()
        try:
            yield
        finally:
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
        return scheduler.health()

    @app.get("/v1/models")
    async def list_models():
        created = int(scheduler.start_time)
        data = []
        active_id = scheduler.active_spec.canonical_id if scheduler.active_spec else scheduler.default_model
        for sp in MODEL_SPECS:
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
            max_tok = 512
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
                max_tokens=max(1, min(int(body.max_tokens), scheduler.max_seq - 1)),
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
    args = ap.parse_args()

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
        max_resident=args.max_resident,
        warm_mm=not args.no_warm_mm,
        preload_all=args.preload_all,
    )
    app = create_app(sched)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
