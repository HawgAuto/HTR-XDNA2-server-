#!/usr/bin/env python3
"""
Model-Agnostic Chat Protocol, Multimodal Prompt Builder & Streaming Thinking/Tool-Call Parser
for HTR-XDNA Server (LFM3, LFM3-Omni, d1-Omni, Inkling-2, Qwen4, Spark-X2.6, and standard HF models).

Handles:
  - Dynamic loading of per-model `chat_template.jinja` / `tokenizer_config.json` + special token IDs
    (with LFM3 built-in fallback for checkpoints that omit a template file)
  - OpenAI multimodal content normalization (image_url, video_url, input_audio, audio_url)
  - Exact media placeholder expansion + embedding scatter + per-block SHA tags for Radix Prefix Caching
  - Streaming & non-streaming `<think>...</think>` -> `reasoning_content` + `<tool_call>` -> OpenAI `tool_calls`
    (supports XML `<function=...><parameter=...>`, Spark/GLM `<arg_key>/<arg_value>`, and JSON formats)
"""
from __future__ import annotations

import copy
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import jinja2
import jinja2.ext
import numpy as np
from tokenizers import Tokenizer


# Legacy LFM3 / LFM3-Omni / d1-Omni default token IDs (kept for backwards compatibility;
# new code should resolve IDs dynamically via ChatProtocol.from_model_dir / from_tokenizer).
TOK_PAD          = 124893
TOK_BOS          = 124894  # <|startoftext|>
TOK_EOS          = 124895  # <|endoftext|>
TOK_IM_START     = 124899  # <|im_start|>
TOK_IM_END       = 124900  # <|im_end|>
TOK_THINK_OPEN   = 124901  # <think>
TOK_THINK_CLOSE  = 124902  # </think>
TOK_VISION_START = 125009  # <|vision_start|>
TOK_VISION_END   = 125010  # <|vision_end|>
TOK_AUDIO_START  = 125012  # <|audio_start|>
TOK_TEXT_START   = 125013  # <|text_start|>
TOK_TEXT_END     = 125014  # <|text_end|>
TOK_MIXED_START  = 125015  # <|mixed_start|>
TOK_MIXED_END    = 125016  # <|mixed_end|>
TOK_VIDEO        = 125029  # <|video|>
TOK_IMAGE        = 125030  # <|image|>
TOK_AUDIO        = 125031  # <|audio|>
TOK_AUDIO_OUT    = 125032  # <|audio_out|>

OMNI_PLACEHOLDER_IDS = [TOK_AUDIO, TOK_AUDIO_OUT, TOK_IMAGE, TOK_VIDEO]


class _NoopGenerationExtension(jinja2.ext.Extension):
    """Handles HuggingFace's `{% generation %}...{% endgeneration %}` block tag cleanly in vanilla Jinja2."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return body


# Built-in LFM3 chat template (matches LiquidAI/LFM3-1.7B/chat_template.jinja + audio placeholder support)
LFM3_CHAT_TEMPLATE = r'''{{- bos_token -}}
{%- set preserve_thinking = preserve_thinking | default(false) -%}
{%- set enable_thinking = enable_thinking | default(true) -%}
{%- set emit_thinking_prefix = emit_thinking_prefix | default(true) -%}

{%- macro render_value(v) -%}
    {%- if v is string -%}
        {{- v -}}
    {%- elif v is boolean -%}
        {{- "true" if v else "false" -}}
    {%- elif v is none -%}
        {{- "null" -}}
    {%- elif v is mapping or (v is sequence and v is not string) -%}
        {{- v | tojson -}}
    {%- else -%}
        {{- v -}}
    {%- endif -%}
{%- endmacro -%}

{%- macro parse_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is mapping and content.get("type") == "image" -%}
        {{- "<|vision_start|><|image|><|vision_end|>" -}}
    {%- elif content is mapping and content.get("type") == "video" -%}
        {{- "<|vision_start|><|video|><|vision_end|>" -}}
    {%- elif content is mapping and content.get("type") == "audio" -%}
        {{- "<|vision_start|><|audio|><|vision_end|>" -}}
    {%- elif content is mapping and content.get("type") == "text" -%}
        {{- (content.get("text") or "") | string -}}
    {%- elif content is mapping -%}
        {{- content | tojson -}}
    {%- elif content is iterable -%}
        {%- set _ns = namespace(result="") -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {%- set _ns.result = _ns.result + item -%}
            {%- elif item is mapping and item.get("type") == "image" -%}
                {%- set _ns.result = _ns.result + "<|vision_start|><|image|><|vision_end|>" -%}
            {%- elif item is mapping and item.get("type") == "video" -%}
                {%- set _ns.result = _ns.result + "<|vision_start|><|video|><|vision_end|>" -%}
            {%- elif item is mapping and item.get("type") == "audio" -%}
                {%- set _ns.result = _ns.result + "<|vision_start|><|audio|><|vision_end|>" -%}
            {%- elif item is mapping and item.get("type") == "text" -%}
                {%- set _ns.result = _ns.result + ((item.get("text") or "") | string) -%}
            {%- else -%}
                {%- set _ns.result = _ns.result + (item | tojson) -%}
            {%- endif -%}
        {%- endfor -%}
        {{- _ns.result -}}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if not loop.first -%}{{- "\n\n" -}}{%- endif -%}
        {%- set func = tool_call["function"] if "function" in tool_call else tool_call -%}
        {%- set func_args = func.get("arguments") -%}
        {%- if func_args is string and (func_args | trim) not in ["", "{}", "null"] -%}
            {{- raise_exception("Tool call arguments must be a mapping") -}}
        {%- endif -%}
        {{- "<tool_call>\n<function=" + func["name"] + ">\n" -}}
        {%- if func_args is mapping -%}
            {%- for arg_name, arg_value in func_args.items() -%}
                {{- "<parameter=" + arg_name + ">\n" + render_value(arg_value) + "\n</parameter>\n" -}}
            {%- endfor -%}
        {%- endif -%}
        {{- "</function>\n</tool_call>" -}}
    {%- endfor -%}
{%- endmacro -%}

{%- macro tool_to_json(tool) -%}
    {%- set fn = tool.function if tool.function is defined else tool -%}
    {%- set ns_t = namespace(first=true) -%}
    {{- "{" -}}
    {%- for k, v in fn.items() -%}
        {%- if k != "defer_loading" -%}
            {%- if not ns_t.first -%}{{- ", " -}}{%- endif -%}
            {%- set ns_t.first = false -%}
            {{- k | tojson -}}{{- ": " -}}{{- v | tojson -}}
        {%- endif -%}
    {%- endfor -%}
    {{- "}" -}}
{%- endmacro -%}

{%- macro render_tool_response(content) -%}
    {%- if content is string and "<tool_response>" in content -%}
        {{- content -}}
    {%- else -%}
        {{- "<tool_response>\n" -}}
        {%- if content is string -%}
            {{- content -}}
        {%- elif content is mapping -%}
            {{- parse_content(content) -}}
        {%- elif content is iterable -%}
            {%- for item in content -%}
                {%- if not loop.first -%}{{- "\n" -}}{%- endif -%}
                {{- parse_content(item) -}}
            {%- endfor -%}
        {%- elif content is not none -%}
            {{- content | tojson -}}
        {%- endif -%}
        {{- "\n</tool_response>" -}}
    {%- endif -%}
{%- endmacro -%}

{%- set ns = namespace(system_prompt="", last_user_index=-1) -%}
{%- if messages and messages[0]["role"] == "system" -%}
    {%- if messages[0].get("content") -%}
        {%- set ns.system_prompt = parse_content(messages[0]["content"]) -%}
    {%- endif -%}
    {%- set messages = messages[1:] -%}
{%- endif -%}
{%- if tools -%}
    {%- set tools_ns = namespace(lines=[]) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set _dyn = (fn.defer_loading is defined and fn.defer_loading) or (tool.defer_loading is defined and tool.defer_loading) -%}
        {%- if not _dyn -%}
            {%- set tools_ns.lines = tools_ns.lines + [tool_to_json(fn)] -%}
        {%- endif -%}
    {%- endfor -%}
    {%- if tools_ns.lines -%}
        {%- set ns.system_prompt = ns.system_prompt + ("\n\n" if ns.system_prompt else "") + "<tools>\n" + (tools_ns.lines | join("\n")) + "\n</tools>" -%}
    {%- endif -%}
{%- endif -%}
{%- if ns.system_prompt -%}
    {{- "<|im_start|>system\n" + ns.system_prompt + "<|im_end|>\n" -}}
{%- endif -%}
{%- for message in messages -%}
    {%- if message["role"] == "user" -%}
        {%- set ns.last_user_index = loop.index0 -%}
    {%- endif -%}
{%- endfor -%}
{%- for message in messages -%}
    {{- "<|im_start|>" + message.role + "\n" -}}
    {%- if message.role == "assistant" -%}
        {%- set thinking = message.thinking if message.thinking is defined else (message.reasoning if message.reasoning is defined else message.get("reasoning_content")) -%}
        {%- set keep_thinking = preserve_thinking or loop.index0 > ns.last_user_index -%}
        {%- set content = parse_content(message.content) if message.get("content") else "" -%}
        {%- if emit_thinking_prefix -%}
            {%- if thinking and keep_thinking -%}
                {{- "<think>" + thinking + "</think>" -}}
            {%- elif keep_thinking and "</think>" not in content -%}
                {{- "<think></think>" -}}
            {%- elif not keep_thinking -%}
                {%- if "</think>" in content -%}
                    {%- set content = content.split("</think>")[-1] | trim -%}
                {%- endif -%}
                {{- "<think></think>" -}}
            {%- endif -%}
        {%- endif -%}
        {{- content -}}
        {%- if message.get("tool_calls") -%}
            {{- render_tool_calls(message.tool_calls) -}}
        {%- endif -%}
        {{- "<|im_end|>\n" -}}
    {%- elif message.role == "tool" -%}
        {{- render_tool_response("" if message.get("content") is none else message.get("content")) -}}
        {{- "<|im_end|>\n" -}}
    {%- else -%}
        {%- if message.get("content") -%}
            {{- parse_content(message["content"]) -}}
        {%- endif -%}
        {{- "<|im_end|>\n" -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- "<|im_start|>assistant\n" -}}
    {%- if mode_prefix -%}
        {{- mode_prefix -}}
    {%- elif emit_thinking_prefix -%}
        {%- if enable_thinking -%}
            {{- "<think>" -}}
        {%- else -%}
            {{- "<think></think>" -}}
        {%- endif -%}
    {%- endif -%}
{%- endif -%}'''


def _raise_exc(msg: str):
    raise ValueError(msg)


def _tojson_filter(obj: Any, **kwargs: Any) -> str:
    kwargs.setdefault("ensure_ascii", False)
    return json.dumps(obj, **kwargs)


_JINJA_ENV = jinja2.Environment(
    extensions=[_NoopGenerationExtension],
    trim_blocks=False,
    lstrip_blocks=False,
    autoescape=False,
)
_JINJA_ENV.globals["raise_exception"] = _raise_exc
_JINJA_ENV.filters["tojson"] = _tojson_filter
_COMPILED_TEMPLATE = _JINJA_ENV.from_string(LFM3_CHAT_TEMPLATE)


_KNOWN_STOP_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<｜end▁of▁sentence｜>",
    "<|eot_id|>",
    "<|content_model_end_sampling|>",
    "<|end_turn|>",
    "<end_of_turn>",
)

_KNOWN_BOUNDARY_TOKENS = _KNOWN_STOP_TOKENS + (
    "<|vision_end|>",
    "<|end_message|>",
)


def _read_json_if_exists(path: str) -> dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_tok_str(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        content = val.get("content")
        if isinstance(content, str):
            return content
    return ""


def _extract_int_ids(val: Any) -> list[int]:
    if isinstance(val, bool) or val is None:
        return []
    if isinstance(val, int):
        return [val]
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val if isinstance(x, int) and not isinstance(x, bool)]
    return []


def _extract_chat_template_from_tc(tc: dict[str, Any]) -> str | None:
    tpl = tc.get("chat_template")
    if isinstance(tpl, str) and tpl.strip():
        return tpl
    if isinstance(tpl, list):
        for entry in tpl:
            if isinstance(entry, dict) and entry.get("name") == "default" and isinstance(entry.get("template"), str):
                return entry["template"]
        for entry in tpl:
            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                return entry["template"]
    return None


@dataclass
class ChatProtocol:
    """Per-model chat template & special-token configuration resolved dynamically from model files."""
    template: jinja2.Template
    template_source: str = "builtin_lfm3_fallback"
    bos_token: str = ""
    eos_token: str = ""
    bos_id: int | None = None
    eos_id: int | None = None
    pad_id: int | None = None
    stop_ids: set[int] = field(default_factory=set)
    boundary_ids: set[int] = field(default_factory=set)
    text_end_id: int | None = None
    vision_end_id: int | None = None
    audio_start_id: int | None = None
    mixed_start_id: int | None = None
    image_id: int | None = None
    video_id: int | None = None
    audio_id: int | None = None
    audio_out_id: int | None = None
    special_strip_tags: tuple[str, ...] = field(default_factory=tuple)
    think_open: str = "<think>"
    think_close: str = "</think>"
    tool_open: str = "<tool_call>"
    tool_close: str = "</tool_call>"
    template_has_mode_prefix: bool = False
    template_has_emit_thinking_prefix: bool = False

    @property
    def omni_placeholder_ids(self) -> tuple[int, ...]:
        return tuple(
            tid for tid in (self.audio_id, self.audio_out_id, self.image_id, self.video_id)
            if tid is not None
        )

    def stop_ids_for_mode(self, output_mode: str = "text") -> set[int]:
        ids = set(self.stop_ids)
        if self.text_end_id is not None:
            if output_mode == "text":
                ids.add(self.text_end_id)
            else:
                ids.discard(self.text_end_id)
        return ids

    def suppress_ids_for_mode(self, output_mode: str = "text", is_omni: bool = False) -> list[int]:
        if not is_omni:
            return []
        ids = list(self.omni_placeholder_ids)
        if output_mode == "text":
            for tid in (self.mixed_start_id, self.audio_start_id):
                if tid is not None and tid not in ids:
                    ids.append(tid)
        return ids

    def make_parser(
        self,
        started_in_thinking: bool = False,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
    ) -> "StreamingResponseParser":
        return StreamingResponseParser(
            started_in_thinking=started_in_thinking,
            tool_schemas=tool_schemas,
            special_strip_tags=self.special_strip_tags or None,
            think_open=self.think_open,
            think_close=self.think_close,
            tool_open=self.tool_open,
            tool_close=self.tool_close,
        )

    def build_chat_prompt(self, **kwargs: Any) -> "PreparedPrompt":
        kwargs["protocol"] = self
        return build_chat_prompt(**kwargs)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Tokenizer,
        template_str: str | None = None,
        template_source: str | None = None,
        config: dict[str, Any] | None = None,
        tokenizer_config: dict[str, Any] | None = None,
        generation_config: dict[str, Any] | None = None,
    ) -> "ChatProtocol":
        cfg = config or {}
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        tc = tokenizer_config or {}
        gc = generation_config or {}

        if template_str is None:
            tc_tpl = _extract_chat_template_from_tc(tc)
            if tc_tpl:
                template_str = tc_tpl
                template_source = template_source or "tokenizer_config.json"
            else:
                template_str = LFM3_CHAT_TEMPLATE
                template_source = template_source or "builtin_lfm3_fallback"
        else:
            template_source = template_source or "custom"

        compiled = _COMPILED_TEMPLATE if template_str is LFM3_CHAT_TEMPLATE else _JINJA_ENV.from_string(template_str)

        def _tid(tok_s: str | None) -> int | None:
            if not tok_s:
                return None
            return tokenizer.token_to_id(tok_s)

        bos_token = _extract_tok_str(tc.get("bos_token"))
        eos_token = _extract_tok_str(tc.get("eos_token"))
        pad_token = _extract_tok_str(tc.get("pad_token"))

        # Collect EOS IDs from config.json, text_config, generation_config.json, and tokenizer_config.json
        eos_candidates: list[int] = []
        for raw in (
            cfg.get("eos_token_id"),
            text_cfg.get("eos_token_id"),
            gc.get("eos_token_id"),
        ):
            for x in _extract_int_ids(raw):
                if x not in eos_candidates:
                    eos_candidates.append(x)
        eos_from_tok = _tid(eos_token)
        if eos_from_tok is not None and eos_from_tok not in eos_candidates:
            eos_candidates.insert(0, eos_from_tok)
        eos_id = eos_candidates[0] if eos_candidates else None
        if not eos_token and eos_id is not None:
            eos_token = tokenizer.id_to_token(eos_id) or ""

        # Resolve BOS carefully: only treat bos_id as active when tokenizer_config defines bos_token
        # or config defines a bos_token_id distinct from eos_id (e.g., Qwen4 sets bos_token=None, bos_token_id==eos).
        bos_id = _tid(bos_token)
        if bos_id is None and not tc.get("bos_token") and "bos_token" not in tc:
            cfg_bos = _extract_int_ids(cfg.get("bos_token_id")) or _extract_int_ids(text_cfg.get("bos_token_id"))
            if cfg_bos and cfg_bos[0] not in eos_candidates:
                bos_id = cfg_bos[0]
                bos_token = tokenizer.id_to_token(bos_id) or ""
        if not bos_token and bos_id is not None:
            bos_token = tokenizer.id_to_token(bos_id) or ""

        pad_id = _tid(pad_token)
        if pad_id is None:
            cfg_pad = _extract_int_ids(cfg.get("pad_token_id")) or _extract_int_ids(text_cfg.get("pad_token_id"))
            if cfg_pad:
                pad_id = cfg_pad[0]

        stop_ids: set[int] = set(eos_candidates)
        for tok_s in _KNOWN_STOP_TOKENS:
            tid = _tid(tok_s)
            if tid is not None:
                stop_ids.add(tid)

        text_end_id = _tid("<|text_end|>")
        vision_end_id = _tid("<|vision_end|>")
        audio_start_id = _tid("<|audio_start|>")
        mixed_start_id = _tid("<|mixed_start|>")
        image_id = _tid("<|image|>")
        video_id = _tid("<|video|>")
        audio_id = _tid("<|audio|>")
        audio_out_id = _tid("<|audio_out|>")

        boundary_ids: set[int] = set(stop_ids)
        for tok_s in _KNOWN_BOUNDARY_TOKENS:
            tid = _tid(tok_s)
            if tid is not None:
                boundary_ids.add(tid)

        strip_tags: list[str] = list(_SPECIAL_STRIP_TAGS)
        for s in (bos_token, eos_token):
            if s and s not in strip_tags:
                strip_tags.append(s)

        return cls(
            template=compiled,
            template_source=template_source,
            bos_token=bos_token,
            eos_token=eos_token,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            stop_ids=stop_ids,
            boundary_ids=boundary_ids,
            text_end_id=text_end_id,
            vision_end_id=vision_end_id,
            audio_start_id=audio_start_id,
            mixed_start_id=mixed_start_id,
            image_id=image_id,
            video_id=video_id,
            audio_id=audio_id,
            audio_out_id=audio_out_id,
            special_strip_tags=tuple(strip_tags),
            template_has_mode_prefix=("mode_prefix" in template_str),
            template_has_emit_thinking_prefix=("emit_thinking_prefix" in template_str),
        )

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str,
        tokenizer: Tokenizer | None = None,
        config: dict[str, Any] | None = None,
    ) -> "ChatProtocol":
        if tokenizer is None:
            tok_path = os.path.join(model_dir, "tokenizer.json")
            if not os.path.isfile(tok_path):
                alt = os.path.join(model_dir, "tokenizer-compat", "tokenizer.json")
                if os.path.isfile(alt):
                    tok_path = alt
            tokenizer = Tokenizer.from_file(tok_path)

        cfg = config if config is not None else _read_json_if_exists(os.path.join(model_dir, "config.json"))
        if not cfg:
            manifest = _read_json_if_exists(os.path.join(model_dir, "manifest_so4.json"))
            if isinstance(manifest.get("config"), dict):
                cfg = manifest["config"]
        tc = _read_json_if_exists(os.path.join(model_dir, "tokenizer_config.json"))
        gc = _read_json_if_exists(os.path.join(model_dir, "generation_config.json"))

        jinja_path = os.path.join(model_dir, "chat_template.jinja")
        template_str: str | None = None
        template_source: str | None = None
        if os.path.isfile(jinja_path):
            with open(jinja_path, encoding="utf-8") as f:
                template_str = f.read()
            template_source = "chat_template.jinja"

        return cls.from_tokenizer(
            tokenizer=tokenizer,
            template_str=template_str,
            template_source=template_source,
            config=cfg,
            tokenizer_config=tc,
            generation_config=gc,
        )


@dataclass
class PreparedPrompt:
    token_ids: list[int]
    inputs_embeds: np.ndarray | None  # [M, H] float32 if multimodal, else None (engine embeds token_ids)
    block_media_tags: dict[int, str]  # block_idx -> deterministic media tag string for RadixPrefixCache
    started_in_thinking: bool         # True if prompt ends with `<think>`
    output_mode: str                  # "text" | "interleaved" | "audio"
    tool_schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    prompt_text: str = ""


@dataclass
class _MediaItem:
    kind: str  # "image" | "video" | "audio"
    source: str | bytes
    opts: dict[str, Any] = field(default_factory=dict)


def _normalize_messages_and_extract_media(
    raw_messages: list[dict[str, Any]],
    tool_choice: Any = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, list[_MediaItem]]:
    """
    Normalizes OpenAI chat messages into LFM3 template structure:
      - Merges leading system/developer messages
      - Parses assistant tool_calls[*].function.arguments JSON strings -> dicts
      - Extracts image_url, video_url, input_audio, audio_url into ordered _MediaItem list
      - Handles tool_choice ("none", "auto", "required", {"type":"function", "function":{"name":...}})
    """
    media: list[_MediaItem] = []
    sys_parts: list[str] = []
    norm_msgs: list[dict[str, Any]] = []

    def convert_part(part: Any) -> dict[str, Any] | None:
        if isinstance(part, str):
            return {"type": "text", "text": part}
        if not isinstance(part, dict):
            return {"type": "text", "text": str(part)}
        ptype = part.get("type", "text")
        if ptype in ("text", "input_text"):
            return {"type": "text", "text": str(part.get("text", ""))}
        if ptype in ("image_url", "image", "input_image"):
            src = part.get("image_url") if "image_url" in part else part.get("image") or part.get("url")
            if isinstance(src, dict):
                src = src.get("url") or src.get("path") or ""
            media.append(_MediaItem("image", str(src)))
            return {"type": "image"}
        if ptype in ("video_url", "video"):
            vinfo = part.get("video_url") if "video_url" in part else part.get("video") or part.get("url")
            opts: dict[str, Any] = {}
            if isinstance(vinfo, dict):
                src = vinfo.get("url") or vinfo.get("path") or ""
                for k in ("fps", "max_frames", "use_audio", "use_audio_in_video"):
                    if k in vinfo:
                        opts[k] = vinfo[k]
            else:
                src = str(vinfo)
            for k in ("fps", "max_frames", "use_audio", "use_audio_in_video"):
                if k in part:
                    opts[k] = part[k]
            media.append(_MediaItem("video", str(src), opts))
            return {"type": "video"}
        if ptype in ("input_audio", "audio_url", "audio"):
            ainfo = part.get("input_audio") or part.get("audio_url") or part.get("audio") or part.get("url")
            fmt = "wav"
            if isinstance(ainfo, dict):
                src = ainfo.get("data") or ainfo.get("url") or ainfo.get("path") or ""
                fmt = ainfo.get("format", "wav")
            else:
                src = str(ainfo)
            media.append(_MediaItem("audio", str(src), {"format": fmt}))
            return {"type": "audio"}
        # Fallback: preserve unknown dict as text
        return {"type": "text", "text": json.dumps(part, ensure_ascii=False)}

    for msg in raw_messages:
        role = msg.get("role", "user")
        if role == "developer":
            role = "system"
        content = msg.get("content")
        if role == "system" and not norm_msgs:
            if isinstance(content, str):
                if content:
                    sys_parts.append(content)
            elif isinstance(content, list):
                txt = "".join(
                    (p if isinstance(p, str) else str(p.get("text", "")))
                    for p in content
                    if isinstance(p, str) or (isinstance(p, dict) and p.get("type") in ("text", "input_text"))
                )
                if txt:
                    sys_parts.append(txt)
            continue

        m_copy: dict[str, Any] = {"role": role}
        if isinstance(content, list):
            parts = []
            for p in content:
                cp = convert_part(p)
                if cp is not None:
                    parts.append(cp)
            m_copy["content"] = parts
        elif content is None:
            m_copy["content"] = ""
        else:
            m_copy["content"] = content

        if role == "assistant":
            for rk in ("reasoning_content", "reasoning", "thinking"):
                if msg.get(rk):
                    m_copy["reasoning_content"] = str(msg[rk])
                    break
            tcs = msg.get("tool_calls")
            if tcs:
                parsed_tcs = []
                for tc in tcs:
                    tc_c = copy.deepcopy(tc)
                    fn = tc_c.get("function", tc_c)
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if not s or s == "null":
                            fn["arguments"] = {}
                        else:
                            try:
                                loaded = json.loads(s)
                                fn["arguments"] = loaded if isinstance(loaded, dict) else {"value": loaded}
                            except Exception:
                                fn["arguments"] = {"raw": args}
                    elif args is None:
                        fn["arguments"] = {}
                    parsed_tcs.append(tc_c)
                m_copy["tool_calls"] = parsed_tcs
        elif role == "tool":
            if msg.get("tool_call_id"):
                m_copy["tool_call_id"] = msg["tool_call_id"]
            if msg.get("name"):
                m_copy["name"] = msg["name"]

        norm_msgs.append(m_copy)

    # Apply tool_choice
    effective_tools = copy.deepcopy(tools) if tools else None
    if tool_choice == "none":
        effective_tools = None
    elif tool_choice == "required" and effective_tools:
        sys_parts.append("You must respond by calling one or more of the provided tools.")
    elif isinstance(tool_choice, dict) and effective_tools:
        fn_spec = tool_choice.get("function") or {}
        req_name = fn_spec.get("name") or tool_choice.get("name")
        if req_name:
            filtered = [
                t for t in effective_tools
                if (t.get("function", t)).get("name") == req_name
            ]
            if filtered:
                effective_tools = filtered
            sys_parts.append(f"You must call the `{req_name}` tool to answer the user's request.")

    if sys_parts:
        norm_msgs.insert(0, {"role": "system", "content": "\n\n".join(sys_parts)})

    return norm_msgs, effective_tools, media


def _extract_tool_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    if not tools:
        return schemas
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        name = fn.get("name")
        if name:
            params = fn.get("parameters") or {}
            schemas[name] = params.get("properties") or {}
    return schemas


def build_chat_prompt(
    messages: list[dict[str, Any]],
    tokenizer: Tokenizer,
    embed_fn,  # callable(token_ids: list[int]) -> np.ndarray [M, H] float32
    omni_runtime=None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    enable_thinking: bool | None = None,
    is_omni_model: bool = False,
    output_mode: str = "text",  # "text" | "interleaved" | "audio"
    use_audio_in_video: bool = False,
    video_fps: float = 2.0,
    video_max_frames: int = 16,
    protocol: ChatProtocol | None = None,
    reasoning_effort: str | float | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> PreparedPrompt:
    """
    Renders chat messages, encodes any multimodal inputs (images, videos, audio),
    expands exact placeholders, tokenizes, scatters multimodal embeddings, and
    returns PreparedPrompt ready for the XDNA2 NPU engine + RadixPrefixCache.
    """
    proto = protocol if protocol is not None else ChatProtocol.from_tokenizer(tokenizer)
    norm_msgs, eff_tools, media_items = _normalize_messages_and_extract_media(messages, tool_choice, tools)
    tool_schemas = _extract_tool_schemas(eff_tools)

    # Determine thinking prefix & mode prefix
    if output_mode == "interleaved":
        mode_prefix = "<|mixed_start|>"
        emit_thinking_prefix = False
        eff_thinking: bool | None = False
    elif output_mode == "audio":
        mode_prefix = "<|audio_start|>"
        emit_thinking_prefix = False
        eff_thinking = False
    else:
        mode_prefix = ""
        if enable_thinking is not None:
            eff_thinking = bool(enable_thinking)
        elif is_omni_model:
            # Default: thinking OFF for Omni models (faster direct replies unless requested)
            eff_thinking = False
        else:
            # Let the model's own chat_template.jinja apply its native default
            eff_thinking = None
        emit_thinking_prefix = True

    render_kwargs: dict[str, Any] = {
        "bos_token": proto.bos_token,
        "eos_token": proto.eos_token,
        "messages": norm_msgs,
        "tools": eff_tools,
        "add_generation_prompt": True,
        "preserve_thinking": False,
    }
    if proto.template_has_emit_thinking_prefix:
        render_kwargs["emit_thinking_prefix"] = emit_thinking_prefix
    if proto.template_has_mode_prefix:
        render_kwargs["mode_prefix"] = mode_prefix
    if eff_thinking is not None:
        render_kwargs["enable_thinking"] = eff_thinking
    if reasoning_effort is not None:
        render_kwargs["reasoning_effort"] = reasoning_effort
    if chat_template_kwargs:
        for k, v in chat_template_kwargs.items():
            if k not in ("messages", "tools", "add_generation_prompt") and v is not None:
                render_kwargs[k] = v

    rendered = proto.template.render(**render_kwargs)
    started_in_thinking = (output_mode == "text") and rendered.rstrip().endswith(proto.think_open)

    # Fast path: pure text (no multimodal items)
    if not media_items:
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        return PreparedPrompt(
            token_ids=ids,
            inputs_embeds=None,
            block_media_tags={},
            started_in_thinking=started_in_thinking,
            output_mode=output_mode,
            tool_schemas=tool_schemas,
            prompt_text=rendered,
        )

    if omni_runtime is None or not omni_runtime.is_omni:
        raise ValueError("Multimodal inputs (image/video/audio) require an Omni model (LFM3-Omni-2B or d1-Omni-2B)")

    # Encode all media items in exact appearance order
    img_embs: list[tuple[np.ndarray, str]] = []
    vid_embs: list[tuple[np.ndarray, list[float], int, np.ndarray | None, str]] = []
    aud_embs: list[tuple[np.ndarray, str]] = []

    # Ordered embedding scatter queues by token type (exact order matches placeholder occurrences!)
    scatter_img: list[tuple[np.ndarray, str]] = []
    scatter_vid: list[tuple[np.ndarray, str]] = []
    scatter_aud: list[tuple[np.ndarray, str]] = []

    for item in media_items:
        if item.kind == "image":
            emb, sha = omni_runtime.encode_image(item.source)
            img_embs.append((emb, sha))
            scatter_img.append((emb, sha))
        elif item.kind == "video":
            fps = float(item.opts.get("fps", video_fps))
            max_fr = int(item.opts.get("max_frames", video_max_frames))
            u_aud = bool(item.opts.get("use_audio", item.opts.get("use_audio_in_video", use_audio_in_video)))
            v_emb, ts, ptok, a_emb, sha = omni_runtime.encode_video(
                item.source, fps=fps, max_frames=max_fr, use_audio=u_aud
            )
            vid_embs.append((v_emb, ts, ptok, a_emb, sha))
            scatter_vid.append((v_emb, sha))
            if a_emb is not None and a_emb.shape[0] > 0:
                scatter_aud.append((a_emb, sha + "_aud"))
        elif item.kind == "audio":
            emb, sha = omni_runtime.encode_audio(item.source, fmt_hint=str(item.opts.get("format", "wav")))
            aud_embs.append((emb, sha))
            scatter_aud.append((emb, sha))

    # Expand `<|vision_start|><|image|><|vision_end|>`, `<|vision_start|><|video|><|vision_end|>`, `<|vision_start|><|audio|><|vision_end|>`
    pat = re.compile(
        r"<\|vision_start\|><\|image\|><\|vision_end\|>"
        r"|<\|vision_start\|><\|video\|><\|vision_end\|>"
        r"|<\|vision_start\|><\|audio\|><\|vision_end\|>"
    )
    ci = cv = ca = 0

    def _expand(match: re.Match) -> str:
        nonlocal ci, cv, ca
        tok = match.group(0)
        if "<|image|>" in tok:
            emb, _ = img_embs[ci]; ci += 1
            return "<|vision_start|>" + ("<|image|>" * emb.shape[0]) + "<|vision_end|>"
        if "<|audio|>" in tok:
            emb, _ = aud_embs[ca]; ca += 1
            return "<|vision_start|>" + ("<|audio|>" * emb.shape[0]) + "<|vision_end|>"
        # Video expansion matching LiquidAI's Lfm3OmniProcessor._video_expansion
        v_emb, ts, ptok, a_emb, _ = vid_embs[cv]; cv += 1
        bounds = None
        if a_emb is not None and a_emb.shape[0] > 0:
            n_at = a_emb.shape[0]
            sec_per_tok = (160 * 8) / 16000.0  # 0.08s
            bounds = [0] + [min(n_at, round(t / sec_per_tok)) for t in ts[1:]] + [n_at]
            bounds = [max(bounds[: i + 1]) for i in range(len(bounds))]
        groups = []
        for idx, t_sec in enumerate(ts):
            g = f"<{t_sec:.1f} seconds><|vision_start|>" + ("<|video|>" * ptok) + "<|vision_end|>"
            if bounds is not None:
                n_ga = bounds[idx + 1] - bounds[idx]
                if n_ga > 0:
                    g += "<|audio|>" * n_ga
            groups.append(g)
        return "<|vision_start|>" + "".join(groups) + "<|vision_end|>"

    expanded = pat.sub(_expand, rendered)
    ids = tokenizer.encode(expanded, add_special_tokens=False).ids

    # Embed text tokens and scatter multimodal embeddings in exact placeholder order
    emb_all = embed_fn(ids).copy()  # [M, H] float32 contiguous
    block_tags_acc: dict[int, list[str]] = {}

    def _scatter_kind(token_id: int, queue: list[tuple[np.ndarray, str]], kind_char: str):
        if not queue:
            return
        positions = [i for i, tid in enumerate(ids) if tid == token_id]
        total_feat = sum(e.shape[0] for e, _ in queue)
        if len(positions) != total_feat:
            raise ValueError(
                f"Multimodal placeholder mismatch for token {token_id}: "
                f"{len(positions)} tokens vs {total_feat} features"
            )
        cursor = 0
        for feat, sha in queue:
            n_f = feat.shape[0]
            for k in range(n_f):
                pos = positions[cursor + k]
                emb_all[pos] = feat[k]
                blk = pos >> 4
                tag = f"{kind_char}:{sha}:{k}"
                lst = block_tags_acc.setdefault(blk, [])
                # Only record first and last offset per media item in a block for compact deterministic hashing
                if not lst or not lst[-1].startswith(f"{kind_char}:{sha}:"):
                    lst.append(tag)
            cursor += n_f

    _scatter_kind(proto.image_id if proto.image_id is not None else TOK_IMAGE, scatter_img, "I")
    _scatter_kind(proto.video_id if proto.video_id is not None else TOK_VIDEO, scatter_vid, "V")
    _scatter_kind(proto.audio_id if proto.audio_id is not None else TOK_AUDIO, scatter_aud, "A")

    block_media_tags = {blk: "|".join(tags) for blk, tags in block_tags_acc.items()}
    return PreparedPrompt(
        token_ids=ids,
        inputs_embeds=np.ascontiguousarray(emb_all, dtype=np.float32),
        block_media_tags=block_media_tags,
        started_in_thinking=started_in_thinking,
        output_mode=output_mode,
        tool_schemas=tool_schemas,
        prompt_text=expanded,
    )


# ---------------------------------------------------------------------------
# Streaming + Non-Streaming Response Parser (<think>...</think> + <tool_call>)
# ---------------------------------------------------------------------------
_RE_FUNC = re.compile(r"<function=([^\n>]+)>", re.DOTALL)
_RE_PARAM = re.compile(r"<parameter=([^\n>]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_RE_ARG_KV = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_SPECIAL_STRIP_TAGS = (
    "<|im_end|>", "<|endoftext|>", "<|text_end|>", "<|mixed_end|>",
    "<|text_start|>", "<|mixed_start|>", "<|audio_start|>", "<|startoftext|>",
    "<｜end▁of▁sentence｜>", "<｜start▁of▁sentence｜>",
    "<|content_model_end_sampling|>", "<|eot_id|>", "<end_of_turn>",
)


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None = None) -> Any:
    s = raw_val
    stype = (prop_schema or {}).get("type")
    if stype == "string":
        return s
    st = s.strip()
    if stype == "integer":
        try:
            return int(st)
        except ValueError:
            pass
    elif stype == "number":
        try:
            return float(st)
        except ValueError:
            pass
    elif stype == "boolean":
        if st.lower() == "true":
            return True
        if st.lower() == "false":
            return False
    elif stype in ("object", "array"):
        try:
            return json.loads(st)
        except Exception:
            pass
    elif stype == "null" and st.lower() == "null":
        return None
    # Schema-free best-effort JSON parsing for structured literals
    if st in ("true", "false", "null") or (st and st[0] in "{["):
        try:
            return json.loads(st)
        except Exception:
            return s
    if stype is None:
        # Pure numeric literal when no schema specified
        if re.fullmatch(r"-?(?:0|[1-9]\d*)", st):
            try:
                return int(st)
            except ValueError:
                pass
        elif re.fullmatch(r"-?(?:0|[1-9]\d*)\.\d+(?:[eE][+-]?\d+)?", st):
            try:
                return float(st)
            except ValueError:
                pass
    return s


def parse_tool_call_xml(xml_body: str, tool_schemas: dict[str, dict[str, Any]] | None = None, index: int = 0) -> dict[str, Any] | None:
    """Parses body inside `<tool_call>...</tool_call>` into an OpenAI tool_call dict."""
    m_fn = _RE_FUNC.search(xml_body)
    if not m_fn:
        s = xml_body.strip()
        # Fallback 1: JSON object directly inside <tool_call>...</tool_call>
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                name = obj.get("name") or (obj.get("function") or {}).get("name")
                args = obj.get("arguments") or obj.get("parameters") or {}
                if name:
                    arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                    return {
                        "index": index,
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": str(name), "arguments": arg_str},
                    }
            except Exception:
                return None
        # Fallback 2: Spark-X2.6 / GLM `<tool_call>fn_name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
        ak_idx = s.find("<arg_key>")
        if ak_idx > 0:
            fn_name = s[:ak_idx].strip()
            if fn_name:
                props = (tool_schemas or {}).get(fn_name) or {}
                args_dict: dict[str, Any] = {}
                for km in _RE_ARG_KV.finditer(s[ak_idx:]):
                    p_name = km.group(1).strip()
                    p_val = km.group(2)
                    args_dict[p_name] = _coerce_param_value(p_val, props.get(p_name))
                return {
                    "index": index,
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(args_dict, ensure_ascii=False),
                    },
                }
        # Fallback 3: zero-arg Spark/GLM `<tool_call>fn_name</tool_call>`
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]*", s):
            return {
                "index": index,
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": s, "arguments": "{}"},
            }
        return None

    fn_name = m_fn.group(1).strip()
    props = (tool_schemas or {}).get(fn_name) or {}
    args_dict: dict[str, Any] = {}
    for pm in _RE_PARAM.finditer(xml_body):
        p_name = pm.group(1).strip()
        p_val = pm.group(2)
        args_dict[p_name] = _coerce_param_value(p_val, props.get(p_name))

    return {
        "index": index,
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": fn_name,
            "arguments": json.dumps(args_dict, ensure_ascii=False),
        },
    }


def _partial_tag_suffix_len(buf: str, tags: tuple[str, ...]) -> int:
    """Returns length of the longest suffix of `buf` that is a proper prefix of any tag in `tags`."""
    best = 0
    for tag in tags:
        max_k = min(len(buf), len(tag) - 1)
        for k in range(max_k, best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


@dataclass
class ParseDelta:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class StreamingResponseParser:
    """
    Incremental state-machine parser for model output tokens.
    Cleanly separates:
      - `<think>...</think>` -> `reasoning_content`
      - `<tool_call>...</tool_call>` -> structured OpenAI `tool_calls`
      - Plain assistant prose -> `content`
    Never leaks partial XML tags across SSE chunk boundaries.
    """
    _CONTENT_WATCH_TAGS = ("<think>", "<tool_call>") + _SPECIAL_STRIP_TAGS
    _THINK_WATCH_TAGS   = ("</think>",) + _SPECIAL_STRIP_TAGS
    _TOOL_WATCH_TAGS    = ("</tool_call>",) + _SPECIAL_STRIP_TAGS

    def __init__(
        self,
        started_in_thinking: bool = False,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
        special_strip_tags: tuple[str, ...] | None = None,
        think_open: str = "<think>",
        think_close: str = "</think>",
        tool_open: str = "<tool_call>",
        tool_close: str = "</tool_call>",
    ):
        self.state = "THINK" if started_in_thinking else "CONTENT"
        self.tool_schemas = tool_schemas or {}
        self.think_open = think_open
        self.think_close = think_close
        self.tool_open = tool_open
        self.tool_close = tool_close
        self._strip_tags = special_strip_tags if special_strip_tags is not None else _SPECIAL_STRIP_TAGS
        self._content_watch_tags = (think_open, tool_open) + self._strip_tags
        self._think_watch_tags = (think_close,) + self._strip_tags
        self._tool_watch_tags = (tool_close,) + self._strip_tags
        self.buf = ""
        self.tool_buf = ""
        self.tool_count = 0
        self.full_content = ""
        self.full_reasoning = ""
        self.all_tool_calls: list[dict[str, Any]] = []
        self._lead_content_stripped = False

    def feed(self, text: str) -> ParseDelta:
        if not text:
            return ParseDelta()
        self.buf += text
        return self._drain(final=False)

    def finish(self) -> ParseDelta:
        return self._drain(final=True)

    def _strip_specials(self, s: str) -> str:
        for st in self._strip_tags:
            if st in s:
                s = s.replace(st, "")
        return s

    def _drain(self, final: bool) -> ParseDelta:
        out = ParseDelta()
        while True:
            if self.state == "THINK":
                idx = self.buf.find(self.think_close)
                if idx != -1:
                    chunk = self._strip_specials(self.buf[:idx])
                    if chunk:
                        out.reasoning_content += chunk
                        self.full_reasoning += chunk
                    self.buf = self.buf[idx + len(self.think_close):]
                    self.state = "CONTENT"
                    continue
                if final:
                    chunk = self._strip_specials(self.buf)
                    if chunk:
                        out.reasoning_content += chunk
                        self.full_reasoning += chunk
                    self.buf = ""
                    break
                hold = _partial_tag_suffix_len(self.buf, self._think_watch_tags)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    chunk = self._strip_specials(self.buf[:emit_n])
                    if chunk:
                        out.reasoning_content += chunk
                        self.full_reasoning += chunk
                    self.buf = self.buf[emit_n:]
                break

            elif self.state == "TOOL":
                idx = self.buf.find(self.tool_close)
                if idx != -1:
                    self.tool_buf += self.buf[:idx]
                    self.buf = self.buf[idx + len(self.tool_close):]
                    tc = parse_tool_call_xml(self.tool_buf, self.tool_schemas, index=self.tool_count)
                    if tc is not None:
                        self.tool_count += 1
                        out.tool_calls.append(tc)
                        self.all_tool_calls.append(tc)
                    self.tool_buf = ""
                    self.state = "CONTENT"
                    continue
                if final:
                    # Truncated tool call on max_tokens — try to recover if tool body is parseable
                    self.tool_buf += self.buf
                    self.buf = ""
                    tc = parse_tool_call_xml(self.tool_buf, self.tool_schemas, index=self.tool_count)
                    if tc is not None:
                        self.tool_count += 1
                        out.tool_calls.append(tc)
                        self.all_tool_calls.append(tc)
                    self.tool_buf = ""
                    self.state = "CONTENT"
                    break
                hold = _partial_tag_suffix_len(self.buf, self._tool_watch_tags)
                keep_n = len(self.buf) - hold
                if keep_n > 0:
                    self.tool_buf += self.buf[:keep_n]
                    self.buf = self.buf[keep_n:]
                break

            else:  # CONTENT
                # Check earliest occurrence of think_open or tool_open
                i_th = self.buf.find(self.think_open)
                i_tc = self.buf.find(self.tool_open)
                candidates = [(i, tag) for i, tag in ((i_th, self.think_open), (i_tc, self.tool_open)) if i != -1]
                if candidates:
                    pos, tag = min(candidates, key=lambda x: x[0])
                    pre = self._strip_specials(self.buf[:pos])
                    # Don't emit pure whitespace sitting directly between </think> and <tool_call>
                    if pre and not (tag == self.tool_open and not self.full_content and not pre.strip()):
                        out.content += pre
                        self.full_content += pre
                    self.buf = self.buf[pos + len(tag):]
                    if tag == self.think_open:
                        self.state = "THINK"
                    else:
                        self.state = "TOOL"
                        self.tool_buf = ""
                    continue
                if final:
                    chunk = self._strip_specials(self.buf)
                    if not self.full_content and self.all_tool_calls and not chunk.strip():
                        chunk = ""
                    if chunk:
                        out.content += chunk
                        self.full_content += chunk
                    self.buf = ""
                    break
                # If we haven't emitted content yet and buf is only whitespace after thinking/tool_call,
                # hold briefly so whitespace before `<tool_call>` doesn't become stray content!
                if not self.full_content and self.buf and not self.buf.strip() and len(self.buf) < 8:
                    break
                hold = _partial_tag_suffix_len(self.buf, self._content_watch_tags)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    prefix_chunk = self.buf[:emit_n]
                    # Hold leading whitespace when a partial `<tool_call>` or `<think>` tag follows immediately
                    if not self.full_content and not prefix_chunk.strip() and hold > 0 and len(self.buf) < 64:
                        break
                    chunk = self._strip_specials(prefix_chunk)
                    if chunk:
                        out.content += chunk
                        self.full_content += chunk
                    self.buf = self.buf[emit_n:]
                break
        return out
