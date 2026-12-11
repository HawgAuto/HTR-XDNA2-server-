#!/usr/bin/env python3
"""
Inkling-2-Mini (Inkling2LoopForCausalLM) Native XDNA2 NPU + Zen 5 Wave 3 Runner.
ZERO GPU touch — runs 100% on AMD XDNA2 NPU (32 AIE2P cores) + 16-core Zen 5 AVX-512.

Wave 3 Capabilities:
  - 8 Concurrent Sequence Slots (True Continuous Batching B=1..8)
  - Global Paged 16-Token Block BF16 KV Pool (2MB HugePages)
  - Inkling2RadixBlockManager: Hash-chained 16-token Prefix Cache + 3.66 MiB ShortConv Snapshots
  - NgramDraftProposer: Zero-overhead Lossless M=4..8 Speculative Decoding with Exact ShortConv Rollback
  - Full Inkling-2 Chat Template + Streaming Reasoning & Tool-Call Parsers
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import hashlib
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from jinja2 import Environment
from jinja2.ext import Extension
from tokenizers import Tokenizer

INK_N_LAYERS = 24
INK_VOCAB = 200058
INK_MAX_SLOTS = 8
INK_KV_BLK = 16

INK_EOS = 200006        # <|content_model_end_sampling|>
INK_EOT = 199999        # <|endoftext|>
INK_MSG_MODEL = 200001  # <|message_model|>
INK_TXT = 200004        # <|content_text|>
INK_THINK = 200008      # <|content_thinking|>
INK_END_MSG = 200010    # <|end_message|>
INK_TOOL_JSON = 200014  # <|content_invoke_tool_json|>
INK_TOOL_TEXT = 200015  # <|content_invoke_tool_text|>


class _GenerationExtension(Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return body


class Inkling2ChatProtocol:
    """Exact chat template renderer and output parser for thinkingmachines/Inkling-2-Mini."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tpl_text = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
        env = Environment(extensions=[_GenerationExtension])
        env.globals["raise_exception"] = self._raise_exc
        env.filters["tojson"] = lambda obj, **kw: json.dumps(obj, ensure_ascii=False, **kw)
        self.template = env.from_string(tpl_text)
        self.eos_id = self.tokenizer.token_to_id("<|content_model_end_sampling|>") or INK_EOS
        self.eot_id = self.tokenizer.token_to_id("<|endoftext|>") or INK_EOT
        self.end_msg_id = self.tokenizer.token_to_id("<|end_message|>") or INK_END_MSG
        self.stop_ids = {self.eos_id, self.eot_id}

    @staticmethod
    def _raise_exc(msg: str):
        raise ValueError(msg)

    def render_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | float | None = None,
        enable_thinking: bool | None = None,
    ) -> tuple[str, list[int], bool]:
        norm_msgs = []
        for m in messages:
            mc = dict(m)
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                new_tcs = []
                for tc in mc["tool_calls"]:
                    tcc = dict(tc)
                    fn = dict(tcc.get("function") or {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except Exception:
                            args = {}
                    fn["arguments"] = args
                    tcc["function"] = fn
                    new_tcs.append(tcc)
                mc["tool_calls"] = new_tcs
            norm_msgs.append(mc)

        eff: str | float = 0.9
        if reasoning_effort is not None:
            eff = reasoning_effort
        elif enable_thinking is not None:
            eff = 0.9 if enable_thinking else 0.0

        rendered = self.template.render(
            messages=norm_msgs,
            tools=tools or None,
            reasoning_effort=eff,
            add_generation_prompt=True,
        )
        # Hard-disable thinking when explicitly requested (enable_thinking=False or effort=0/"none")
        # and no tools are declared (so tool-call headers remain unrestricted).
        force_text = False
        is_zero_eff = (eff == 0) or (eff == 0.0) or (isinstance(eff, str) and eff.strip().lower() == "none")
        if is_zero_eff and not tools:
            rendered += "<|message_model|><|content_text|>"
            force_text = True
        ids = self.tokenizer.encode(rendered, add_special_tokens=False).ids
        return rendered, ids, force_text

    def find_message_boundaries(
        self,
        messages: list[dict[str, Any]],
        prompt_ids: list[int],
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | float | None = None,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        """Compute exact 16-aligned token boundaries after genuine prior messages (system prompt / prior turns).
        Immune to literal '<|end_message|>' strings pasted inside user code, and never splits 1-turn prompts."""
        n = len(prompt_ids)
        if len(messages) <= 1 or n < 32:
            return []
        aligned_end = ((n - 1) // INK_KV_BLK) * INK_KV_BLK
        # Choose up to 3 genuine prefix indices: system prompt (1) + last 2 prior turn boundaries
        cand_k: list[int] = []
        if messages[0].get("role") in ("system", "developer"):
            cand_k.append(1)
        if len(messages) >= 3:
            cand_k.append(len(messages) - 2)
        cand_k.append(len(messages) - 1)
        seen_k: list[int] = []
        for k in cand_k:
            if 1 <= k < len(messages) and k not in seen_k:
                seen_k.append(k)

        eff: str | float = 0.9
        if reasoning_effort is not None:
            eff = reasoning_effort
        elif enable_thinking is not None:
            eff = 0.9 if enable_thinking else 0.0

        bounds: list[int] = []
        last_b = 0
        for k in seen_k:
            try:
                sub_msgs = []
                for m in messages[:k]:
                    mc = dict(m)
                    if mc.get("role") == "assistant" and mc.get("tool_calls"):
                        new_tcs = []
                        for tc in mc["tool_calls"]:
                            tcc = dict(tc)
                            fn = dict(tcc.get("function") or {})
                            args = fn.get("arguments", {})
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args) if args.strip() else {}
                                except Exception:
                                    args = {}
                            fn["arguments"] = args
                            tcc["function"] = fn
                            new_tcs.append(tcc)
                        mc["tool_calls"] = new_tcs
                    sub_msgs.append(mc)
                sub_txt = self.template.render(
                    messages=sub_msgs,
                    tools=tools or None,
                    reasoning_effort=eff,
                    add_generation_prompt=False,
                )
                sub_ids = self.tokenizer.encode(sub_txt, add_special_tokens=False).ids
                m_len = len(sub_ids)
                if m_len >= 32 and m_len < n and prompt_ids[:m_len] == sub_ids:
                    b = (m_len // INK_KV_BLK) * INK_KV_BLK
                    if b >= 32 and b < aligned_end and (b - last_b) >= 64:
                        bounds.append(b)
                        last_b = b
            except Exception:
                continue
        return bounds[:3]

    def find_cache_boundaries(self, token_ids: list[int]) -> list[int]:
        """Find 16-aligned positions just after <|end_message|> tokens (e.g. system prompt / prior turns)
        so ShortConv snapshots are saved at reusable turn boundaries with zero prefill fragmentation."""
        n = len(token_ids)
        if n < 32:
            return []
        aligned_end = ((n - 1) // INK_KV_BLK) * INK_KV_BLK
        bounds: list[int] = []
        last_b = 0
        # Look for <|end_message|> positions that are reasonably spaced (>= 64 toks apart)
        for idx, tid in enumerate(token_ids):
            if tid == self.end_msg_id:
                b = ((idx + 1) // INK_KV_BLK) * INK_KV_BLK
                if b >= 32 and b < aligned_end and (b - last_b) >= 64:
                    bounds.append(b)
                    last_b = b
        # Cap to at most 3 internal boundaries (e.g., system prompt + last 2 turn boundaries)
        if len(bounds) > 3:
            bounds = [bounds[0], bounds[-2], bounds[-1]]
        return bounds

    @staticmethod
    def parse_output(raw_text: str) -> tuple[str, str | None, list[dict[str, Any]]]:
        """Parse raw Inkling-2-Mini model output into (content, reasoning_content, tool_calls)."""
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        text = raw_text.replace("<|content_model_end_sampling|>", "")
        pattern = re.compile(
            r"<\|message_model\|>([^<]*)<\|(content_thinking|content_text|content_invoke_tool_json|content_invoke_tool_text)\|>(.*?)(?:<\|end_message\|>|$)",
            re.DOTALL,
        )
        matched_any = False
        for m in pattern.finditer(text):
            matched_any = True
            hdr_name = m.group(1).strip()
            kind = m.group(2)
            body = m.group(3)
            if kind == "content_thinking":
                reasoning_parts.append(body)
            elif kind == "content_text":
                content_parts.append(body)
            elif kind == "content_invoke_tool_json":
                fname = hdr_name
                args_str = body.strip()
                try:
                    obj = json.loads(args_str)
                    if isinstance(obj, dict):
                        fname = obj.get("name", fname)
                        args_obj = obj.get("args", obj.get("arguments", {}))
                        args_str = json.dumps(args_obj, ensure_ascii=False)
                except Exception:
                    pass
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": args_str},
                })
            elif kind == "content_invoke_tool_text":
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": hdr_name, "arguments": json.dumps({"input": body}, ensure_ascii=False)},
                })

        if not matched_any:
            content_parts.append(text)

        reasoning = "".join(reasoning_parts) if reasoning_parts else None
        content = "".join(content_parts)
        return content, reasoning, tool_calls


class Inkling2StreamParser:
    """Incremental parser converting raw Inkling-2-Mini token text into (delta_content, delta_reasoning)."""

    SPECIAL_MARKERS = (
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    )

    def __init__(self):
        self.mode: str = "header"
        self.buf: str = ""
        self.raw_all: str = ""

    def feed(self, piece: str) -> tuple[str, str]:
        self.raw_all += piece
        self.buf += piece
        out_c: list[str] = []
        out_r: list[str] = []

        while self.buf:
            earliest_idx = -1
            earliest_tag = None
            for tag in self.SPECIAL_MARKERS:
                idx = self.buf.find(tag)
                if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                    earliest_idx = idx
                    earliest_tag = tag

            if earliest_idx == 0 and earliest_tag is not None:
                self.buf = self.buf[len(earliest_tag):]
                if earliest_tag == "<|content_thinking|>":
                    self.mode = "thinking"
                elif earliest_tag == "<|content_text|>":
                    self.mode = "text"
                elif earliest_tag in ("<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>"):
                    self.mode = "tool"
                else:
                    self.mode = "header"
                continue

            if earliest_idx > 0:
                chunk = self.buf[:earliest_idx]
                self.buf = self.buf[earliest_idx:]
                if self.mode == "text":
                    out_c.append(chunk)
                elif self.mode == "thinking":
                    out_r.append(chunk)
                continue

            lt = self.buf.rfind("<")
            if lt != -1:
                tail = self.buf[lt:]
                if any(tag.startswith(tail) for tag in self.SPECIAL_MARKERS):
                    safe = self.buf[:lt]
                    self.buf = tail
                    if safe:
                        if self.mode == "text":
                            out_c.append(safe)
                        elif self.mode == "thinking":
                            out_r.append(safe)
                    break

            if self.mode == "text":
                out_c.append(self.buf)
            elif self.mode == "thinking":
                out_r.append(self.buf)
            self.buf = ""

        return "".join(out_c), "".join(out_r)

    def finalize(self) -> tuple[str, str, list[dict[str, Any]]]:
        rem_c = self.buf if self.mode == "text" else ""
        rem_r = self.buf if self.mode == "thinking" else ""
        self.buf = ""
        _, _, tool_calls = Inkling2ChatProtocol.parse_output(self.raw_all)
        return rem_c, rem_r, tool_calls


def _logits_to_probs(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> np.ndarray:
    x = logits.astype(np.float32, copy=True)
    x /= max(float(temperature), 1e-6)
    if top_k > 0 and top_k < len(x):
        kth = np.argpartition(x, -top_k)[-top_k]
        x[x < x[kth]] = -1e30
    x -= np.max(x)
    probs = np.exp(x)
    probs /= np.sum(probs)
    if min_p > 0.0:
        pmax = float(np.max(probs))
        probs[probs < min_p * pmax] = 0.0
        s = float(np.sum(probs))
        if s > 0.0:
            probs /= s
    if 0.0 < top_p < 1.0:
        idx = np.argsort(-probs)
        cdf = np.cumsum(probs[idx])
        cut = int(np.searchsorted(cdf, top_p)) + 1
        keep = idx[:max(1, cut)]
        mask = np.zeros_like(probs)
        mask[keep] = probs[keep]
        s = float(np.sum(mask))
        probs = mask / s if s > 0.0 else probs
    return probs


def sample_token(
    logits: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    seen_tokens: list[int] | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    x = logits
    if repetition_penalty != 1.0 and seen_tokens:
        x = logits.copy()
        uniq = np.unique(np.asarray(seen_tokens, dtype=np.int64))
        vals = x[uniq]
        x[uniq] = np.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature <= 1e-6:
        return int(np.argmax(x))
    probs = _logits_to_probs(x, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
    g = rng if rng is not None else np.random.default_rng()
    return int(g.choice(len(probs), p=probs))


# =========================================================================
# Wave 3: 16-Token Block Radix Prefix Cache + ShortConv Snapshot Manager
# =========================================================================
@dataclass
class _CachedBlock:
    key: bytes
    blk_id: int
    conv_state: np.ndarray | None = None  # uint8[conv_bytes] or None


class Inkling2RadixBlockManager:
    """Manages the global pool of physical 16-token BF16 KV blocks with:
      - Reference counting for active slots (blocks with refcount > 0 are never evicted)
      - Hash-chained immutable prefix cache (key_i = blake2b(key_{i-1} || 16_toks))
      - Bounded LRU ShortConv snapshot store (each snapshot is 3.66 MiB)
    """

    ROOT_KEY = b"\x00" * 16

    def __init__(self, num_blocks: int, max_conv_snapshots: int = 256):
        self.num_blocks = int(num_blocks)
        self.max_conv_snapshots = int(max_conv_snapshots)
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.refcount: list[int] = [0] * num_blocks
        self.blk_to_key: list[bytes | None] = [None] * num_blocks

        # key -> _CachedBlock (OrderedDict tracks LRU order; most recently used at end)
        self.cache: OrderedDict[bytes, _CachedBlock] = OrderedDict()
        # key -> None (OrderedDict tracks LRU order for conv_state snapshots specifically)
        self.conv_lru: OrderedDict[bytes, None] = OrderedDict()

        # Telemetry
        self.total_prefix_queries = 0
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.total_evictions = 0

    @staticmethod
    def hash_block(parent_key: bytes, toks_16: list[int] | tuple[int, ...]) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(parent_key)
        h.update(np.asarray(toks_16, dtype=np.int32).tobytes())
        return h.digest()

    def num_free_or_evictable(self) -> int:
        evictable = sum(1 for cb in self.cache.values() if self.refcount[cb.blk_id] == 0)
        return len(self.free_blocks) + evictable

    def alloc_block(self) -> int:
        """Allocate 1 fresh uncached physical block (refcount=1), evicting LRU cached blocks if needed."""
        if self.free_blocks:
            b = self.free_blocks.pop()
            self.refcount[b] = 1
            self.blk_to_key[b] = None
            return b

        # Evict oldest unreferenced cached block
        evict_key = None
        for k, cb in self.cache.items():
            if self.refcount[cb.blk_id] == 0:
                evict_key = k
                break
        if evict_key is None:
            raise RuntimeError(f"KV block pool exhausted! All {self.num_blocks} blocks are pinned by active slots.")

        cb = self.cache.pop(evict_key)
        self.conv_lru.pop(evict_key, None)
        b = cb.blk_id
        cb.conv_state = None
        self.blk_to_key[b] = None
        self.refcount[b] = 1
        self.total_evictions += 1
        return b

    def alloc_blocks(self, count: int) -> list[int]:
        out: list[int] = []
        try:
            for _ in range(count):
                out.append(self.alloc_block())
            return out
        except Exception:
            self.release_blocks(out)
            raise

    def release_block(self, blk_id: int) -> None:
        if blk_id < 0 or blk_id >= self.num_blocks:
            return
        self.refcount[blk_id] -= 1
        if self.refcount[blk_id] < 0:
            self.refcount[blk_id] = 0
        if self.refcount[blk_id] == 0 and self.blk_to_key[blk_id] is None:
            self.free_blocks.append(blk_id)

    def release_blocks(self, blk_ids: list[int]) -> None:
        for b in blk_ids:
            self.release_block(b)

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], np.ndarray | None, int, bytes]:
        """Match longest cached prefix of full 16-token blocks that ends on a block with a ShortConv snapshot,
        leaving at least 1 uncached token so next-token logits can always be computed.
        Increments refcount on all returned physical blocks immediately!
        Returns: (matched_block_ids, conv_state_u8_or_None, hit_len_tokens, last_key)
        """
        self.total_prefix_queries += 1
        self.total_prompt_tokens += len(token_ids)

        max_full_blks = (len(token_ids) - 1) // INK_KV_BLK
        if max_full_blks <= 0:
            return [], None, 0, self.ROOT_KEY

        matched_entries: list[_CachedBlock] = []
        parent_key = self.ROOT_KEY
        best_snap_blks = 0
        best_conv: np.ndarray | None = None
        best_key = self.ROOT_KEY

        for bi in range(max_full_blks):
            chunk = token_ids[bi * INK_KV_BLK : (bi + 1) * INK_KV_BLK]
            key = self.hash_block(parent_key, chunk)
            cb = self.cache.get(key)
            if cb is None:
                break
            matched_entries.append(cb)
            if cb.conv_state is not None:
                best_snap_blks = bi + 1
                best_conv = cb.conv_state
                best_key = key
            parent_key = key

        if best_snap_blks == 0 or best_conv is None:
            return [], None, 0, self.ROOT_KEY

        # Touch matched blocks in LRU order and pin refcounts!
        pinned_ids: list[int] = []
        for cb in matched_entries[:best_snap_blks]:
            self.cache.move_to_end(cb.key)
            self.refcount[cb.blk_id] += 1
            pinned_ids.append(cb.blk_id)
        if best_key in self.conv_lru:
            self.conv_lru.move_to_end(best_key)

        hit_len = best_snap_blks * INK_KV_BLK
        self.total_cached_tokens += hit_len
        return pinned_ids, best_conv, hit_len, best_key

    def register_block(
        self,
        parent_key: bytes,
        toks_16: list[int],
        blk_id: int,
        conv_state: np.ndarray | None = None,
    ) -> tuple[bytes, int]:
        """Register a completed 16-token physical block into the prefix cache.
        If an identical key already exists in cache, attaches conv_state if missing and returns (key, canonical_blk_id)
        (caller can optionally keep or swap, refcounts remain balanced!).
        If new, binds blk_id to key in cache (blk_id remains pinned by caller's refcount).
        """
        key = self.hash_block(parent_key, toks_16)
        existing = self.cache.get(key)
        if existing is not None:
            self.cache.move_to_end(key)
            if conv_state is not None and existing.conv_state is None:
                existing.conv_state = conv_state
                self._touch_conv_lru(key)
            elif existing.conv_state is not None and key in self.conv_lru:
                self.conv_lru.move_to_end(key)
            return key, existing.blk_id

        # If blk_id was somehow already tagged (should never happen for freshly allocated blocks), skip
        if self.blk_to_key[blk_id] is not None:
            return key, blk_id

        cb = _CachedBlock(key=key, blk_id=blk_id, conv_state=conv_state)
        self.cache[key] = cb
        self.blk_to_key[blk_id] = key
        if conv_state is not None:
            self._touch_conv_lru(key)
        return key, blk_id

    def _touch_conv_lru(self, key: bytes) -> None:
        self.conv_lru[key] = None
        self.conv_lru.move_to_end(key)
        while len(self.conv_lru) > self.max_conv_snapshots:
            old_k, _ = self.conv_lru.popitem(last=False)
            cb = self.cache.get(old_k)
            if cb is not None:
                cb.conv_state = None

    def stats(self) -> dict[str, Any]:
        pinned = sum(1 for r in self.refcount if r > 0)
        cached = len(self.cache)
        snaps = len(self.conv_lru)
        hit_rate = (self.total_cached_tokens / self.total_prompt_tokens) if self.total_prompt_tokens > 0 else 0.0
        return {
            "num_blocks": self.num_blocks,
            "free_blocks": len(self.free_blocks),
            "pinned_blocks": pinned,
            "cached_blocks": cached,
            "conv_snapshots": snaps,
            "conv_ram_mib": round(snaps * 3.65625, 2),
            "total_prefix_queries": self.total_prefix_queries,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "prefix_hit_rate": round(hit_rate, 4),
            "total_evictions": self.total_evictions,
        }


# =========================================================================
# Wave 3: Zero-Overhead N-gram / Prompt-Lookup Draft Proposer (Lossless M=4..8)
# =========================================================================
class NgramDraftProposer:
    """MoE-Aware O(1)-amortized prompt + recent-output n-gram proposer for lossless M=4..8 speculative decode.
    Because 128-expert Top-8 MoE verification reads ~2.0-2.8x more expert weights at K=4..8 than M=1,
    we gate speculation strictly on high-confidence 4-gram (K<=4) / 5-gram (K<=8) matches plus an
    adaptive cooldown on misses: ZERO slowdown on creative/reasoning prompts, 1.6-2.5x speedup on
    verbatim code/JSON/RAG quoting streaks!
    """

    def __init__(self, initial_tokens: list[int]):
        self.tokens: list[int] = list(initial_tokens)
        self._idx5: dict[tuple[int, int, int, int, int], int] = {}
        self._idx4: dict[tuple[int, int, int, int], int] = {}
        self._indexed_up_to: int = 0
        self._cooldown: int = 0
        self._update_index()

    def _update_index(self) -> None:
        toks = self.tokens
        n = len(toks)
        start = max(4, self._indexed_up_to)
        for pos in range(start, n):
            self._idx4[(toks[pos - 4], toks[pos - 3], toks[pos - 2], toks[pos - 1])] = pos
            if pos >= 5:
                self._idx5[(toks[pos - 5], toks[pos - 4], toks[pos - 3], toks[pos - 2], toks[pos - 1])] = pos
        self._indexed_up_to = n

    def append(self, new_tokens: list[int]) -> None:
        if not new_tokens:
            return
        self.tokens.extend(new_tokens)
        self._update_index()
        if self._cooldown > 0:
            self._cooldown = max(0, self._cooldown - len(new_tokens))

    def report_result(self, k_total: int, n_accepted: int) -> None:
        """Adaptive MoE gate: cool down briefly on low-acceptance misses so we never waste MoE bandwidth."""
        # Break-even for MoE is ~2.0 tok at K=4, ~2.8 tok at K=8
        if (k_total <= 4 and n_accepted < 2) or (k_total > 4 and n_accepted < 3):
            self._cooldown = 4
        elif n_accepted >= 4:
            self._cooldown = 0

    def propose(self, max_drafts: int = 7) -> list[int]:
        if self._cooldown > 0:
            return []
        toks = self.tokens
        n = len(toks)
        if n < 6 or max_drafts < 2:
            return []

        # High-precision tiers tuned for 128-expert MoE verify/decode ratio:
        # 5-gram match -> up to 7 drafts (K=8); 4-gram match -> up to 3 drafts (K=4)
        for ng, tbl, cap in (
            (5, self._idx5, min(max_drafts, 7)),
            (4, self._idx4, min(max_drafts, 3)),
        ):
            if n <= ng or cap < 2:
                continue
            key = tuple(toks[n - ng : n])
            pos = tbl.get(key)
            if pos is not None and pos < n:
                avail = min(cap, n - pos)
                if avail >= 2:
                    return toks[pos : pos + avail]
        return []


# =========================================================================
# Wave 3 Multi-Slot Engine Wrapper
# =========================================================================
class Inkling2NpuModel:
    """Loads SO4-3.00 quantized Inkling-2-Mini onto AMD XDNA2 NPU + Zen 5 CPU with Wave 3 Paged KV Pool."""

    def __init__(
        self,
        model_dir: str = os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Inkling-2-Mini-HTR-SO4"),
        repo_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        max_seq: int = 8192,
        num_kv_blocks: int = 2048,
        max_conv_snapshots: int = 256,
        lib_path: str | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.repo_root = Path(repo_root)
        self.max_seq = int(max_seq)
        min_blks = (self.max_seq + INK_KV_BLK - 1) // INK_KV_BLK
        self.num_kv_blocks = max(int(num_kv_blocks), min_blks)

        t0 = time.perf_counter()
        self.manifest = json.loads((self.model_dir / "manifest_inkling2.json").read_text())
        self.protocol = Inkling2ChatProtocol(self.model_dir)
        self.tokenizer = self.protocol.tokenizer

        self.hal = ctypes.CDLL(str(self.repo_root / "libxdna_hal.so"))
        self.eng_lib = ctypes.CDLL(str(lib_path) if lib_path else str(self.repo_root / "libinkling2_so4.so"))
        self._bind_ctypes()

        self.ctx = self.hal.xdna_open(b"xdna://0?columns=8")
        if not self.ctx:
            raise RuntimeError("Failed to open xdna://0?columns=8")

        self._lut = np.fromfile(self.model_dir / "lut_vldb4x32.bin", dtype=np.uint8)
        self._cb_i8 = np.ascontiguousarray(np.load(self.model_dir / "codebook_i8.npy"), dtype=np.int8)
        self._embed_mm = np.memmap(self.model_dir / "embed_tokens.bf16.bin", dtype=np.uint16, mode="r")

        dense_bytes = (self.model_dir / "weights_dense_so4.bin").read_bytes()
        dense_len = len(dense_bytes)
        self.bo_dense = self.hal.xdna_alloc(self.ctx, dense_len)
        if not self.bo_dense:
            raise RuntimeError(f"xdna_alloc({dense_len}) failed for dense weights")
        dense_arr = np.frombuffer(dense_bytes, dtype=np.uint8)
        self.hal.xdna_buf_write(self.bo_dense, 0, dense_arr.ctypes.data, dense_len)
        del dense_bytes, dense_arr

        kernel_dir = str(self.repo_root / "kernels" / "inkling2")
        self.eng = self.eng_lib.ink_engine_create_paged(
            self.ctx,
            kernel_dir.encode("utf-8"),
            self._lut.ctypes.data,
            self._cb_i8.ctypes.data,
            self.bo_dense,
            dense_len,
            self._embed_mm.ctypes.data,
            self.max_seq,
            self.num_kv_blocks,
        )
        if not self.eng:
            raise RuntimeError("ink_engine_create_paged failed")

        self.conv_state_bytes = int(self.eng_lib.ink_engine_conv_state_bytes())
        self.kv_mgr = Inkling2RadixBlockManager(self.num_kv_blocks, max_conv_snapshots=max_conv_snapshots)

        raw_npz = np.load(self.model_dir / "params_inkling2.npz")
        self._params: dict[str, np.ndarray] = {
            k: np.ascontiguousarray(raw_npz[k], dtype=np.float32) for k in raw_npz.files
        }
        raw_npz.close()

        wsum_p = self.model_dir / "wsum_dense.npz"
        self._wsum_dense: dict[str, np.ndarray] = {}
        if wsum_p.exists():
            ws_npz = np.load(wsum_p)
            self._wsum_dense = {
                k: np.ascontiguousarray(ws_npz[k], dtype=np.int32) for k in ws_npz.files
            }
            ws_npz.close()

        def ptr(k: str) -> int:
            a = self._params.get(k)
            return int(a.ctypes.data) if a is not None else 0

        def wsptr(k: str) -> int:
            a = self._wsum_dense.get(k)
            return int(a.ctypes.data) if a is not None else 0

        dm = self.manifest["dense_matrices"]
        lm0, lm1 = dm["lm_head_0"], dm["lm_head_1"]
        self.eng_lib.ink_engine_set_globals(
            self.eng,
            ptr("embed_norm"), ptr("norm"), ptr("attn_res.output_query"), ptr("message_queries"),
            lm0["offset"], lm0["nbytes"], ptr("lm_head_0.su"), ptr("lm_head_0.sv"), ptr("lm_head_0.rs"), wsptr("lm_head_0"),
            lm1["offset"], lm1["nbytes"], ptr("lm_head_1.su"), ptr("lm_head_1.sv"), ptr("lm_head_1.rs"), wsptr("lm_head_1"),
        )

        self._moe_top_ptrs: list[int] = []
        self._moe_bos: list[int] = []
        self._moe_scales: list[np.ndarray] = []
        self._moe_wsums: list[np.ndarray | None] = []
        local_set = set(json.loads((self.model_dir / "config.json").read_text())["text_config"]["local_layer_ids"])

        for l in range(INK_N_LAYERS):
            is_local = 1 if l in local_set else 0
            wq = dm[f"L{l}.wq_du"]
            wg = dm[f"L{l}.gate_attn"]
            wk = dm[f"L{l}.wk_dv"]
            wv = dm[f"L{l}.wv_dv"]
            wo = dm[f"L{l}.wo_ud_top"]
            self.eng_lib.ink_engine_set_layer_dense(
                self.eng, l, is_local,
                ptr(f"L{l}.attn_res_q"), ptr(f"L{l}.mlp_res_q"),
                ptr(f"L{l}.attn_norm"), ptr(f"L{l}.q_input_norm"), ptr(f"L{l}.k_input_norm"), ptr(f"L{l}.v_input_norm"), ptr(f"L{l}.mlp_norm"),
                wq["offset"], wq["nbytes"], ptr(f"L{l}.wq_du.su"), ptr(f"L{l}.wq_du.sv"), ptr(f"L{l}.wq_du.rs"), wsptr(f"L{l}.wq_du"),
                wg["offset"], wg["nbytes"], ptr(f"L{l}.gate_attn.su"), ptr(f"L{l}.gate_attn.sv"), ptr(f"L{l}.gate_attn.rs"), wsptr(f"L{l}.gate_attn"),
                wk["offset"], wk["nbytes"], ptr(f"L{l}.wk_dv.su"), ptr(f"L{l}.wk_dv.sv"), ptr(f"L{l}.wk_dv.rs"), wsptr(f"L{l}.wk_dv"),
                wv["offset"], wv["nbytes"], ptr(f"L{l}.wv_dv.su"), ptr(f"L{l}.wv_dv.sv"), ptr(f"L{l}.wv_dv.rs"), wsptr(f"L{l}.wv_dv"),
                wo["offset"], wo["nbytes"], ptr(f"L{l}.wo_ud_top.su"), ptr(f"L{l}.wo_ud_top.sv"), ptr(f"L{l}.wo_ud_top.rs"), wsptr(f"L{l}.wo_ud_top"),
                ptr(f"L{l}.wo_ud_tail"),
            )

            top_p = self.model_dir / f"weights_moe_L{l:02d}.bin"
            top_sz = top_p.stat().st_size
            bo_m = self.hal.xdna_alloc(self.ctx, top_sz)
            if bo_m:
                hp = int(self.hal.xdna_buf_ptr(bo_m))
                buf_view = (ctypes.c_char * top_sz).from_address(hp)
                with open(top_p, "rb") as f:
                    nread = f.readinto(buf_view)
                    if nread != top_sz:
                        raise RuntimeError(f"Short read {nread}/{top_sz} for {top_p}")
                self._moe_bos.append(bo_m)
                self.eng_lib.ink_engine_set_layer_moe_bo(self.eng, l, bo_m, top_sz)
            else:
                hp = self.eng_lib.ink_alloc_huge(top_sz)
                if not hp:
                    raise RuntimeError(f"ink_alloc_huge({top_sz}) failed for MoE layer {l}")
                buf_view = (ctypes.c_char * top_sz).from_address(hp)
                with open(top_p, "rb") as f:
                    nread = f.readinto(buf_view)
                    if nread != top_sz:
                        raise RuntimeError(f"Short read {nread}/{top_sz} for {top_p}")
                self._moe_top_ptrs.append(hp)

            tail_arr = np.fromfile(self.model_dir / f"weights_moe_tail_L{l:02d}.bin", dtype=np.uint8)
            sc_arr = np.fromfile(self.model_dir / f"scales_moe_L{l:02d}.bin", dtype=np.float32)
            ws_p = self.model_dir / f"wsum_moe_L{l:02d}.bin"
            ws_arr = np.fromfile(ws_p, dtype=np.int32) if ws_p.exists() else None
            self._moe_scales.append(sc_arr)
            self._moe_wsums.append(ws_arr)

            self.eng_lib.ink_engine_set_layer_aux(
                self.eng, l,
                ptr(f"L{l}.q_l2_scale"), ptr(f"L{l}.rel_l2_scale"),
                ptr(f"L{l}.wr_du"), ptr(f"L{l}.rel_proj"), ptr(f"L{l}.sink_proj"),
                ptr(f"L{l}.k_sconv_w"), ptr(f"L{l}.v_sconv_w"),
                ptr(f"L{l}.k_sconv_static"), ptr(f"L{l}.k_sconv_proj"),
                ptr(f"L{l}.v_sconv_static"), ptr(f"L{l}.v_sconv_proj"),
                ptr(f"L{l}.attn_sconv_w"), ptr(f"L{l}.mlp_sconv_w"),
                ptr(f"L{l}.router_w"), ptr(f"L{l}.router_b"),
                hp, tail_arr.ctypes.data, sc_arr.ctypes.data,
                int(ws_arr.ctypes.data) if ws_arr is not None else 0,
            )
            del tail_arr

            if 6 <= l < 18:
                self.eng_lib.ink_engine_set_layer_ctrls(
                    self.eng, l,
                    ptr(f"L{l}.ctrl.attn.down"), ptr(f"L{l}.ctrl.attn.forget"), ptr(f"L{l}.ctrl.attn.gain"),
                    ptr(f"L{l}.ctrl.k.down"),    ptr(f"L{l}.ctrl.k.forget"),    ptr(f"L{l}.ctrl.k.gain"),
                    ptr(f"L{l}.ctrl.v.down"),    ptr(f"L{l}.ctrl.v.forget"),    ptr(f"L{l}.ctrl.v.gain"),
                    ptr(f"L{l}.ctrl.mlp.down"),  ptr(f"L{l}.ctrl.mlp.forget"),  ptr(f"L{l}.ctrl.mlp.gain"),
                )

        # Pre-allocated buffers for single, batched (B=1..8), and spec (K=1..8) logits
        self._logits_buf = np.empty(INK_VOCAB, dtype=np.float32)
        self._batch_logits_buf = np.empty((INK_MAX_SLOTS, INK_VOCAB), dtype=np.float32)
        self._batch_argmax_buf = np.empty(INK_MAX_SLOTS, dtype=np.int32)
        self._final_h_buf = np.empty(2304, dtype=np.float32)

        kv_gib = self.num_kv_blocks * 1.5703125 / 1024.0
        print(
            f"[INK2] Wave 6 Ready on XDNA2 NPU + Zen 5 in {time.perf_counter()-t0:.2f}s "
            f"(48L looped, 128xTop8 MoE, SO4-3.00, INT8-KV, max_seq={self.max_seq}, "
            f"kv_blocks={self.num_kv_blocks} [{self.num_kv_blocks*INK_KV_BLK:,} toks / {kv_gib:.1f} GiB], "
            f"slots={INK_MAX_SLOTS})",
            flush=True,
        )

    def _bind_ctypes(self) -> None:
        h = self.hal
        h.xdna_open.argtypes = [ctypes.c_char_p]; h.xdna_open.restype = ctypes.c_void_p
        h.xdna_close.argtypes = [ctypes.c_void_p]
        h.xdna_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; h.xdna_alloc.restype = ctypes.c_void_p
        h.xdna_buf_ptr.argtypes = [ctypes.c_void_p]; h.xdna_buf_ptr.restype = ctypes.c_void_p
        h.xdna_free.argtypes = [ctypes.c_void_p]
        h.xdna_buf_write.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]; h.xdna_buf_write.restype = ctypes.c_int

        e = self.eng_lib
        c_vp, c_sz, c_i32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        e.ink_alloc_huge.argtypes = [c_sz]; e.ink_alloc_huge.restype = c_vp
        e.ink_free_huge.argtypes = [c_vp]
        e.ink_engine_conv_state_bytes.argtypes = []; e.ink_engine_conv_state_bytes.restype = c_sz
        e.ink_engine_create.argtypes = [c_vp, ctypes.c_char_p, c_vp, c_vp, c_vp, c_sz, c_vp, c_i32]
        e.ink_engine_create.restype = c_vp
        e.ink_engine_create_paged.argtypes = [c_vp, ctypes.c_char_p, c_vp, c_vp, c_vp, c_sz, c_vp, c_i32, c_i32]
        e.ink_engine_create_paged.restype = c_vp
        e.ink_engine_reset.argtypes = [c_vp]
        e.ink_engine_destroy.argtypes = [c_vp]
        e.ink_engine_set_policy.argtypes = [c_vp, c_i32, c_i32, c_i32, c_i32]
        e.ink_engine_set_npu_moe.argtypes = [c_vp, c_i32, c_i32]
        e.ink_engine_set_npu_moe_ex.argtypes = [c_vp, c_i32, c_i32, c_i32]
        e.ink_engine_set_npu_moe_mode.argtypes = [c_vp, c_i32]
        e.ink_engine_set_layer_moe_bo.argtypes = [c_vp, c_i32, c_vp, c_sz]
        e.ink_engine_reset_stats.argtypes = [c_vp]
        e.ink_engine_set_globals.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp,
            c_sz, c_sz, c_vp, c_vp, c_vp, c_vp,
            c_sz, c_sz, c_vp, c_vp, c_vp, c_vp,
        ]
        e.ink_engine_set_layer_dense.argtypes = [
            c_vp, c_i32, c_i32,
            c_vp, c_vp,
            c_vp, c_vp, c_vp, c_vp, c_vp,
            c_sz, c_sz, c_vp, c_vp, c_vp, c_vp,
            c_sz, c_sz, c_vp, c_vp, c_vp, c_vp,
            c_sz, c_sz, c_vp, c_vp, c_vp, c_vp,
            c_sz, c_sz, c_vp, c_vp, c_vp, c_vp,
            c_sz, c_sz, c_vp, c_vp, c_vp, c_vp,
            c_vp,
        ]
        e.ink_engine_set_layer_aux.argtypes = [c_vp, c_i32] + [c_vp] * 19
        e.ink_engine_set_layer_ctrls.argtypes = [c_vp, c_i32] + [c_vp] * 12

        # Wave 3 Paged Slot / Batch / Spec API
        e.ink_engine_slot_reset.argtypes = [c_vp, c_i32]
        e.ink_engine_slot_set_pos.argtypes = [c_vp, c_i32, c_i32]
        e.ink_engine_slot_get_pos.argtypes = [c_vp, c_i32]; e.ink_engine_slot_get_pos.restype = c_i32
        e.ink_engine_slot_set_blocks.argtypes = [c_vp, c_i32, c_vp, c_i32]
        e.ink_engine_slot_save_conv.argtypes = [c_vp, c_i32, c_vp]
        e.ink_engine_slot_load_conv.argtypes = [c_vp, c_i32, c_vp]
        e.ink_engine_copy_kv_block.argtypes = [c_vp, c_i32, c_i32]
        e.ink_engine_prefill_slot.argtypes = [c_vp, c_i32, c_vp, c_i32, c_i32, c_vp, c_vp]
        e.ink_engine_prefill_slot.restype = c_i32
        e.ink_engine_prefill_slot_snap.argtypes = [c_vp, c_i32, c_vp, c_i32, c_i32, c_vp, c_vp, c_i32, c_vp]
        e.ink_engine_prefill_slot_snap.restype = c_i32
        e.ink_engine_prefill_slot_snaps.argtypes = [c_vp, c_i32, c_vp, c_i32, c_i32, c_vp, c_vp, c_i32, c_vp, c_vp]
        e.ink_engine_prefill_slot_snaps.restype = c_i32
        e.ink_engine_prefill_multi_slot.argtypes = [c_vp, c_i32, c_vp, c_vp, c_vp, c_i32, c_vp, c_vp, c_vp, c_vp, c_vp]
        e.ink_engine_prefill_multi_slot.restype = c_i32
        e.ink_engine_step_batch.argtypes = [c_vp, c_vp, c_vp, c_i32, c_vp, c_vp]
        e.ink_engine_step_batch.restype = c_i32
        e.ink_engine_step_slot_m8.argtypes = [c_vp, c_i32, c_vp, c_i32, c_vp, c_vp]
        e.ink_engine_step_slot_m8.restype = c_i32
        e.ink_engine_spec_commit.argtypes = [c_vp, c_i32, c_i32]

        e.ink_engine_forward.argtypes = [c_vp, c_vp, c_i32, c_vp, c_vp]; e.ink_engine_forward.restype = c_i32
        e.ink_engine_get_stats_ex.argtypes = [
            c_vp,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_longlong),
        ]

    # --- Policy & Telemetry ---
    def set_policy(self, dense_vnni_max_m: int = 4, moe_vnni_max_m: int = 4, pf_npu_min_m: int = 512, lm_mode: int = 4) -> None:
        self.eng_lib.ink_engine_set_policy(self.eng, int(dense_vnni_max_m), int(moe_vnni_max_m), int(pf_npu_min_m), int(lm_mode))

    def set_npu_moe(self, min_cnt: int = 160, max_ex: int = 8, n_feeders: int | None = 2) -> None:
        if n_feeders is None:
            self.eng_lib.ink_engine_set_npu_moe(self.eng, int(min_cnt), int(max_ex))
        else:
            self.eng_lib.ink_engine_set_npu_moe_ex(self.eng, int(min_cnt), int(max_ex), int(n_feeders))

    def set_npu_moe_mode(self, mode: int = 1) -> None:
        self.eng_lib.ink_engine_set_npu_moe_mode(self.eng, int(mode))

    def reset_stats(self) -> None:
        self.eng_lib.ink_engine_reset_stats(self.eng)

    def get_stats(self) -> dict[str, float | int]:
        td = ctypes.c_double(); ta = ctypes.c_double(); tm = ctypes.c_double()
        tl = ctypes.c_double(); tx = ctypes.c_double(); tn = ctypes.c_double(); disp = ctypes.c_longlong()
        self.eng_lib.ink_engine_get_stats_ex(
            self.eng, ctypes.byref(td), ctypes.byref(ta), ctypes.byref(tm),
            ctypes.byref(tl), ctypes.byref(tx), ctypes.byref(tn), ctypes.byref(disp),
        )
        return {
            "t_dense": td.value, "t_attn": ta.value, "t_moe": tm.value,
            "t_lm": tl.value, "t_misc": tx.value, "t_npu": tn.value,
            "dispatches": int(disp.value),
        }

    # --- Low-Level Multi-Slot C Engine Wrappers ---
    def slot_reset(self, slot: int) -> None:
        self.eng_lib.ink_engine_slot_reset(self.eng, int(slot))

    def slot_set_pos(self, slot: int, pos: int) -> None:
        self.eng_lib.ink_engine_slot_set_pos(self.eng, int(slot), int(pos))

    def slot_get_pos(self, slot: int) -> int:
        return int(self.eng_lib.ink_engine_slot_get_pos(self.eng, int(slot)))

    def slot_set_blocks(self, slot: int, block_ids: list[int]) -> None:
        arr = np.asarray(block_ids, dtype=np.int32)
        self.eng_lib.ink_engine_slot_set_blocks(self.eng, int(slot), arr.ctypes.data, len(arr))

    def slot_save_conv(self, slot: int) -> np.ndarray:
        buf = np.empty(self.conv_state_bytes, dtype=np.uint8)
        self.eng_lib.ink_engine_slot_save_conv(self.eng, int(slot), buf.ctypes.data)
        return buf

    def slot_load_conv(self, slot: int, conv_u8: np.ndarray) -> None:
        self.eng_lib.ink_engine_slot_load_conv(self.eng, int(slot), conv_u8.ctypes.data)

    def prefill_slot_raw(
        self,
        slot: int,
        token_ids: list[int],
        compute_logits: bool = True,
        need_logits: bool = False,
        need_final_h: bool = False,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None]:
        am, logits, final_h, _ = self.prefill_slot_raw_snap(
            slot, token_ids, compute_logits=compute_logits, need_logits=need_logits, need_final_h=need_final_h, snap_rel_pos=0
        )
        return am, logits, final_h

    def prefill_slot_raw_snaps(
        self,
        slot: int,
        token_ids: list[int],
        compute_logits: bool = True,
        need_logits: bool = False,
        need_final_h: bool = False,
        snap_rel_positions: list[int] | None = None,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, list[np.ndarray]]:
        arr = np.asarray(token_ids, dtype=np.int32)
        l_ptr = self._logits_buf.ctypes.data if need_logits else 0
        h_ptr = self._final_h_buf.ctypes.data if need_final_h else 0
        rels = sorted(r for r in (snap_rel_positions or []) if 0 < r <= len(token_ids))[:4]
        snap_bufs = [np.empty(self.conv_state_bytes, dtype=np.uint8) for _ in rels]
        if rels:
            rp_arr = np.asarray(rels, dtype=np.int32)
            ptr_arr = (ctypes.c_void_p * len(rels))(*[b.ctypes.data for b in snap_bufs])
            am = self.eng_lib.ink_engine_prefill_slot_snaps(
                self.eng, int(slot), arr.ctypes.data, len(arr),
                1 if (compute_logits or need_logits) else 0, l_ptr, h_ptr,
                len(rels), rp_arr.ctypes.data, ptr_arr,
            )
        else:
            am = self.eng_lib.ink_engine_prefill_slot_snaps(
                self.eng, int(slot), arr.ctypes.data, len(arr),
                1 if (compute_logits or need_logits) else 0, l_ptr, h_ptr,
                0, 0, 0,
            )
        if am < 0:
            raise RuntimeError(f"ink_engine_prefill_slot_snaps failed (slot={slot}, M={len(arr)})")
        return (
            int(am),
            (self._logits_buf.copy() if need_logits else None),
            (self._final_h_buf.copy() if need_final_h else None),
            snap_bufs,
        )

    def prefill_slot_raw_snap(
        self,
        slot: int,
        token_ids: list[int],
        compute_logits: bool = True,
        need_logits: bool = False,
        need_final_h: bool = False,
        snap_rel_pos: int = 0,
    ) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        am, lg, fh, bufs = self.prefill_slot_raw_snaps(
            slot, token_ids, compute_logits=compute_logits, need_logits=need_logits, need_final_h=need_final_h,
            snap_rel_positions=([int(snap_rel_pos)] if snap_rel_pos > 0 else None),
        )
        return am, lg, fh, (bufs[0] if bufs else None)

    def step_batch(
        self,
        slot_ids: list[int],
        token_ids: list[int],
        need_logits: bool = False,
    ) -> tuple[list[int], np.ndarray | None]:
        B = len(slot_ids)
        s_arr = np.asarray(slot_ids, dtype=np.int32)
        t_arr = np.asarray(token_ids, dtype=np.int32)
        l_ptr = self._batch_logits_buf.ctypes.data if need_logits else 0
        rc = self.eng_lib.ink_engine_step_batch(
            self.eng, s_arr.ctypes.data, t_arr.ctypes.data, B, l_ptr, self._batch_argmax_buf.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"ink_engine_step_batch failed (B={B}, slots={slot_ids})")
        am = [int(self._batch_argmax_buf[i]) for i in range(B)]
        logits = self._batch_logits_buf[:B].copy() if need_logits else None
        return am, logits

    def step_slot_m8(
        self,
        slot: int,
        token_ids: list[int],
        need_logits: bool = False,
    ) -> tuple[list[int], np.ndarray | None]:
        K = len(token_ids)
        t_arr = np.asarray(token_ids, dtype=np.int32)
        l_ptr = self._batch_logits_buf.ctypes.data if need_logits else 0
        rc = self.eng_lib.ink_engine_step_slot_m8(
            self.eng, int(slot), t_arr.ctypes.data, K, l_ptr, self._batch_argmax_buf.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"ink_engine_step_slot_m8 failed (slot={slot}, K={K})")
        am = [int(self._batch_argmax_buf[i]) for i in range(K)]
        logits = self._batch_logits_buf[:K].copy() if need_logits else None
        return am, logits

    def spec_commit(self, slot: int, n_accept: int) -> None:
        self.eng_lib.ink_engine_spec_commit(self.eng, int(slot), int(n_accept))

    # --- High-Level Prefix-Cached Slot Prefill ---
    def prefill_slot_cached(
        self,
        slot: int,
        prompt_ids: list[int],
        need_logits: bool = False,
        extra_boundaries: list[int] | None = None,
    ) -> tuple[int, np.ndarray | None, list[int], int, bytes]:
        """Prefill `prompt_ids` into `slot` using the 16-token Radix Prefix Cache + ShortConv snapshots.
        Allocates all needed KV blocks, registers newly completed 16-token blocks + snapshots into `kv_mgr`,
        and returns: (argmax_tok, logits_or_None, slot_block_ids, cached_tokens, last_aligned_key).
        Caller owns `slot_block_ids` and MUST call `kv_mgr.release_blocks(slot_block_ids)` when done!
        """
        n = len(prompt_ids)
        if n <= 0 or n >= self.max_seq:
            raise ValueError(f"Invalid prompt length {n} (max_seq={self.max_seq})")

        matched_blks, conv_snap, hit_len, cur_key = self.kv_mgr.match_prefix(prompt_ids)
        total_blks = (n + INK_KV_BLK - 1) // INK_KV_BLK
        new_blks_needed = total_blks - len(matched_blks)
        new_blks = self.kv_mgr.alloc_blocks(new_blks_needed) if new_blks_needed > 0 else []
        slot_blks = matched_blks + new_blks

        self.slot_reset(slot)
        self.slot_set_blocks(slot, slot_blks)
        if hit_len > 0 and conv_snap is not None:
            self.slot_load_conv(slot, conv_snap)
            self.slot_set_pos(slot, hit_len)

        # Wave 5B Zero-Split Multi-Snapshot Prefill:
        # Collect ALL desired ShortConv checkpoints strictly between hit_len and n
        # (genuine turn boundaries + 2048-tok boundaries + snap_end) and capture up to 4
        # simultaneously in ONE single unfragmented prefill pass via ink_engine_prefill_slot_snaps!
        aligned_end = (n // INK_KV_BLK) * INK_KV_BLK
        snap_end = aligned_end if aligned_end < n else (aligned_end - INK_KV_BLK)
        snaps: set[int] = set()
        if extra_boundaries:
            for b in extra_boundaries:
                if hit_len < b < snap_end and (n - b) >= 32 and (b % INK_KV_BLK) == 0:
                    snaps.add(b)
        c2048 = ((hit_len // 2048) + 1) * 2048
        while c2048 < snap_end:
            snaps.add(c2048)
            c2048 += 2048
        if snap_end > hit_len and snap_end < n:
            snaps.add(snap_end)

        all_snaps = sorted(snaps)
        # Keep at most 4 snapshots (first e.g. system prompt + last 3 incl. snap_end) so entire prompt runs in ONE pass!
        if len(all_snaps) > 4:
            all_snaps = [all_snaps[0], all_snaps[-3], all_snaps[-2], all_snaps[-1]]

        seg = prompt_ids[hit_len:n]
        rel_positions = [cp - hit_len for cp in all_snaps]
        am, logits, _, snap_bufs = self.prefill_slot_raw_snaps(
            slot, seg, compute_logits=True, need_logits=need_logits, snap_rel_positions=rel_positions
        )

        registered_blks = hit_len // INK_KV_BLK
        for cp, cbuf in zip(all_snaps, snap_bufs):
            target_blks = cp // INK_KV_BLK
            for bi in range(registered_blks, target_blks):
                is_last = (bi == target_blks - 1)
                cur_key, _ = self.kv_mgr.register_block(
                    cur_key,
                    prompt_ids[bi * INK_KV_BLK : (bi + 1) * INK_KV_BLK],
                    slot_blks[bi],
                    conv_state=(cbuf if is_last else None),
                )
            registered_blks = target_blks

        # If prompt length n was an exact multiple of 16, register the final full block + ShortConv snapshot!
        if (n % INK_KV_BLK) == 0 and (n // INK_KV_BLK) > registered_blks:
            target_blks = n // INK_KV_BLK
            conv_buf = self.slot_save_conv(slot)
            for bi in range(registered_blks, target_blks):
                is_last = (bi == target_blks - 1)
                cur_key, _ = self.kv_mgr.register_block(
                    cur_key,
                    prompt_ids[bi * INK_KV_BLK : (bi + 1) * INK_KV_BLK],
                    slot_blks[bi],
                    conv_state=(conv_buf if is_last else None),
                )

        return am, logits, slot_blks, hit_len, cur_key

    def prefill_multi_slot_raw(
        self,
        seg_slots: list[int],
        seg_tokens: list[list[int]],
        compute_logits: bool = True,
        need_logits: bool = False,
        seg_snap_rel_positions: list[list[int]] | None = None,
    ) -> tuple[list[int], np.ndarray | None, list[list[np.ndarray]]]:
        """Wave 6C-1: Pack 1..8 independent slot prefills (sum(len) <= 2048) into ONE forward pass."""
        n_segs = len(seg_slots)
        if n_segs <= 0 or n_segs > INK_MAX_SLOTS:
            raise ValueError(f"Invalid n_segs={n_segs}")
        flat_toks: list[int] = []
        seg_lens: list[int] = []
        seg_n_snaps: list[int] = []
        snap_rel_flat: list[int] = []
        snap_bufs_per_seg: list[list[np.ndarray]] = []
        snap_ptrs_flat: list[int] = []

        for si in range(n_segs):
            toks = seg_tokens[si]
            flat_toks.extend(toks)
            seg_lens.append(len(toks))
            raw_rels = seg_snap_rel_positions[si] if seg_snap_rel_positions else []
            rels = sorted(r for r in raw_rels if 0 < r <= len(toks))[:4]
            bufs = [np.empty(self.conv_state_bytes, dtype=np.uint8) for _ in rels]
            seg_n_snaps.append(len(rels))
            snap_rel_flat.extend(rels)
            snap_bufs_per_seg.append(bufs)
            snap_ptrs_flat.extend(b.ctypes.data for b in bufs)

        slots_arr = np.asarray(seg_slots, dtype=np.int32)
        lens_arr = np.asarray(seg_lens, dtype=np.int32)
        toks_arr = np.asarray(flat_toks, dtype=np.int32)
        nsn_arr = np.asarray(seg_n_snaps, dtype=np.int32)
        l_ptr = self._batch_logits_buf.ctypes.data if need_logits else 0
        if snap_rel_flat:
            rp_arr = np.asarray(snap_rel_flat, dtype=np.int32)
            ptr_arr = (ctypes.c_void_p * len(snap_ptrs_flat))(*snap_ptrs_flat)
            rc = self.eng_lib.ink_engine_prefill_multi_slot(
                self.eng, n_segs, slots_arr.ctypes.data, lens_arr.ctypes.data, toks_arr.ctypes.data,
                1 if (compute_logits or need_logits) else 0, l_ptr, self._batch_argmax_buf.ctypes.data,
                nsn_arr.ctypes.data, rp_arr.ctypes.data, ptr_arr,
            )
        else:
            rc = self.eng_lib.ink_engine_prefill_multi_slot(
                self.eng, n_segs, slots_arr.ctypes.data, lens_arr.ctypes.data, toks_arr.ctypes.data,
                1 if (compute_logits or need_logits) else 0, l_ptr, self._batch_argmax_buf.ctypes.data,
                nsn_arr.ctypes.data, 0, 0,
            )
        if rc != 0:
            raise RuntimeError(f"ink_engine_prefill_multi_slot failed (n_segs={n_segs}, total_M={len(flat_toks)})")
        ams = [int(self._batch_argmax_buf[i]) for i in range(n_segs)]
        logits = self._batch_logits_buf[:n_segs].copy() if need_logits else None
        return ams, logits, snap_bufs_per_seg

    def prefill_slots_cached_batch(
        self,
        items: list[tuple[int, list[int], bool, list[int] | None]],
    ) -> list[tuple[int, np.ndarray | None, list[int], int, bytes]]:
        """Wave 6C-1: Prefix-cached multi-slot batched prefill for 1..8 concurrent requests.
        `items`: list of (slot, prompt_ids, need_logits, extra_boundaries).
        Packs uncached tails (sum <= 2048) into ONE forward pass reading all 128 MoE experts & LM head ONCE!
        """
        if len(items) == 1:
            slot, prompt_ids, need_logits, extra_boundaries = items[0]
            return [self.prefill_slot_cached(slot, prompt_ids, need_logits=need_logits, extra_boundaries=extra_boundaries)]

        prep: list[dict[str, Any]] = []
        allocated_blks_all: list[list[int]] = []
        try:
            for slot, prompt_ids, need_logits, extra_boundaries in items:
                n = len(prompt_ids)
                if n <= 0 or n >= self.max_seq:
                    raise ValueError(f"Invalid prompt length {n} (max_seq={self.max_seq})")
                matched_blks, conv_snap, hit_len, cur_key = self.kv_mgr.match_prefix(prompt_ids)
                total_blks = (n + INK_KV_BLK - 1) // INK_KV_BLK
                new_blks_needed = total_blks - len(matched_blks)
                new_blks = self.kv_mgr.alloc_blocks(new_blks_needed) if new_blks_needed > 0 else []
                slot_blks = matched_blks + new_blks
                allocated_blks_all.append(slot_blks)

                self.slot_reset(slot)
                self.slot_set_blocks(slot, slot_blks)
                if hit_len > 0 and conv_snap is not None:
                    self.slot_load_conv(slot, conv_snap)
                    self.slot_set_pos(slot, hit_len)

                aligned_end = (n // INK_KV_BLK) * INK_KV_BLK
                snap_end = aligned_end if aligned_end < n else (aligned_end - INK_KV_BLK)
                snaps: set[int] = set()
                if extra_boundaries:
                    for b in extra_boundaries:
                        if hit_len < b < snap_end and (n - b) >= 32 and (b % INK_KV_BLK) == 0:
                            snaps.add(b)
                c2048 = ((hit_len // 2048) + 1) * 2048
                while c2048 < snap_end:
                    snaps.add(c2048)
                    c2048 += 2048
                if snap_end > hit_len and snap_end < n:
                    snaps.add(snap_end)
                all_snaps = sorted(snaps)
                if len(all_snaps) > 4:
                    all_snaps = [all_snaps[0], all_snaps[-3], all_snaps[-2], all_snaps[-1]]

                prep.append({
                    "slot": slot,
                    "prompt_ids": prompt_ids,
                    "n": n,
                    "need_logits": need_logits,
                    "slot_blks": slot_blks,
                    "hit_len": hit_len,
                    "cur_key": cur_key,
                    "all_snaps": all_snaps,
                    "seg": prompt_ids[hit_len:n],
                    "rel_positions": [cp - hit_len for cp in all_snaps],
                    "am": 0,
                    "logits": None,
                    "snap_bufs": [],
                })

            # Group into forward batches with sum(len(seg)) <= 2048
            idx = 0
            while idx < len(prep):
                if len(prep[idx]["seg"]) > 2048:
                    p = prep[idx]
                    am, lg, _, sbufs = self.prefill_slot_raw_snaps(
                        p["slot"], p["seg"], compute_logits=True,
                        need_logits=p["need_logits"], snap_rel_positions=p["rel_positions"],
                    )
                    p["am"], p["logits"], p["snap_bufs"] = am, lg, sbufs
                    idx += 1
                    continue

                grp: list[dict[str, Any]] = []
                tot = 0
                while idx < len(prep) and len(prep[idx]["seg"]) <= 2048 and (tot + len(prep[idx]["seg"]) <= 2048):
                    grp.append(prep[idx])
                    tot += len(prep[idx]["seg"])
                    idx += 1

                if len(grp) == 1:
                    p = grp[0]
                    am, lg, _, sbufs = self.prefill_slot_raw_snaps(
                        p["slot"], p["seg"], compute_logits=True,
                        need_logits=p["need_logits"], snap_rel_positions=p["rel_positions"],
                    )
                    p["am"], p["logits"], p["snap_bufs"] = am, lg, sbufs
                else:
                    any_lg = any(p["need_logits"] for p in grp)
                    ams, lgs, sbufs_all = self.prefill_multi_slot_raw(
                        [p["slot"] for p in grp],
                        [p["seg"] for p in grp],
                        compute_logits=True,
                        need_logits=any_lg,
                        seg_snap_rel_positions=[p["rel_positions"] for p in grp],
                    )
                    for gi, p in enumerate(grp):
                        p["am"] = ams[gi]
                        p["logits"] = (lgs[gi].copy() if (p["need_logits"] and lgs is not None) else None)
                        p["snap_bufs"] = sbufs_all[gi]
        except Exception:
            for blks in allocated_blks_all:
                self.kv_mgr.release_blocks(blks)
            raise

        results: list[tuple[int, np.ndarray | None, list[int], int, bytes]] = []
        for p in prep:
            n = p["n"]
            hit_len = p["hit_len"]
            cur_key = p["cur_key"]
            slot_blks = p["slot_blks"]
            prompt_ids = p["prompt_ids"]
            registered_blks = hit_len // INK_KV_BLK
            for cp, cbuf in zip(p["all_snaps"], p["snap_bufs"]):
                target_blks = cp // INK_KV_BLK
                for bi in range(registered_blks, target_blks):
                    is_last = (bi == target_blks - 1)
                    cur_key, _ = self.kv_mgr.register_block(
                        cur_key,
                        prompt_ids[bi * INK_KV_BLK : (bi + 1) * INK_KV_BLK],
                        slot_blks[bi],
                        conv_state=(cbuf if is_last else None),
                    )
                registered_blks = target_blks

            if (n % INK_KV_BLK) == 0 and (n // INK_KV_BLK) > registered_blks:
                target_blks = n // INK_KV_BLK
                conv_buf = self.slot_save_conv(p["slot"])
                for bi in range(registered_blks, target_blks):
                    is_last = (bi == target_blks - 1)
                    cur_key, _ = self.kv_mgr.register_block(
                        cur_key,
                        prompt_ids[bi * INK_KV_BLK : (bi + 1) * INK_KV_BLK],
                        slot_blks[bi],
                        conv_state=(conv_buf if is_last else None),
                    )

            results.append((p["am"], p["logits"], slot_blks, hit_len, cur_key))
        return results

    # --- Legacy single-sequence helpers (preserved for backwards compatibility & parity scripts) ---
    def reset(self) -> None:
        self.eng_lib.ink_engine_reset(self.eng)

    def forward_ids(self, token_ids: list[int], need_logits: bool = True, need_final_h: bool = False) -> tuple[int, np.ndarray | None, np.ndarray | None]:
        arr = np.asarray(token_ids, dtype=np.int32)
        l_ptr = self._logits_buf.ctypes.data if need_logits else 0
        h_ptr = self._final_h_buf.ctypes.data if need_final_h else 0
        am = self.eng_lib.ink_engine_forward(self.eng, arr.ctypes.data, len(arr), l_ptr, h_ptr)
        if am < 0:
            raise RuntimeError(f"ink_engine_forward failed (len={len(arr)})")
        return int(am), (self._logits_buf.copy() if need_logits else None), (self._final_h_buf.copy() if need_final_h else None)

    def generate_tokens(
        self,
        prompt_ids: list[int],
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        spec_decode: bool = True,
        use_prefix_cache: bool = True,
        cancel_check=None,
    ) -> Iterator[tuple[int, float, float]]:
        """Single-stream generator using slot 0 with Radix Prefix Cache + Lossless M=4..8 Spec Decode!"""
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        need_logits = (temperature > 1e-6) or (repetition_penalty != 1.0)
        can_spec = bool(spec_decode) and (repetition_penalty == 1.0)
        seen = list(prompt_ids) if repetition_penalty != 1.0 else []
        slot = 0
        slot_blks: list[int] = []

        try:
            t0 = time.perf_counter()
            if use_prefix_cache:
                bounds = self.protocol.find_cache_boundaries(prompt_ids)
                am, logits, slot_blks, _hit, cur_key = self.prefill_slot_cached(
                    slot, prompt_ids, need_logits=need_logits, extra_boundaries=bounds
                )
            else:
                total_blks = (len(prompt_ids) + INK_KV_BLK - 1) // INK_KV_BLK
                slot_blks = self.kv_mgr.alloc_blocks(total_blks)
                self.slot_reset(slot)
                self.slot_set_blocks(slot, slot_blks)
                am, logits, _ = self.prefill_slot_raw(slot, prompt_ids, compute_logits=True, need_logits=need_logits)
                cur_key = self.kv_mgr.ROOT_KEY
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            nxt = am if not need_logits else sample_token(
                logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                repetition_penalty=repetition_penalty, seen_tokens=seen, rng=rng,
            )
            max_gen = min(int(max_tokens), max(1, self.max_seq - len(prompt_ids) - 1))
            all_toks = list(prompt_ids)
            proposer = NgramDraftProposer(prompt_ids) if can_spec else None
            emitted = 0

            while emitted < max_gen:
                if cancel_check and cancel_check():
                    break
                if nxt in self.protocol.stop_ids:
                    break

                yield nxt, (prefill_ms if emitted == 0 else 0.0), 0.0
                emitted += 1
                all_toks.append(nxt)
                if repetition_penalty != 1.0:
                    seen.append(nxt)
                if proposer is not None:
                    proposer.append([nxt])
                if emitted >= max_gen:
                    break

                pos = self.slot_get_pos(slot)
                rem_budget = min(max_gen - emitted, self.max_seq - pos - 1)
                if rem_budget <= 0:
                    break

                drafts = proposer.propose(max_drafts=min(7, rem_budget)) if (proposer is not None and rem_budget >= 2) else []
                if drafts:
                    # Lossless M=K speculative verify (K = 1 + len(drafts) <= 8)
                    step_toks = [nxt] + drafts
                    K = len(step_toks)
                    need_blks = (pos + K - 1) // INK_KV_BLK + 1
                    if need_blks > len(slot_blks):
                        slot_blks.extend(self.kv_mgr.alloc_blocks(need_blks - len(slot_blks)))
                        self.slot_set_blocks(slot, slot_blks)

                    ts = time.perf_counter()
                    ams, lgs = self.step_slot_m8(slot, step_toks, need_logits=need_logits)
                    step_ms = (time.perf_counter() - ts) * 1000.0

                    accepted_out: list[int] = []
                    if not need_logits:
                        # Exact greedy verification
                        for j in range(K - 1):
                            pred = ams[j]
                            accepted_out.append(pred)
                            if pred != drafts[j]:
                                break
                        else:
                            accepted_out.append(ams[K - 1])
                    else:
                        # Exact lossless rejection sampling (Leviathan / Chen et al.)
                        for j in range(K - 1):
                            probs = _logits_to_probs(lgs[j], temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
                            d_tok = drafts[j]
                            if rng.random() < float(probs[d_tok]):
                                accepted_out.append(d_tok)
                            else:
                                probs[d_tok] = 0.0
                                s = float(np.sum(probs))
                                corr = int(rng.choice(len(probs), p=probs / s)) if s > 1e-12 else int(np.argmax(lgs[j]))
                                accepted_out.append(corr)
                                break
                        else:
                            probs = _logits_to_probs(lgs[K - 1], temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
                            accepted_out.append(int(rng.choice(len(probs), p=probs)))

                    n_acc = len(accepted_out)
                    self.spec_commit(slot, n_acc)
                    if proposer is not None:
                        proposer.report_result(K, n_acc)

                    # Emit accepted_out[0..n_acc-2] immediately; accepted_out[-1] becomes next loop's `nxt`!
                    hit_stop = False
                    for tok in accepted_out[:-1]:
                        if tok in self.protocol.stop_ids or emitted >= max_gen:
                            hit_stop = True
                            break
                        yield tok, 0.0, step_ms / n_acc
                        emitted += 1
                        all_toks.append(tok)
                        if proposer is not None:
                            proposer.append([tok])
                    if hit_stop:
                        break
                    nxt = accepted_out[-1]
                else:
                    # Standard M=1 step
                    need_blks = pos // INK_KV_BLK + 1
                    if need_blks > len(slot_blks):
                        slot_blks.extend(self.kv_mgr.alloc_blocks(need_blks - len(slot_blks)))
                        self.slot_set_blocks(slot, slot_blks)
                    ts = time.perf_counter()
                    ams, lgs = self.step_batch([slot], [nxt], need_logits=need_logits)
                    step_ms = (time.perf_counter() - ts) * 1000.0
                    nxt = ams[0] if not need_logits else sample_token(
                        lgs[0], temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                        repetition_penalty=repetition_penalty, seen_tokens=seen, rng=rng,
                    )
        finally:
            if slot_blks:
                self.kv_mgr.release_blocks(slot_blks)

    def close(self) -> None:
        if getattr(self, "eng", None):
            self.eng_lib.ink_engine_destroy(self.eng)
            self.eng = None
        for hp in getattr(self, "_moe_top_ptrs", []):
            if hp:
                self.eng_lib.ink_free_huge(hp)
        self._moe_top_ptrs = []
        for bo_m in getattr(self, "_moe_bos", []):
            if bo_m:
                self.hal.xdna_free(bo_m)
        self._moe_bos = []
        if getattr(self, "bo_dense", None):
            self.hal.xdna_free(self.bo_dense)
            self.bo_dense = None
        if getattr(self, "ctx", None):
            self.hal.xdna_close(self.ctx)
            self.ctx = None
