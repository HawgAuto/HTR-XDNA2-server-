#!/usr/bin/env python3
"""
Production Engine Scheduler for xdna-engine on AMD XDNA2 NPU (Strix Halo, ZERO GPU touch):
  - Zero-Copy 16-Token Block Radix Prefix Cache (BF16 KV blocks + 639 KiB ConvState snapshots)
    with multimodal SHA-256 block tagging & LRU eviction
  - True Continuous Batching (B = 1..8 independent concurrent sequences via so4_engine_step_batch)
  - Single-Sequence Lossless M=8 Speculative Fast Path (so4_engine_step_slot_m8 + zero-replay rollback)
  - Full OpenAI Sampling (temperature, top_p, top_k, min_p, repetition/frequency/presence penalties, seed, stop)
  - Native LFM3-Omni-2B Interleaved Text+Speech & Pure-Speech Output (24 kHz WAV synthesis)
  - Drain-Close-Open Hot-Swap across LFM3-Omni-2B, LFM3-1.7B, and d1-Omni-2B
"""
from __future__ import annotations

import asyncio
import base64
import ctypes
import gc
import hashlib
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from chat_protocol import (
    ChatProtocol,
    PreparedPrompt,
    StreamingResponseParser,
    build_chat_prompt,
)
from d1_decision_runtime import D1DecisionRuntime
from omni_runtime import OmniRuntime
from so4_runner import ModelWeightAssets, NgramDraftProposer, SharedXdnaRuntime, So4NpuModel
from dspark_runner import DsparkDraftEngine


KV_BLOCK_SIZE = 16


# ---------------------------------------------------------------------------
# 1. Model Registry (Shipped LFM3 SO4-3.00 Models + Dynamic Custom Model Support)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    canonical_id: str
    aliases: tuple[str, ...]
    unified_dirname: str
    so4_relpath: str
    hf_relpath: str
    hf_repo_id: str
    is_omni: bool
    has_audio_out: bool
    description: str
    has_d1: bool = False
    custom_dir: str | None = None


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        canonical_id="LFM3-Omni-2B",
        aliases=("LFM3-Omni-2B", "LiquidAI/LFM3-Omni-2B", "hstolte/LFM3-Omni-2B-HTR-SO4", "lfm3-omni-2b", "default"),
        unified_dirname="LFM3-Omni-2B-HTR-SO4",
        so4_relpath="LFM3-Omni-2B-so4-v1",
        hf_relpath="LFM3-Omni-2B",
        hf_repo_id="hstolte/LFM3-Omni-2B-HTR-SO4",
        is_omni=True,
        has_audio_out=True,
        description="LFM3-Omni-2B (Vision + Video + Audio In/Out + Tools, XDNA2 SO4-3.00)",
    ),
    ModelSpec(
        canonical_id="LFM3-1.7B",
        aliases=("LFM3-1.7B", "LiquidAI/LFM3-1.7B", "hstolte/LFM3-1.7B-HTR-SO4", "lfm3-1.7b"),
        unified_dirname="LFM3-1.7B-HTR-SO4",
        so4_relpath="LFM3-1.7B-so4-v1",
        hf_relpath="LFM3-1.7B",
        hf_repo_id="hstolte/LFM3-1.7B-HTR-SO4",
        is_omni=False,
        has_audio_out=False,
        description="LFM3-1.7B (Reasoning + Tool Calling, XDNA2 SO4-3.00)",
    ),
    ModelSpec(
        canonical_id="d1-Omni-2B",
        aliases=(
            "d1-Omni-2B", "LiquidAI/d1-Omni-2B", "hstolte/d1-Omni-2B-HTR-SO4", "d1-omni-2b", "d1",
            "decision", "jev", "jev-latest", "jev-1.13.0", "jev-1.14.0",
        ),
        unified_dirname="d1-Omni-2B-HTR-SO4",
        so4_relpath="d1-Omni-2B-so4-v1",
        hf_relpath="d1-Omni-2B",
        hf_repo_id="hstolte/d1-Omni-2B-HTR-SO4",
        is_omni=True,
        has_audio_out=False,
        has_d1=True,
        description="d1-Omni-2B (System One Decisions API + Vision/Video/Audio In, XDNA2 SO4-3.00)",
    ),
]

_ALIAS_MAP: dict[str, ModelSpec] = {}
for _sp in MODEL_SPECS:
    for _al in _sp.aliases:
        _ALIAS_MAP[_al.lower()] = _sp


def register_custom_model_dir(model_dir: str, name: str | None = None) -> ModelSpec:
    """Register a custom user-quantized SO4-3.00 checkpoint directory at runtime."""
    import json
    abs_dir = os.path.abspath(model_dir)
    if not os.path.exists(os.path.join(abs_dir, "manifest_so4.json")):
        raise FileNotFoundError(f"Missing manifest_so4.json in custom --model-dir: {abs_dir}")
    cfg_path = os.path.join(abs_dir, "config.json")
    is_omni = False
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        is_omni = "vision_config" in cfg
    has_audio_out = os.path.exists(os.path.join(abs_dir, "audio_tokenizer", "model.safetensors"))
    has_d1 = os.path.exists(os.path.join(abs_dir, "calibration.json")) and os.path.exists(os.path.join(abs_dir, "api.py"))
    canonical = (name or os.path.basename(abs_dir.rstrip("/\\"))).strip() or "custom-so4"
    spec = ModelSpec(
        canonical_id=canonical,
        aliases=(canonical, canonical.lower(), "custom"),
        unified_dirname=canonical,
        so4_relpath=canonical,
        hf_relpath=canonical,
        hf_repo_id="",
        is_omni=is_omni,
        has_audio_out=has_audio_out,
        has_d1=has_d1,
        description=f"{canonical} (Custom XDNA2 SO4-3.00 checkpoint)",
        custom_dir=abs_dir,
    )
    if not any(s.canonical_id == canonical for s in MODEL_SPECS):
        MODEL_SPECS.append(spec)
    for al in spec.aliases:
        _ALIAS_MAP[al.lower()] = spec
    return spec


def resolve_model_spec(name: str | None, default_model: str = "LFM3-Omni-2B") -> ModelSpec:
    key = (name or default_model).strip().lower()
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]
    raise ValueError(
        f"Unknown model {name!r}. Available models: {[s.canonical_id for s in MODEL_SPECS]}"
    )


def _bind_paged_c_api(lib: ctypes.CDLL) -> None:
    lib.so4_engine_set_kv_int8.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.so4_engine_set_kv_int8.restype = None
    lib.so4_engine_init_paged.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.so4_engine_init_paged.restype = ctypes.c_int
    lib.so4_engine_kv_zero_block.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.so4_engine_kv_zero_block.restype = None
    lib.so4_engine_kv_copy_block.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.so4_engine_kv_copy_block.restype = None
    lib.so4_engine_slot_set_state.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.so4_engine_slot_set_state.restype = None
    lib.so4_engine_slot_update_blocks.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.so4_engine_slot_update_blocks.restype = None
    lib.so4_engine_slot_get_conv_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.so4_engine_slot_get_conv_state.restype = None
    lib.so4_engine_slot_get_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.so4_engine_slot_get_pos.restype = ctypes.c_int
    lib.so4_engine_slot_save_state.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.so4_engine_slot_save_state.restype = ctypes.c_int
    lib.so4_engine_slot_rollback_to_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.so4_engine_slot_rollback_to_step.restype = None
    lib.so4_engine_prefill_slot.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.so4_engine_prefill_slot.restype = None
    lib.so4_engine_step_slot_m8.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.so4_engine_step_slot_m8.restype = None
    lib.so4_engine_step_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.so4_engine_step_batch.restype = None
    lib.so4_engine_d1_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.so4_engine_d1_forward.restype = None


# ---------------------------------------------------------------------------
# 2. Zero-Copy 16-Token Block Manager & Radix Prefix Cache (KV + ConvState)
# ---------------------------------------------------------------------------
@dataclass
class _PrefixNode:
    block_hash: bytes
    parent_hash: bytes
    phys_blk: int
    conv_state: np.ndarray | None = None
    children: set[bytes] = field(default_factory=set)


def _compute_block_hash(parent_hash: bytes, block_tokens: list[int], media_tag: str = "") -> bytes:
    h = hashlib.sha256()
    h.update(parent_hash)
    h.update(np.asarray(block_tokens, dtype=np.int32).tobytes())
    if media_tag:
        h.update(b"|M|")
        h.update(media_tag.encode("utf-8"))
    return h.digest()


class RadixPrefixCache:
    """
    Manages the physical BF16 KV block pool [0..num_blocks-1] with:
      - Reference counting (`refcount > 0` means pinned by an active sequence)
      - Rolling SHA-256 radix tree of immutable 16-token blocks (supporting text AND multimodal SHA tags!)
      - ConvState snapshots attached at checkpoint blocks (639 KiB each)
      - LRU eviction of unpinned (`refcount == 0`) leaf blocks when pool runs low
    """
    ROOT_HASH = b"\x00" * 32

    def __init__(self, num_blocks: int, zero_block_fn, max_conv_snapshots: int = 512):
        self.num_blocks = num_blocks
        self._zero_block_fn = zero_block_fn
        self.max_conv_snapshots = max_conv_snapshots
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.refcount: list[int] = [0] * num_blocks
        self.nodes: OrderedDict[bytes, _PrefixNode] = OrderedDict()
        self.phys_to_hash: dict[int, bytes] = {}
        self.conv_lru: OrderedDict[bytes, None] = OrderedDict()
        self.total_hits: int = 0
        self.total_cached_tokens: int = 0
        self.total_prompt_tokens: int = 0

    def reset(self) -> None:
        self.free_blocks = deque(range(self.num_blocks))
        self.refcount = [0] * self.num_blocks
        self.nodes.clear()
        self.phys_to_hash.clear()
        self.conv_lru.clear()

    def stats(self) -> dict[str, Any]:
        pinned = sum(1 for r in self.refcount if r > 0)
        return {
            "total_blocks": self.num_blocks,
            "free_blocks": len(self.free_blocks),
            "cached_blocks": len(self.nodes),
            "pinned_blocks": pinned,
            "conv_snapshots": len(self.conv_lru),
            "prefix_cache_hits": self.total_hits,
            "cached_tokens_total": self.total_cached_tokens,
            "prompt_tokens_total": self.total_prompt_tokens,
        }

    def _evict_subtree(self, bh: bytes) -> list[int]:
        """Evict unpinned subtree rooted at `bh`; returns freed physical block IDs."""
        node = self.nodes.get(bh)
        if node is None:
            return []
        # Check entire subtree has refcount == 0
        stack = [bh]
        order = []
        while stack:
            cur = stack.pop()
            n = self.nodes.get(cur)
            if n is None:
                continue
            if self.refcount[n.phys_blk] > 0:
                return []
            order.append(cur)
            stack.extend(n.children)
        freed = []
        for cur in reversed(order):
            n = self.nodes.pop(cur, None)
            if n is None:
                continue
            self.conv_lru.pop(cur, None)
            if n.parent_hash in self.nodes:
                self.nodes[n.parent_hash].children.discard(cur)
            self.phys_to_hash.pop(n.phys_blk, None)
            freed.append(n.phys_blk)
        return freed

    def alloc_block(self) -> int:
        if self.free_blocks:
            pb = self.free_blocks.popleft()
            self.refcount[pb] = 1
            return pb
        # Pass 1: Evict oldest unpinned LEAF node first (preserves shared system/media root prefixes!)
        for bh in list(self.nodes.keys()):
            node = self.nodes.get(bh)
            if node is None or node.children or self.refcount[node.phys_blk] > 0:
                continue
            freed = self._evict_subtree(bh)
            if freed:
                for p in freed:
                    self._zero_block_fn(p)
                    self.free_blocks.append(p)
                pb = self.free_blocks.popleft()
                self.refcount[pb] = 1
                return pb
        # Pass 2: Fallback to oldest fully-unpinned subtree
        for bh in list(self.nodes.keys()):
            node = self.nodes.get(bh)
            if node is None or self.refcount[node.phys_blk] > 0:
                continue
            freed = self._evict_subtree(bh)
            if freed:
                for p in freed:
                    self._zero_block_fn(p)
                    self.free_blocks.append(p)
                pb = self.free_blocks.popleft()
                self.refcount[pb] = 1
                return pb
        raise RuntimeError("KV block pool exhausted: all physical blocks are currently pinned by active sequences")

    def alloc_blocks(self, count: int) -> list[int]:
        out = []
        try:
            for _ in range(count):
                out.append(self.alloc_block())
        except Exception:
            self.release_blocks(out)
            raise
        return out

    def pin_blocks(self, phys_blocks: list[int]) -> None:
        for pb in phys_blocks:
            self.refcount[pb] += 1

    def release_blocks(self, phys_blocks: list[int]) -> None:
        for pb in phys_blocks:
            if self.refcount[pb] > 0:
                self.refcount[pb] -= 1
            if self.refcount[pb] == 0 and pb not in self.phys_to_hash:
                self._zero_block_fn(pb)
                self.free_blocks.append(pb)

    def match_prefix(
        self, token_ids: list[int], block_media_tags: dict[int, str]
    ) -> tuple[list[int], list[bytes], np.ndarray | None, int]:
        """
        Walks the radix tree for full 16-token blocks of `token_ids`, keeping at least 1 token uncached.
        Returns `(matched_phys_blocks, matched_hashes, conv_state_copy, cached_tokens)`.
        Matched physical blocks are automatically PINNED (`refcount += 1`)!
        """
        n_tok = len(token_ids)
        self.total_prompt_tokens += n_tok
        # Must leave >= 1 token to prefill so we obtain fresh logits & hidden_state!
        max_full_blocks = (n_tok - 1) // KV_BLOCK_SIZE
        if max_full_blocks <= 0:
            return [], [], None, 0

        parent = self.ROOT_HASH
        matched_nodes: list[_PrefixNode] = []
        best_len = 0
        best_conv: np.ndarray | None = None

        for b in range(max_full_blocks):
            blk_toks = token_ids[b * KV_BLOCK_SIZE : (b + 1) * KV_BLOCK_SIZE]
            mtag = block_media_tags.get(b, "")
            bh = _compute_block_hash(parent, blk_toks, mtag)
            node = self.nodes.get(bh)
            if node is None:
                break
            matched_nodes.append(node)
            parent = bh
            if node.conv_state is not None:
                best_len = len(matched_nodes)
                best_conv = node.conv_state

        if best_len == 0 or best_conv is None:
            return [], [], None, 0

        kept = matched_nodes[:best_len]
        phys_blks = []
        hashes = []
        for nd in kept:
            self.nodes.move_to_end(nd.block_hash)
            if nd.block_hash in self.conv_lru:
                self.conv_lru.move_to_end(nd.block_hash)
            self.refcount[nd.phys_blk] += 1
            phys_blks.append(nd.phys_blk)
            hashes.append(nd.block_hash)

        cached_toks = best_len * KV_BLOCK_SIZE
        self.total_hits += 1
        self.total_cached_tokens += cached_toks
        return phys_blks, hashes, best_conv.copy(), cached_toks

    def insert_blocks(
        self,
        token_ids: list[int],
        block_media_tags: dict[int, str],
        block_table: list[int],
        n_full_blocks: int,
        conv_state_at_end: np.ndarray | None = None,
    ) -> list[int]:
        """
        Registers blocks `0 .. n_full_blocks - 1` into the radix tree.
        If a block hash already exists in the cache (race/duplicate prefix), seamlessly deduplicates
        the slot's block_table entry to the existing cached block and returns the updated block_table!
        Attaches `conv_state_at_end` to block `n_full_blocks - 1` if provided.
        """
        if n_full_blocks <= 0:
            return block_table
        parent = self.ROOT_HASH
        last_bh = None
        for b in range(n_full_blocks):
            blk_toks = token_ids[b * KV_BLOCK_SIZE : (b + 1) * KV_BLOCK_SIZE]
            if len(blk_toks) < KV_BLOCK_SIZE:
                break
            mtag = block_media_tags.get(b, "")
            bh = _compute_block_hash(parent, blk_toks, mtag)
            pb = block_table[b]
            existing = self.nodes.get(bh)
            if existing is not None:
                self.nodes.move_to_end(bh)
                if existing.phys_blk != pb:
                    # Deduplicate: pin existing cached block and release duplicate private block
                    self.refcount[existing.phys_blk] += 1
                    block_table[b] = existing.phys_blk
                    self.release_blocks([pb])
            else:
                # Only insert if pb isn't already bound to a different hash
                if pb not in self.phys_to_hash:
                    nd = _PrefixNode(block_hash=bh, parent_hash=parent, phys_blk=pb)
                    self.nodes[bh] = nd
                    self.phys_to_hash[pb] = bh
                    if parent in self.nodes:
                        self.nodes[parent].children.add(bh)
            parent = bh
            last_bh = bh

        if conv_state_at_end is not None and last_bh is not None and last_bh in self.nodes:
            self.nodes[last_bh].conv_state = conv_state_at_end.copy()
            self.conv_lru[last_bh] = None
            self.conv_lru.move_to_end(last_bh)
            # Cap memory used by ConvState snapshots (512 * 639 KiB = ~320 MiB max)
            while len(self.conv_lru) > self.max_conv_snapshots:
                old_bh, _ = self.conv_lru.popitem(last=False)
                old_nd = self.nodes.get(old_bh)
                if old_nd is not None:
                    old_nd.conv_state = None

        return block_table


# ---------------------------------------------------------------------------
# 3. Full OpenAI Sampler (Pure NumPy, AVX-512 Fast)
# ---------------------------------------------------------------------------
def sample_next_token(
    logits_f32: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    rep_history: list[int] | None = None,
    gen_counts: dict[int, int] | None = None,
    suppress_ids: list[int] | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    # Fast path for pure greedy with no penalties or suppressions
    has_pen = (
        (repetition_penalty != 1.0 and rep_history)
        or (frequency_penalty != 0.0 and gen_counts)
        or (presence_penalty != 0.0 and gen_counts)
    )
    if temperature <= 1e-6 and not has_pen and not suppress_ids:
        return int(np.argmax(logits_f32))

    scores = logits_f32.astype(np.float32, copy=True)

    if repetition_penalty != 1.0 and rep_history:
        uniq = np.unique(np.asarray(rep_history, dtype=np.int64))
        vals = scores[uniq]
        scores[uniq] = np.where(vals < 0.0, vals * repetition_penalty, vals / repetition_penalty)

    if gen_counts and (frequency_penalty != 0.0 or presence_penalty != 0.0):
        toks = np.fromiter(gen_counts.keys(), dtype=np.int64)
        cnts = np.fromiter(gen_counts.values(), dtype=np.float32)
        scores[toks] -= frequency_penalty * cnts + presence_penalty

    if suppress_ids:
        scores[suppress_ids] = -1e30

    if temperature <= 1e-6:
        return int(np.argmax(scores))

    scores /= float(temperature)

    # Top-K pre-filter using O(V) argpartition
    v_len = scores.shape[0]
    if top_k and 0 < top_k < v_len:
        k = int(top_k)
        idx = np.argpartition(scores, v_len - k)[v_len - k:]
        sub = scores[idx]
    else:
        idx = None
        sub = scores

    # Softmax in fp64 for numerical stability
    m = float(np.max(sub))
    probs = np.exp((sub - m).astype(np.float64))
    probs_sum = probs.sum()
    if not np.isfinite(probs_sum) or probs_sum <= 0.0:
        return int(idx[np.argmax(sub)] if idx is not None else np.argmax(sub))
    probs /= probs_sum

    # Min-P filter
    if min_p and min_p > 0.0:
        p_max = float(np.max(probs))
        mask = probs >= (min_p * p_max)
        if mask.any():
            probs = np.where(mask, probs, 0.0)
            probs /= probs.sum()

    # Top-P (nucleus) filter
    if top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(csum, top_p, side="right")) + 1
        cutoff = max(1, min(cutoff, len(order)))
        keep_order = order[:cutoff]
        keep_p = probs[keep_order]
        keep_p /= keep_p.sum()
        g = rng if rng is not None else np.random.default_rng()
        pick = int(g.choice(len(keep_order), p=keep_p))
        chosen = int(keep_order[pick])
        return int(idx[chosen]) if idx is not None else chosen

    g = rng if rng is not None else np.random.default_rng()
    chosen = int(g.choice(len(probs), p=probs))
    return int(idx[chosen]) if idx is not None else chosen

def _build_target_dist(
    logits_f32: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    rep_history: list[int] | None = None,
    gen_counts: dict[int, int] | None = None,
    suppress_ids: list[int] | None = None,
) -> tuple[np.ndarray | None, np.ndarray, int]:
    """Build exact post-penalty, post-filter target distribution (cand_ids, cand_probs, argmax_id).

    For greedy (temperature <= 1e-6), returns (None, empty, argmax_id).
    """
    scores = logits_f32.astype(np.float32, copy=True)

    if repetition_penalty != 1.0 and rep_history:
        uniq = np.unique(np.asarray(rep_history, dtype=np.int64))
        vals = scores[uniq]
        scores[uniq] = np.where(vals < 0.0, vals * repetition_penalty, vals / repetition_penalty)

    if gen_counts and (frequency_penalty != 0.0 or presence_penalty != 0.0):
        toks = np.fromiter(gen_counts.keys(), dtype=np.int64)
        cnts = np.fromiter(gen_counts.values(), dtype=np.float32)
        scores[toks] -= frequency_penalty * cnts + presence_penalty

    if suppress_ids:
        scores[suppress_ids] = -1e30

    if temperature <= 1e-6:
        return None, np.empty(0, dtype=np.float64), int(np.argmax(scores))

    scores /= float(temperature)
    v_len = scores.shape[0]
    if top_k and 0 < top_k < v_len:
        k = int(top_k)
        idx = np.argpartition(scores, v_len - k)[v_len - k:]
        sub = scores[idx]
    else:
        idx = None
        sub = scores

    m = float(np.max(sub))
    probs = np.exp((sub - m).astype(np.float64))
    probs_sum = probs.sum()
    if not np.isfinite(probs_sum) or probs_sum <= 0.0:
        best = int(idx[np.argmax(sub)] if idx is not None else np.argmax(sub))
        return None, np.empty(0, dtype=np.float64), best
    probs /= probs_sum

    if min_p and min_p > 0.0:
        p_max = float(np.max(probs))
        mask = probs >= (min_p * p_max)
        if mask.any():
            probs = np.where(mask, probs, 0.0)
            probs /= probs.sum()

    if top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(csum, top_p, side="right")) + 1
        cutoff = max(1, min(cutoff, len(order)))
        keep = order[:cutoff]
        keep_p = probs[keep]
        keep_p /= keep_p.sum()
        cand_ids = idx[keep] if idx is not None else keep
        return cand_ids, keep_p, int(cand_ids[0])

    return idx, probs, int(idx[np.argmax(probs)] if idx is not None else np.argmax(probs))


def verify_draft_token(
    logits_f32: np.ndarray,
    draft_tok: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    rep_history: list[int] | None = None,
    gen_counts: dict[int, int] | None = None,
    suppress_ids: list[int] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[bool, int]:
    """Lossless speculative verification for a deterministic draft token under arbitrary sampling.

    Because the n-gram proposer proposes draft_tok with q(d)=1, accepting with probability p(d)
    and otherwise resampling from normalize(p with p(d)=0) preserves the exact target distribution p.
    """
    cand_ids, probs, argmax_id = _build_target_dist(
        logits_f32,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        rep_history=rep_history,
        gen_counts=gen_counts,
        suppress_ids=suppress_ids,
    )
    if probs.size == 0:
        return (draft_tok == argmax_id), argmax_id

    g = rng if rng is not None else np.random.default_rng()
    if cand_ids is None:
        p_d = float(probs[draft_tok]) if 0 <= draft_tok < probs.size else 0.0
        pos_d = draft_tok if 0 <= draft_tok < probs.size else -1
    else:
        matches = np.nonzero(cand_ids == draft_tok)[0]
        if matches.size > 0:
            pos_d = int(matches[0])
            p_d = float(probs[pos_d])
        else:
            pos_d = -1
            p_d = 0.0

    if p_d > 0.0 and float(g.random()) < p_d:
        return True, draft_tok

    # Rejected: resample from exact residual distribution (p with draft_tok removed)
    res_p = probs.copy()
    if pos_d >= 0:
        res_p[pos_d] = 0.0
    rem = float(res_p.sum())
    if not np.isfinite(rem) or rem <= 0.0:
        return True, draft_tok
    res_p /= rem
    pick = int(g.choice(len(res_p), p=res_p))
    tok = int(cand_ids[pick]) if cand_ids is not None else pick
    return False, tok



# ---------------------------------------------------------------------------
# 4. Request & Event Types
# ---------------------------------------------------------------------------
@dataclass
class SamplingParams:
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: list[str] = field(default_factory=list)
    seed: int | None = None
    audio_temperature: float = 0.4
    audio_repetition_penalty: float = 1.2


@dataclass
class StreamEvent:
    kind: str  # "delta" | "done" | "error"
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    audio_wav_b64: str | None = None
    audio_transcript: str | None = None
    audio_id: str | None = None
    error: str | None = None
    prefill_ms: float = 0.0
    decode_ms: float = 0.0


@dataclass
class GenerationRequest:
    req_id: str
    model: str
    is_chat: bool
    messages: list[dict[str, Any]] | None = None
    raw_prompt: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    enable_thinking: bool | None = None
    reasoning_effort: str | float | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    modalities: list[str] = field(default_factory=lambda: ["text"])
    use_audio_in_video: bool = False
    video_fps: float = 2.0
    video_max_frames: int = 16
    sampling: SamplingParams = field(default_factory=SamplingParams)
    loop: asyncio.AbstractEventLoop | None = None
    out_queue: asyncio.Queue | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class DecisionRequest:
    req_id: str
    model: str = "d1-Omni-2B"
    state: Any = None
    questions: dict[str, Any] = field(default_factory=dict)
    media: list[Any] | None = None
    assets: dict[str, Any] | None = None
    score_readout: str = "median"
    abstain_below: float | None = None
    set_size: int | None = None
    loop: asyncio.AbstractEventLoop | None = None
    future: asyncio.Future | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _ControlRequest:
    action: str  # "evict"
    model: str
    done_event: threading.Event = field(default_factory=threading.Event)
    error: str | None = None


@dataclass
class _ActiveSlot:
    slot_id: int
    req: GenerationRequest
    prep: PreparedPrompt
    block_table: list[int]
    all_token_ids: list[int]
    parser: StreamingResponseParser | None
    rng: np.random.Generator
    proposer: NgramDraftProposer
    cached_tokens: int
    prompt_tokens: int
    prefill_ms: float
    decode_t0: float
    # Per-step state
    last_logits: np.ndarray
    last_hidden: np.ndarray
    last_token_id: int = -1
    gen_tokens: list[int] = field(default_factory=list)
    gen_counts: dict[int, int] = field(default_factory=dict)
    raw_text_acc: str = ""
    prev_decoded_len: int = 0
    # Omni audio output state machine
    output_mode: str = "text"  # "text" | "interleaved" | "audio"
    speaking: bool = False
    slots_left: int = 6
    text_done: bool = False
    audio_done: bool = False
    audio_frames: list[Any] = field(default_factory=list)
    audio_hist: deque = field(default_factory=lambda: deque(maxlen=64))
    next_embed: np.ndarray | None = None  # [H] float32 queued for next batch step
    finished: bool = False
    finish_reason: str = "stop"
    first_token_emitted: bool = False


@dataclass
class _ResidentEngine:
    spec: ModelSpec
    npu: So4NpuModel
    cache: RadixPrefixCache
    conv_state_elems: int


# ---------------------------------------------------------------------------
# 5. Continuous Batching Engine Scheduler (Single Dedicated Worker Thread)
# ---------------------------------------------------------------------------
class EngineScheduler:
    def __init__(
        self,
        repo_root: str | None = None,
        models_dir: str | None = None,
        model_dir: str | None = None,
        default_model: str = "LFM3-Omni-2B",
        max_seq: int = 8192,
        max_batch: int = 8,
        num_kv_blocks: int = 2048,
        kv_dtype: str = "int8",
        auto_swap: bool = True,
        enable_spec: bool = True,
        enable_dspark: bool = True,
        dspark_dir: str | None = None,
        max_resident: int = 1,
        warm_mm: bool = True,
        preload_all: bool = False,
        allowed_models: list[str] | None = None,
    ):
        self.repo_root = os.path.abspath(
            repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        self.models_dir = os.path.abspath(models_dir or os.path.join(self.repo_root, "models"))
        if model_dir:
            custom_spec = register_custom_model_dir(model_dir)
            self.default_model = custom_spec.canonical_id
        else:
            self.default_model = resolve_model_spec(default_model).canonical_id
        self.max_seq = max_seq
        self.max_batch = min(max(1, max_batch), 8)
        self.num_kv_blocks = num_kv_blocks
        self.kv_dtype = kv_dtype.strip().lower()
        if self.kv_dtype not in ("int8", "bf16"):
            raise ValueError(f"kv_dtype must be 'int8' or 'bf16', got {kv_dtype!r}")
        self.auto_swap = auto_swap
        self.enable_spec = enable_spec
        self.enable_dspark = bool(enable_dspark)
        self.dspark_dir = os.path.abspath(dspark_dir) if dspark_dir else None
        self.max_resident = max(1, int(max_resident))
        self.warm_mm = bool(warm_mm)
        self.preload_all = bool(preload_all)
        if allowed_models is not None:
            self._allowed_models: set[str] | None = {resolve_model_spec(m).canonical_id for m in allowed_models}
            if self.default_model not in self._allowed_models and self._allowed_models:
                self.default_model = next(s.canonical_id for s in MODEL_SPECS if s.canonical_id in self._allowed_models)
        else:
            self._allowed_models = None

        self.start_time = time.time()
        self._req_queue: queue.Queue[GenerationRequest | DecisionRequest | _ControlRequest | None] = queue.Queue()
        self._stop_flag = threading.Event()
        self._ready_event = threading.Event()
        self._init_error: Exception | None = None

        self._shared_rt: SharedXdnaRuntime | None = None
        self._assets_cache: dict[str, ModelWeightAssets] = {}
        self._cpu_cache: dict[str, tuple[OmniRuntime, Tokenizer, ChatProtocol, D1DecisionRuntime | None]] = {}
        self._resident: OrderedDict[str, _ResidentEngine] = OrderedDict()

        self.active_spec: ModelSpec | None = None
        self.npu: So4NpuModel | None = None
        self.omni: OmniRuntime | None = None
        self.d1: D1DecisionRuntime | None = None
        self.tokenizer: Tokenizer | None = None
        self.protocol: ChatProtocol | None = None
        self.cache: RadixPrefixCache | None = None
        self._conv_state_elems: int = 0

        self._active_slots: dict[int, _ActiveSlot] = {}
        self._free_slot_ids: deque[int] = deque()
        self._pending_reqs: deque[GenerationRequest | DecisionRequest] = deque()
        self._lock = threading.Lock()
        self._stats_snapshot: dict[str, Any] = {}
        self._total_requests = 0
        self._total_decisions = 0
        self._total_generated_tokens = 0
        self._spec_attempts = 0
        self._spec_drafted = 0
        self._spec_accepted = 0
        self._dspark: DsparkDraftEngine | None = None
        self._dspark_slot_id: int = -1
        self._dspark_attempts = 0
        self._dspark_drafted = 0
        self._dspark_accepted = 0
        self._ngram_attempts = 0
        self._ngram_drafted = 0
        self._ngram_accepted = 0
        self._total_swaps = 0
        self._last_swap_ms: float = 0.0
        self._last_swap_mode: str = "init"

        self._worker = threading.Thread(target=self._run_loop, name="xdna-engine-scheduler", daemon=True)

    def start(self) -> None:
        self._worker.start()
        self._ready_event.wait()
        if self._init_error is not None:
            raise self._init_error

    def stop(self) -> None:
        self._stop_flag.set()
        self._req_queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=15)

    def submit(self, req: GenerationRequest) -> None:
        self._req_queue.put(req)

    def submit_decision(self, req: DecisionRequest) -> None:
        self._req_queue.put(req)

    def allowed_specs(self) -> list[ModelSpec]:
        with self._lock:
            allowed = set(self._allowed_models) if self._allowed_models is not None else None
        if allowed is None:
            return list(MODEL_SPECS)
        return [s for s in MODEL_SPECS if s.canonical_id in allowed]

    def is_model_allowed(self, canonical_id: str) -> bool:
        with self._lock:
            if self._allowed_models is None:
                return True
            return canonical_id in self._allowed_models

    def set_model_enabled(self, model_name: str, enabled: bool, wait_timeout: float = 60.0) -> None:
        cid = resolve_model_spec(model_name).canonical_id
        with self._lock:
            if self._allowed_models is None:
                self._allowed_models = {s.canonical_id for s in MODEL_SPECS}
            if enabled:
                self._allowed_models.add(cid)
            else:
                self._allowed_models.discard(cid)
                if not self._allowed_models:
                    self._allowed_models.add(cid)
                    raise ValueError("Cannot disable the last remaining model on this server")
                if self.default_model == cid:
                    self.default_model = next(s.canonical_id for s in MODEL_SPECS if s.canonical_id in self._allowed_models)
        if not enabled and self._worker.is_alive():
            ctrl = _ControlRequest(action="evict", model=cid)
            self._req_queue.put(ctrl)
            if not ctrl.done_event.wait(timeout=wait_timeout):
                raise TimeoutError(f"Timed out waiting to evict {cid} from scheduler")
            if ctrl.error:
                raise RuntimeError(ctrl.error)

    def health(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._stats_snapshot)
        snap["uptime_sec"] = round(time.time() - self.start_time, 2)
        snap["available_models"] = [s.canonical_id for s in self.allowed_specs()]
        snap["auto_swap"] = self.auto_swap
        return snap

    def _update_health_snapshot(self) -> None:
        cstats = self.cache.stats() if self.cache else {}
        with self._lock:
            self._stats_snapshot = {
                "status": "ok" if self.npu is not None else "loading",
                "active_model": self.active_spec.canonical_id if self.active_spec else None,
                "is_omni": self.active_spec.is_omni if self.active_spec else False,
                "has_audio_out": bool(self.omni and self.omni.has_audio_out),
                "has_decisions": self.d1 is not None,
                "kv_dtype": self.kv_dtype,
                "max_seq": self.max_seq,
                "max_batch": self.max_batch,
                "active_requests": len(self._active_slots),
                "queued_requests": len(self._pending_reqs) + self._req_queue.qsize(),
                "total_requests": self._total_requests,
                "total_decisions": self._total_decisions,
                "total_generated_tokens": self._total_generated_tokens,
                "spec_attempts": self._spec_attempts,
                "spec_drafted": self._spec_drafted,
                "spec_accepted": self._spec_accepted,
                "spec_accept_rate": round(self._spec_accepted / max(1, self._spec_drafted), 4),
                "dspark_enabled": self._dspark is not None,
                "dspark_attempts": self._dspark_attempts,
                "dspark_drafted": self._dspark_drafted,
                "dspark_accepted": self._dspark_accepted,
                "dspark_accept_rate": round(self._dspark_accepted / max(1, self._dspark_drafted), 4),
                "dspark_mean_accept_len": round(
                    (self._dspark_accepted + self._dspark_attempts) / max(1, self._dspark_attempts), 3
                ) if self._dspark_attempts > 0 else 0.0,
                "dspark_timing": self._dspark.timing() if self._dspark is not None else None,
                "ngram_attempts": self._ngram_attempts,
                "ngram_drafted": self._ngram_drafted,
                "ngram_accepted": self._ngram_accepted,
                "ngram_accept_rate": round(self._ngram_accepted / max(1, self._ngram_drafted), 4),
                "model_swaps": self._total_swaps,
                "last_swap_ms": self._last_swap_ms,
                "last_swap_mode": self._last_swap_mode,
                "max_resident": self.max_resident,
                "warm_mm": self.warm_mm,
                "resident_models": list(self._resident.keys()),
                "kv_cache": cstats,
            }

    def _shutdown_all(self) -> None:
        if self._dspark is not None:
            try:
                self._dspark.close()
            except Exception as exc:
                print(f"[SCHED] Warning closing DSpark draft engine: {exc}", flush=True)
            self._dspark = None
            self._dspark_slot_id = -1
        for b in list(self._resident.values()):
            try:
                b.npu.close()
            except Exception as exc:
                print(f"[SCHED] Warning closing resident NPU model {b.spec.canonical_id}: {exc}", flush=True)
        self._resident.clear()
        self._cpu_cache.clear()
        self._assets_cache.clear()
        if self._shared_rt is not None:
            try:
                self._shared_rt.close()
            except Exception as exc:
                print(f"[SCHED] Warning closing SharedXdnaRuntime: {exc}", flush=True)
            self._shared_rt = None
        self.npu = None
        self.omni = None
        self.d1 = None
        self.tokenizer = None
        self.protocol = None
        self.cache = None
        self.active_spec = None
        gc.collect()

    def _resolve_model_dirs(self, spec: ModelSpec) -> tuple[str, str]:
        """Resolve (so4_dir, hf_dir) supporting unified HF checkpoints and split local layouts."""
        if spec.custom_dir:
            return spec.custom_dir, spec.custom_dir

        for cand_name in (spec.unified_dirname, spec.canonical_id):
            cand = os.path.join(self.models_dir, cand_name)
            if os.path.exists(os.path.join(cand, "manifest_so4.json")) and os.path.exists(os.path.join(cand, "tokenizer.json")):
                return cand, cand

        so4_split = os.path.join(self.models_dir, spec.so4_relpath)
        hf_split = os.path.join(self.models_dir, spec.hf_relpath)
        if os.path.exists(os.path.join(so4_split, "manifest_so4.json")) and os.path.exists(os.path.join(hf_split, "tokenizer.json")):
            return so4_split, hf_split

        hint = (
            f" Download it with:\n"
            f"  hf download {spec.hf_repo_id} --local-dir {os.path.join(self.models_dir, spec.unified_dirname)}"
            if spec.hf_repo_id else ""
        )
        raise FileNotFoundError(
            f"Could not find SO4-3.00 checkpoint for {spec.canonical_id} in {self.models_dir}.{hint}"
        )

    def _ensure_shared_rt(self) -> SharedXdnaRuntime:
        if self._shared_rt is None:
            kern_dir = os.path.join(self.repo_root, "kernels", "so4")
            hal_path = os.path.join(self.repo_root, "libxdna_hal" + (".dll" if os.name == "nt" else ".so"))
            self._shared_rt = SharedXdnaRuntime(kernel_dir=kern_dir, hal_path=hal_path)
            _bind_paged_c_api(self._shared_rt.lib)
        return self._shared_rt

    def _get_assets(self, spec: ModelSpec) -> tuple[ModelWeightAssets, str]:
        so4_dir, hf_dir = self._resolve_model_dirs(spec)
        cid = spec.canonical_id
        assets = self._assets_cache.get(cid)
        if assets is None:
            assets = ModelWeightAssets(so4_dir, max_seq=self.max_seq)
            self._assets_cache[cid] = assets
        return assets, hf_dir

    def _get_cpu_components(self, spec: ModelSpec, hf_dir: str, npu: So4NpuModel) -> tuple[OmniRuntime, Tokenizer, ChatProtocol, D1DecisionRuntime | None]:
        cid = spec.canonical_id
        cached = self._cpu_cache.get(cid)
        if cached is not None:
            omni, tok, proto, d1 = cached
            if d1 is not None:
                d1.npu = npu
            return omni, tok, proto, d1
        tok_path = os.path.join(hf_dir, "tokenizer.json")
        omni = OmniRuntime(hf_dir, num_threads=16)
        tok = Tokenizer.from_file(tok_path)
        proto = ChatProtocol.from_model_dir(hf_dir, tokenizer=tok)
        d1 = D1DecisionRuntime(hf_dir, npu, omni) if (spec.has_d1 or cid == "d1-Omni-2B") else None
        if self.warm_mm:
            self._cpu_cache[cid] = (omni, tok, proto, d1)
        return omni, tok, proto, d1

    def _new_prefix_cache(self, npu: So4NpuModel) -> RadixPrefixCache:
        def _zero_blk(pb: int):
            npu.lib.so4_engine_kv_zero_block(npu.eng, pb)
        return RadixPrefixCache(self.num_kv_blocks, _zero_blk, max_conv_snapshots=2048)

    def _activate_bundle(self, bundle: _ResidentEngine, omni: OmniRuntime, tok: Tokenizer, proto: ChatProtocol, d1: D1DecisionRuntime | None) -> None:
        if self._dspark is not None:
            self._dspark.close()
            self._dspark = None
            self._dspark_slot_id = -1
        self.active_spec = bundle.spec
        self.npu = bundle.npu
        self.cache = bundle.cache
        self._conv_state_elems = bundle.conv_state_elems
        self.omni = omni
        self.tokenizer = tok
        self.protocol = proto
        self.d1 = d1
        if self.enable_spec and self.enable_dspark and bundle.npu.H == 2048 and bundle.npu.n_layers == 24:
            cand_dirs: list[str] = []
            if self.dspark_dir:
                cand_dirs.append(self.dspark_dir)
            mdir = getattr(bundle.npu, "model_dir", None)
            if mdir:
                cand_dirs.append(os.path.join(os.path.abspath(mdir), "dspark"))
                cand_dirs.append(os.path.join(os.path.dirname(os.path.abspath(mdir)), "LFM3-1.7B-DSpark-so4-v2"))
            cand_dirs.append(os.path.join(self.models_dir, "LFM3-1.7B-HTR-SO4", "dspark"))
            cand_dirs.append(os.path.join(self.models_dir, "LFM3-1.7B-DSpark-so4-v2"))
            for cdir in cand_dirs:
                if os.path.exists(os.path.join(cdir, "manifest_dspark_so4.json")):
                    self._dspark = DsparkDraftEngine(
                        cdir, bundle.npu.lib, bundle.npu.eng, bundle.npu.embed, self.max_seq
                    )
                    break
        if d1 is not None:
            d1.npu = bundle.npu
        self._free_slot_ids = deque(range(self.max_batch))
        self._active_slots.clear()

    def _preload_all_models(self) -> None:
        """Optionally pre-warm all installed shipped models at startup."""
        allowed = self.allowed_specs()
        default_sp = resolve_model_spec(self.default_model)
        order = [sp for sp in allowed if sp.canonical_id != default_sp.canonical_id]
        if self.max_resident >= len(allowed):
            for sp in order:
                try:
                    self._resolve_model_dirs(sp)
                except FileNotFoundError:
                    continue
                self._load_model(sp, count_swap=False)
            self._load_model(default_sp, count_swap=False)
        else:
            # Low-RAM mode: pre-warm CPU multimodal towers, tokenizers, params, and OS page cache
            for sp in order:
                try:
                    assets, hf_dir = self._get_assets(sp)
                except FileNotFoundError:
                    continue
                t0 = time.perf_counter()
                assets.warm_page_cache()
                if self.warm_mm and self.npu is not None:
                    self._get_cpu_components(sp, hf_dir, self.npu)
                print(f"[SCHED] Pre-warmed {sp.canonical_id} CPU/page-cache in {(time.perf_counter() - t0) * 1e3:.0f}ms", flush=True)

    def _load_model(self, spec: ModelSpec, count_swap: bool = True) -> None:
        cid = spec.canonical_id
        if self.active_spec is not None and self.active_spec.canonical_id == cid:
            return
        t0 = time.perf_counter()
        is_swap = self.active_spec is not None
        prev_id = self.active_spec.canonical_id if is_swap else None
        if is_swap and count_swap:
            self._total_swaps += 1

        # FAST PATH 1 (< 1 ms): Already resident on NPU!
        if cid in self._resident:
            self._resident.move_to_end(cid)
            bundle = self._resident[cid]
            _, hf_dir = self._resolve_model_dirs(spec)
            omni, tok, proto, d1 = self._get_cpu_components(spec, hf_dir, bundle.npu)
            self._activate_bundle(bundle, omni, tok, proto, d1)
            dt_ms = (time.perf_counter() - t0) * 1e3
            self._last_swap_ms = round(dt_ms, 2)
            self._last_swap_mode = "resident_ptr"
            print(f"[SCHED] Instant resident swap {prev_id} -> {cid} in {dt_ms:.2f}ms (prefix cache preserved!)", flush=True)
            self._update_health_snapshot()
            return

        rt = self._ensure_shared_rt()
        assets, hf_dir = self._get_assets(spec)

        # FAST PATH 2 (~45-80 ms, Low-RAM): Reuse LRU NPU engine + w_slab BO + KV pool in-place!
        if len(self._resident) >= self.max_resident:
            evict_id, lru = self._resident.popitem(last=False)
            if lru.npu.shape_signature() == assets.shape_sig:
                omni, tok, proto, d1 = self._get_cpu_components(spec, hf_dir, lru.npu)
                timings = lru.npu.hot_rebind(assets, tokenizer=tok)
                # Reset prefix cache over the reused KV pool
                new_cache = self._new_prefix_cache(lru.npu)
                ck1 = max(1, lru.npu.conv_k - 1)
                bundle = _ResidentEngine(spec=spec, npu=lru.npu, cache=new_cache, conv_state_elems=lru.npu.n_layers * ck1 * lru.npu.H)
                self._resident[cid] = bundle
                self._activate_bundle(bundle, omni, tok, proto, d1)
                dt_ms = (time.perf_counter() - t0) * 1e3
                self._last_swap_ms = round(dt_ms, 2)
                self._last_swap_mode = "warm_rebind"
                print(
                    f"[SCHED] Low-RAM warm-swap {evict_id} -> {cid} in {dt_ms:.1f}ms "
                    f"(copy={timings['copy_ms']}ms, rebind={timings['rebind_ms']}ms, kv_dtype={self.kv_dtype})",
                    flush=True,
                )
                self._update_health_snapshot()
                return
            else:
                # Different model dimensions: destroy LRU NPU engine cleanly, keep shared_rt alive
                lru.npu.close()
                gc.collect()

        # COLD / NEW RESIDENT SLOT: Allocate engine on persistent SharedXdnaRuntime (reusing ctx + 28 ELFs!)
        tok_path = os.path.join(hf_dir, "tokenizer.json")
        npu = So4NpuModel(
            assets.model_dir,
            tokenizer_path=tok_path,
            kernel_dir=os.path.join(self.repo_root, "kernels", "so4"),
            max_seq=self.max_seq,
            shared_rt=rt,
            assets=assets,
        )
        npu.lib.so4_engine_set_kv_int8(npu.eng, 1 if self.kv_dtype == "int8" else 0)
        rc = npu.lib.so4_engine_init_paged(npu.eng, self.max_batch, self.num_kv_blocks)
        if rc != 0:
            npu.close()
            raise RuntimeError(f"so4_engine_init_paged failed with rc={rc}")

        omni, tok, proto, d1 = self._get_cpu_components(spec, hf_dir, npu)
        ck1 = max(1, npu.conv_k - 1)
        bundle = _ResidentEngine(
            spec=spec,
            npu=npu,
            cache=self._new_prefix_cache(npu),
            conv_state_elems=npu.n_layers * ck1 * npu.H,
        )
        self._resident[cid] = bundle
        self._activate_bundle(bundle, omni, tok, proto, d1)

        dt_ms = (time.perf_counter() - t0) * 1e3
        self._last_swap_ms = round(dt_ms, 2)
        self._last_swap_mode = "cold_load" if is_swap else "init"
        print(
            f"[SCHED] Ready: {cid} loaded in {dt_ms / 1e3:.2f}s "
            f"(kv_dtype={self.kv_dtype}, max_seq={self.max_seq}, max_batch={self.max_batch}, "
            f"kv_blocks={self.num_kv_blocks} = {self.num_kv_blocks * KV_BLOCK_SIZE} tok, "
            f"resident={len(self._resident)}/{self.max_resident}, d1={d1 is not None})",
            flush=True,
        )
        self._update_health_snapshot()

    def _emit(self, req: GenerationRequest, ev: StreamEvent) -> None:
        if req.loop is not None and req.out_queue is not None:
            try:
                req.loop.call_soon_threadsafe(req.out_queue.put_nowait, ev)
            except RuntimeError:
                pass

    def _compute_checkpoints(self, token_ids: list[int], cached_tokens: int) -> list[int]:
        """
        Determines smart 16-token-aligned ConvState checkpoint positions during prefill:
          - End of system prompt / message turns and media spans (`protocol.boundary_ids`)
          - Every 512 tokens (exact native NPU turbo prefill chunk size -> 0.00ms overhead!)
          - Final full 16-token block before the tail (`((M - 1) // 16) * 16`)
        """
        M = len(token_ids)
        last_full = ((M - 1) // KV_BLOCK_SIZE) * KV_BLOCK_SIZE
        if last_full <= cached_tokens:
            return []

        pts: set[int] = set()
        # Natural semantic boundaries (first 4 message/vision endings)
        boundary_ids = self.protocol.boundary_ids if self.protocol is not None else set()
        sem_hits = 0
        for idx, tid in enumerate(token_ids):
            if tid in boundary_ids:
                b = ((idx + 1) // KV_BLOCK_SIZE) * KV_BLOCK_SIZE
                if cached_tokens < b <= last_full and b >= 32:
                    pts.add(b)
                    sem_hits += 1
                    if sem_hits >= 4:
                        break
        # 512-token aligned boundaries (zero NPU chunking penalty)
        p512 = ((cached_tokens // 512) + 1) * 512
        while p512 <= last_full:
            pts.add(p512)
            p512 += 512
        pts.add(last_full)

        # Merge checkpoints closer than 32 tokens (except keeping last_full)
        ordered = sorted(pts)
        pruned: list[int] = []
        for p in ordered:
            if not pruned or (p - pruned[-1] >= 32) or p == last_full:
                pruned.append(p)
        return pruned

    def _ensure_slot_blocks(self, slot: _ActiveSlot, needed_tokens: int) -> None:
        need_blks = (needed_tokens + KV_BLOCK_SIZE - 1) // KV_BLOCK_SIZE
        cur = len(slot.block_table)
        if need_blks > cur:
            extra = self.cache.alloc_blocks(need_blks - cur)
            slot.block_table.extend(extra)
            blk_arr = (ctypes.c_int * len(slot.block_table))(*slot.block_table)
            self.npu.lib.so4_engine_slot_update_blocks(
                self.npu.eng, slot.slot_id, blk_arr, len(slot.block_table)
            )

    def _snapshot_conv(self, slot_id: int) -> np.ndarray:
        buf = np.empty(self._conv_state_elems, dtype=np.float32)
        self.npu.lib.so4_engine_slot_get_conv_state(self.npu.eng, slot_id, buf.ctypes.data)
        return buf

    def _prefill_segment(
        self,
        slot_id: int,
        emb: np.ndarray,
        need_outputs: bool = False,
        dspark_pos: int | None = None,
        dspark_tokens: list[int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Optimal threshold dispatcher for slot prefill:
          - M <= 32: uses fast M=8 decode path (`so4_engine_step_slot_m8`, ~15-22ms per 8 tokens!)
                     -> 3x-4.5x faster TTFT on prefix-cache hits and short chat prompts!
          - M >  32: uses 32-core XDNA2 turbo prefill (`so4_engine_prefill_slot`, up to 7,290 tok/s!)
        """
        M = emb.shape[0]
        emb_c = np.ascontiguousarray(emb, dtype=np.float32)
        do_dspark = (
            self._dspark is not None
            and dspark_pos is not None
            and dspark_tokens is not None
            and len(dspark_tokens) == M
        )
        if M <= 32:
            logits_out = None
            hidden_out = None
            for off in range(0, M, 8):
                chunk = np.ascontiguousarray(emb_c[off : min(off + 8, M)], dtype=np.float32)
                cM = chunk.shape[0]
                is_last = (off + cM == M) and need_outputs
                if is_last:
                    lg_buf = np.empty((cM, self.npu.vocab_pad), dtype=np.float32)
                    am_buf = (ctypes.c_int * cM)()
                    h_buf = np.empty((cM, self.npu.H), dtype=np.float32)
                    self.npu.lib.so4_engine_step_slot_m8(
                        self.npu.eng, slot_id, chunk.ctypes.data, cM,
                        lg_buf.ctypes.data, am_buf, h_buf.ctypes.data,
                    )
                    logits_out = lg_buf[-1, : self.npu.vocab_size].copy()
                    hidden_out = h_buf[-1].copy()
                else:
                    self.npu.lib.so4_engine_step_slot_m8(
                        self.npu.eng, slot_id, chunk.ctypes.data, cM, 0, 0, 0
                    )
                if do_dspark:
                    self._dspark.ingest(dspark_pos + off, dspark_tokens[off : off + cM])
            return logits_out, hidden_out

        if need_outputs:
            logits_pad = np.empty(self.npu.vocab_pad, dtype=np.float32)
            argmax = ctypes.c_int(0)
            hidden = np.empty(self.npu.H, dtype=np.float32)
            self.npu.lib.so4_engine_prefill_slot(
                self.npu.eng, slot_id, emb_c.ctypes.data, M,
                logits_pad.ctypes.data, ctypes.byref(argmax), hidden.ctypes.data,
            )
            if do_dspark:
                self._dspark.ingest(dspark_pos, dspark_tokens)
            return logits_pad[: self.npu.vocab_size].copy(), hidden
        self.npu.lib.so4_engine_prefill_slot(self.npu.eng, slot_id, emb_c.ctypes.data, M, 0, 0, 0)
        if do_dspark:
            self._dspark.ingest(dspark_pos, dspark_tokens)
        return None, None

    def _admit_request(self, req: GenerationRequest, slot_id: int) -> _ActiveSlot | None:
        assert self.npu is not None and self.tokenizer is not None and self.cache is not None
        t_start = time.perf_counter()
        try:
            # Determine output mode
            mods = [m.lower() for m in (req.modalities or ["text"])]
            want_audio = "audio" in mods
            want_text = "text" in mods
            if want_audio:
                if not (self.omni and self.omni.has_audio_out):
                    raise ValueError(
                        f"Model {self.active_spec.canonical_id} does not support audio output "
                        f"(use LFM3-Omni-2B for modalities=['text', 'audio'])"
                    )
                output_mode = "interleaved" if want_text else "audio"
            else:
                output_mode = "text"

            # Build prompt & encode any vision/video/audio media
            assert self.protocol is not None
            if req.is_chat:
                prep = build_chat_prompt(
                    messages=req.messages or [],
                    tokenizer=self.tokenizer,
                    embed_fn=self.npu.embed,
                    omni_runtime=self.omni,
                    tools=req.tools,
                    tool_choice=req.tool_choice,
                    enable_thinking=req.enable_thinking,
                    is_omni_model=self.active_spec.is_omni,
                    output_mode=output_mode,
                    use_audio_in_video=req.use_audio_in_video,
                    video_fps=req.video_fps,
                    video_max_frames=req.video_max_frames,
                    protocol=self.protocol,
                    reasoning_effort=req.reasoning_effort,
                    chat_template_kwargs=req.chat_template_kwargs,
                )
            else:
                raw_p = req.raw_prompt or ""
                ids = self.tokenizer.encode(raw_p, add_special_tokens=False).ids
                if self.protocol.bos_id is not None and (not ids or ids[0] != self.protocol.bos_id):
                    ids = [self.protocol.bos_id] + ids
                prep = PreparedPrompt(
                    token_ids=ids,
                    inputs_embeds=None,
                    block_media_tags={},
                    started_in_thinking=False,
                    output_mode="text",
                    tool_schemas={},
                    prompt_text=raw_p,
                )

            prompt_len = len(prep.token_ids)
            if prompt_len == 0:
                raise ValueError("Empty prompt after tokenization")
            if prompt_len >= self.max_seq - 4:
                raise ValueError(f"Prompt length {prompt_len} exceeds max_seq {self.max_seq}")

            # Prefix Cache lookup (zero-copy 16-token KV blocks + ConvState snapshot!)
            matched_blks, _, conv_in, cached_tokens = self.cache.match_prefix(
                prep.token_ids, prep.block_media_tags
            )
            # If DSpark is active and a small (<=512 tok) foreign cache hit doesn't match DSpark's KV,
            # pay ~10-15ms once to prefill fresh so DSpark accelerates the entire decode turn!
            if (
                self._dspark is not None
                and len(self._active_slots) == 0
                and output_mode == "text"
                and prep.inputs_embeds is None
                and 0 < cached_tokens <= 512
                and not (
                    cached_tokens <= len(self._dspark.ctx_tokens)
                    and self._dspark.ctx_tokens[:cached_tokens] == prep.token_ids[:cached_tokens]
                )
            ):
                self.cache.release_blocks(matched_blks)
                matched_blks = []
                conv_in = None
                cached_tokens = 0
            need_blks = (prompt_len + KV_BLOCK_SIZE - 1) // KV_BLOCK_SIZE
            extra_blks = self.cache.alloc_blocks(max(0, need_blks - len(matched_blks)))
            block_table = matched_blks + extra_blks

            # Initialize C slot state with cached blocks + restored ConvState
            blk_arr = (ctypes.c_int * len(block_table))(*block_table)
            conv_ptr = conv_in.ctypes.data if conv_in is not None else 0
            self.npu.lib.so4_engine_slot_set_state(
                self.npu.eng, slot_id, cached_tokens, blk_arr, len(block_table), conv_ptr
            )

            # Prepare suffix embeddings (pin numpy arrays in local vars across C calls!)
            if prep.inputs_embeds is not None:
                full_emb = prep.inputs_embeds
            else:
                full_emb = None

            # Sync DSpark draft context KV (supports zero-cost prefix-cache rollbacks across turns & problems!)
            dspark_sync = False
            if self._dspark is not None:
                if len(self._active_slots) == 0 and output_mode == "text" and full_emb is None:
                    if cached_tokens == 0:
                        self._dspark.reset()
                        dspark_sync = True
                        self._dspark_slot_id = slot_id
                    elif (
                        cached_tokens <= len(self._dspark.ctx_tokens)
                        and self._dspark.ctx_tokens[:cached_tokens] == prep.token_ids[:cached_tokens]
                    ):
                        self._dspark.rollback(cached_tokens)
                        dspark_sync = True
                        self._dspark_slot_id = slot_id
                    else:
                        self._dspark.invalidate()
                        self._dspark_slot_id = -1
                else:
                    self._dspark.invalidate()
                    self._dspark_slot_id = -1

            checkpoints = self._compute_checkpoints(prep.token_ids, cached_tokens)
            cur = cached_tokens

            for cp in checkpoints:
                seg_len = cp - cur
                if seg_len <= 0:
                    continue
                seg_emb = (
                    np.ascontiguousarray(full_emb[cur:cp], dtype=np.float32)
                    if full_emb is not None
                    else self.npu.embed(prep.token_ids[cur:cp])
                )
                self._prefill_segment(
                    slot_id,
                    seg_emb,
                    need_outputs=False,
                    dspark_pos=cur if dspark_sync else None,
                    dspark_tokens=prep.token_ids[cur:cp] if dspark_sync else None,
                )
                cur = cp
                cs_snap = self._snapshot_conv(slot_id)
                block_table = self.cache.insert_blocks(
                    prep.token_ids, prep.block_media_tags, block_table, cur // KV_BLOCK_SIZE, cs_snap
                )
                blk_arr = (ctypes.c_int * len(block_table))(*block_table)
                self.npu.lib.so4_engine_slot_update_blocks(self.npu.eng, slot_id, blk_arr, len(block_table))

            # Prefill remaining tail (guaranteed >= 1 token!) to get fresh logits + hidden_state
            rem_len = prompt_len - cur
            assert rem_len >= 1
            tail_emb = (
                np.ascontiguousarray(full_emb[cur:prompt_len], dtype=np.float32)
                if full_emb is not None
                else self.npu.embed(prep.token_ids[cur:prompt_len])
            )
            logits, hidden = self._prefill_segment(
                slot_id,
                tail_emb,
                need_outputs=True,
                dspark_pos=cur if dspark_sync else None,
                dspark_tokens=prep.token_ids[cur:prompt_len] if dspark_sync else None,
            )

            # If prompt ended right on a 16-token boundary, cache that final full block too!
            if prompt_len % KV_BLOCK_SIZE == 0:
                cs_snap = self._snapshot_conv(slot_id)
                block_table = self.cache.insert_blocks(
                    prep.token_ids, prep.block_media_tags, block_table, prompt_len // KV_BLOCK_SIZE, cs_snap
                )
                blk_arr = (ctypes.c_int * len(block_table))(*block_table)
                self.npu.lib.so4_engine_slot_update_blocks(self.npu.eng, slot_id, blk_arr, len(block_table))

            prefill_ms = (time.perf_counter() - t_start) * 1000.0
            proposer = NgramDraftProposer(max_draft=7)
            proposer.seed(prep.token_ids)
            rng = np.random.default_rng(req.sampling.seed)
            parser = (
                self.protocol.make_parser(
                    started_in_thinking=prep.started_in_thinking,
                    tool_schemas=prep.tool_schemas,
                )
                if req.is_chat
                else None
            )

            slot = _ActiveSlot(
                slot_id=slot_id,
                req=req,
                prep=prep,
                block_table=block_table,
                all_token_ids=list(prep.token_ids),
                parser=parser,
                rng=rng,
                proposer=proposer,
                cached_tokens=cached_tokens,
                prompt_tokens=prompt_len,
                prefill_ms=prefill_ms,
                decode_t0=time.perf_counter(),
                last_logits=logits,
                last_hidden=hidden,
                output_mode=output_mode,
                speaking=(output_mode == "audio"),
                slots_left=(self.omni.interleaved_n_text if (self.omni and self.omni.is_omni) else 6),
                text_done=(output_mode == "audio"),
                audio_done=(output_mode == "text"),
            )
            self._total_requests += 1
            # Process the first prediction immediately from prefill logits/hidden!
            self._consume_slot_prediction(slot)
            return slot

        except Exception as exc:
            self._emit(req, StreamEvent(kind="error", error=str(exc)))
            return None

    def _check_stop_strings(self, slot: _ActiveSlot, newly_decoded: str) -> tuple[str, bool]:
        stops = slot.req.sampling.stop
        if not stops or not newly_decoded:
            return newly_decoded, False
        prev_len = len(slot.raw_text_acc)
        slot.raw_text_acc += newly_decoded
        for s in stops:
            if not s:
                continue
            pos = slot.raw_text_acc.find(s, max(0, prev_len - len(s)))
            if pos != -1:
                cut_new = slot.raw_text_acc[prev_len:pos]
                slot.raw_text_acc = slot.raw_text_acc[:pos]
                return cut_new, True
        return newly_decoded, False

    def _emit_text_token(self, slot: _ActiveSlot, tid: int) -> None:
        slot.gen_tokens.append(tid)
        slot.gen_counts[tid] = slot.gen_counts.get(tid, 0) + 1
        slot.last_token_id = tid
        self._total_generated_tokens += 1

        # Incremental UTF-8 safe decode via prefix diffing on generated text tokens
        decoded_full = self.tokenizer.decode(slot.gen_tokens, skip_special_tokens=False)
        delta_txt = decoded_full[slot.prev_decoded_len:]
        # Hold incomplete replacement char if BPE split a multi-byte UTF-8 rune
        if "\ufffd" in delta_txt:
            return
        slot.prev_decoded_len = len(decoded_full)

        delta_txt, hit_stop = self._check_stop_strings(slot, delta_txt)
        if delta_txt:
            if slot.parser is not None:
                pd = slot.parser.feed(delta_txt)
                if pd.content or pd.reasoning_content or pd.tool_calls:
                    self._emit(
                        slot.req,
                        StreamEvent(
                            kind="delta",
                            content=pd.content,
                            reasoning_content=pd.reasoning_content,
                            tool_calls=pd.tool_calls,
                        ),
                    )
            else:
                self._emit(slot.req, StreamEvent(kind="delta", content=delta_txt))
        if hit_stop:
            slot.finished = True
            slot.finish_reason = "stop"

    def _consume_slot_prediction(self, slot: _ActiveSlot) -> None:
        """
        Consumes `slot.last_logits` / `slot.last_hidden`, samples either a text token
        or an Omni audio frame, emits streaming deltas, and sets `slot.next_embed`!
        """
        if slot.finished:
            return
        if slot.req.cancel_event.is_set():
            slot.finished = True
            slot.finish_reason = "cancelled"
            return

        sp = slot.req.sampling
        max_new = min(sp.max_tokens, self.max_seq - slot.prompt_tokens - 1)
        total_emitted = len(slot.gen_tokens) + len(slot.audio_frames)
        if total_emitted >= max_new:
            slot.finished = True
            slot.finish_reason = "length"
            return

        assert self.protocol is not None
        eos_ids = self.protocol.stop_ids_for_mode(slot.output_mode)

        # Speech frame step (AUDIO or INTERLEAVED speaking phase)
        if slot.output_mode != "text" and slot.speaking:
            assert self.omni is not None and self.omni.has_audio_out
            codes, is_eos, nxt_emb = self.omni.sample_audio_frame(
                slot.last_hidden,
                temperature=sp.audio_temperature,
                repetition_penalty=sp.audio_repetition_penalty,
                history=list(slot.audio_hist) if slot.audio_hist else None,
            )
            slot.next_embed = np.ascontiguousarray(nxt_emb, dtype=np.float32)
            if self.protocol.audio_out_id is not None:
                slot.all_token_ids.append(self.protocol.audio_out_id)
            if is_eos:
                slot.audio_done = True
                slot.speaking = False
                slot.output_mode = "text"  # Switch to text so model emits <|im_end|>
                if slot.text_done:
                    slot.finished = True
                    slot.finish_reason = "stop"
            else:
                slot.audio_frames.append(codes)
                slot.audio_hist.append(codes)
                if slot.output_mode == "interleaved" and not slot.text_done:
                    slot.slots_left -= 1
                    if slot.slots_left <= 0:
                        slot.speaking = False
                        slot.slots_left = self.omni.interleaved_n_text
            return

        # Text token step
        suppress = self.protocol.suppress_ids_for_mode(slot.output_mode, is_omni=self.active_spec.is_omni)
        rep_hist = None
        if sp.repetition_penalty != 1.0:
            rep_hist = slot.all_token_ids[-256:]

        tid = sample_next_token(
            slot.last_logits,
            temperature=sp.temperature,
            top_p=sp.top_p,
            top_k=sp.top_k,
            min_p=sp.min_p,
            repetition_penalty=sp.repetition_penalty,
            frequency_penalty=sp.frequency_penalty,
            presence_penalty=sp.presence_penalty,
            rep_history=rep_hist,
            gen_counts=slot.gen_counts,
            suppress_ids=suppress or None,
            rng=slot.rng,
        )

        if slot.output_mode == "interleaved" and self.protocol.text_end_id is not None and tid == self.protocol.text_end_id:
            slot.text_done = True
            slot.speaking = True
            slot.all_token_ids.append(tid)
            e1 = self.npu.embed([tid])
            slot.next_embed = np.ascontiguousarray(e1[0], dtype=np.float32)
            return

        if tid in eos_ids:
            slot.finished = True
            slot.finish_reason = "stop"
            return

        slot.all_token_ids.append(tid)
        self._emit_text_token(slot, tid)
        if slot.finished:
            return

        e1 = self.npu.embed([tid])
        slot.next_embed = np.ascontiguousarray(e1[0], dtype=np.float32)

        if slot.output_mode == "interleaved" and not slot.text_done:
            slot.slots_left -= 1
            if slot.slots_left <= 0:
                slot.speaking = True
                slot.slots_left = self.omni.interleaved_n_audio

    def _finalize_slot(self, slot: _ActiveSlot) -> None:
        # Flush remaining buffered parser output (trailing text or final tool call)
        if slot.parser is not None:
            # Flush any trailing unemitted UTF-8 text first
            decoded_full = self.tokenizer.decode(slot.gen_tokens, skip_special_tokens=False)
            rem = decoded_full[slot.prev_decoded_len:]
            if rem:
                pd0 = slot.parser.feed(rem)
                if pd0.content or pd0.reasoning_content or pd0.tool_calls:
                    self._emit(
                        slot.req,
                        StreamEvent(
                            kind="delta",
                            content=pd0.content,
                            reasoning_content=pd0.reasoning_content,
                            tool_calls=pd0.tool_calls,
                        ),
                    )
            pdf = slot.parser.finish()
            if pdf.content or pdf.reasoning_content or pdf.tool_calls:
                self._emit(
                    slot.req,
                    StreamEvent(
                        kind="delta",
                        content=pdf.content,
                        reasoning_content=pdf.reasoning_content,
                        tool_calls=pdf.tool_calls,
                    ),
                )
            if slot.parser.all_tool_calls and slot.finish_reason == "stop":
                slot.finish_reason = "tool_calls"

        # Synthesize 24 kHz WAV if audio frames were generated!
        audio_b64 = None
        audio_transcript = None
        audio_id = None
        if slot.audio_frames and self.omni and self.omni.has_audio_out:
            wav_bytes = self.omni.decode_audio_frames_to_wav(slot.audio_frames)
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            audio_transcript = slot.parser.full_content if slot.parser else self.tokenizer.decode(slot.gen_tokens, skip_special_tokens=True)
            audio_id = f"audio_{uuid.uuid4().hex[:12]}"

        # Cache completed full 16-token blocks of this text sequence (multi-turn prefix hit!)
        # Only cache if pure text decode (audio_out embeds aren't text token embeddings)
        if not slot.audio_frames:
            pos = self.npu.lib.so4_engine_slot_get_pos(self.npu.eng, slot.slot_id)
            if pos >= KV_BLOCK_SIZE and pos % KV_BLOCK_SIZE == 0 and len(slot.all_token_ids) >= pos:
                cs_snap = self._snapshot_conv(slot.slot_id)
                slot.block_table = self.cache.insert_blocks(
                    slot.all_token_ids[:pos], slot.prep.block_media_tags, slot.block_table, pos // KV_BLOCK_SIZE, cs_snap
                )

        decode_ms = (time.perf_counter() - slot.decode_t0) * 1000.0
        self._emit(
            slot.req,
            StreamEvent(
                kind="done",
                finish_reason=slot.finish_reason,
                prompt_tokens=slot.prompt_tokens,
                cached_tokens=slot.cached_tokens,
                completion_tokens=len(slot.gen_tokens) + len(slot.audio_frames),
                audio_wav_b64=audio_b64,
                audio_transcript=audio_transcript,
                audio_id=audio_id,
                prefill_ms=round(slot.prefill_ms, 2),
                decode_ms=round(decode_ms, 2),
            ),
        )
        # Release KV block pins & free slot!
        self.cache.release_blocks(slot.block_table)
        self._active_slots.pop(slot.slot_id, None)
        self._free_slot_ids.append(slot.slot_id)

    def _can_use_spec(self, slot: _ActiveSlot) -> bool:
        if not self.enable_spec or slot.output_mode != "text":
            return False
        if slot.last_token_id < 0:
            return False
        sp = slot.req.sampling
        rem_tok = min(sp.max_tokens, self.max_seq - slot.prompt_tokens - 1) - len(slot.gen_tokens)
        return rem_tok >= 3

    def _step_single_spec(self, slot: _ActiveSlot) -> bool:
        """
        Lossless M=8 hybrid speculative decode (stacked M=8 n-gram + DSpark-SO4-K5) on a single paged slot!
        Supports both pure greedy (zero-copy argmax fast path) and arbitrary sampling params
        (temperature, top_p, top_k, min_p, repetition/frequency/presence penalties, stop) via
        exact lossless speculative rejection sampling.
        """
        sp = slot.req.sampling
        rem_tok = min(sp.max_tokens, self.max_seq - slot.prompt_tokens - 1) - len(slot.gen_tokens)
        max_d = min(7, rem_tok - 1)
        if max_d <= 0:
            return False

        cur = slot.last_token_id
        pos_before = self.npu.lib.so4_engine_slot_get_pos(self.npu.eng, slot.slot_id)
        dspark_ok = (
            self._dspark is not None
            and self._dspark_slot_id == slot.slot_id
            and self._dspark.synced
            and len(self._dspark.ctx_tokens) == pos_before
            and pos_before > 0
            and pos_before + 7 <= self.max_seq
        )

        # Stacked proposer: only preempt DSpark when n-gram finds a high-confidence >=4-gram verbatim match!
        ngram_draft, ngram_order = slot.proposer.propose_with_order(cur)
        if ngram_order >= 4 and len(ngram_draft) >= 4:
            draft = ngram_draft[:max_d]
            proposer_kind = "ngram"
        elif dspark_ok and slot.next_embed is not None:
            draft = self._dspark.draft(slot.next_embed, pos_before, cur, max_d)
            proposer_kind = "dspark"
        elif ngram_draft:
            draft = ngram_draft[:max_d]
            proposer_kind = "ngram"
        else:
            return False

        if not draft:
            return False

        batch_toks = [cur] + draft
        M = len(batch_toks)
        self._ensure_slot_blocks(slot, pos_before + M + 1)

        assert self.protocol is not None
        suppress = self.protocol.suppress_ids_for_mode("text", is_omni=self.active_spec.is_omni) or None
        is_pure_greedy = (
            sp.temperature <= 1e-6
            and sp.repetition_penalty == 1.0
            and sp.frequency_penalty == 0.0
            and sp.presence_penalty == 0.0
            and not suppress
        )

        saved_pos = self.npu.lib.so4_engine_slot_save_state(self.npu.eng, slot.slot_id)
        emb_m = self.npu.embed(batch_toks)

        if is_pure_greedy:
            am_arr = (ctypes.c_int * M)()
            self.npu.lib.so4_engine_step_slot_m8(
                self.npu.eng, slot.slot_id, emb_m.ctypes.data, M, 0, am_arr, 0
            )
            preds = [int(am_arr[i]) for i in range(M)]
            n_acc = 0
            for j in range(len(draft)):
                if preds[j] == draft[j]:
                    n_acc += 1
                else:
                    break
            bonus_tok = preds[n_acc]
        else:
            logits_m = np.empty((M, self.npu.vocab_pad), dtype=np.float32)
            self.npu.lib.so4_engine_step_slot_m8(
                self.npu.eng, slot.slot_id, emb_m.ctypes.data, M, logits_m.ctypes.data, 0, 0
            )
            v_len = int(self.npu.vocab_size)
            need_rep = sp.repetition_penalty != 1.0
            need_cnt = sp.frequency_penalty != 0.0 or sp.presence_penalty != 0.0
            run_hist = list(slot.all_token_ids[-256:]) if need_rep else None
            run_counts = dict(slot.gen_counts) if need_cnt else None

            n_acc = 0
            bonus_tok = -1
            for j, d_tok in enumerate(draft):
                ok, tok = verify_draft_token(
                    logits_m[j, :v_len],
                    d_tok,
                    temperature=sp.temperature,
                    top_p=sp.top_p,
                    top_k=sp.top_k,
                    min_p=sp.min_p,
                    repetition_penalty=sp.repetition_penalty,
                    frequency_penalty=sp.frequency_penalty,
                    presence_penalty=sp.presence_penalty,
                    rep_history=run_hist,
                    gen_counts=run_counts,
                    suppress_ids=suppress,
                    rng=slot.rng,
                )
                if ok:
                    n_acc += 1
                    if run_hist is not None:
                        run_hist.append(d_tok)
                        if len(run_hist) > 256:
                            run_hist = run_hist[-256:]
                    if run_counts is not None:
                        run_counts[d_tok] = run_counts.get(d_tok, 0) + 1
                else:
                    bonus_tok = tok
                    break

            if bonus_tok < 0:
                bonus_tok = sample_next_token(
                    logits_m[len(draft), :v_len],
                    temperature=sp.temperature,
                    top_p=sp.top_p,
                    top_k=sp.top_k,
                    min_p=sp.min_p,
                    repetition_penalty=sp.repetition_penalty,
                    frequency_penalty=sp.frequency_penalty,
                    presence_penalty=sp.presence_penalty,
                    rep_history=run_hist,
                    gen_counts=run_counts,
                    suppress_ids=suppress,
                    rng=slot.rng,
                )

        self._spec_attempts += 1
        self._spec_drafted += len(draft)
        self._spec_accepted += n_acc
        if proposer_kind == "dspark":
            self._dspark_attempts += 1
            self._dspark_drafted += len(draft)
            self._dspark_accepted += n_acc
        else:
            self._ngram_attempts += 1
            self._ngram_drafted += len(draft)
            self._ngram_accepted += n_acc

        accepted_in = [cur] + draft[:n_acc]
        if n_acc < len(draft):
            self.npu.lib.so4_engine_slot_rollback_to_step(
                self.npu.eng, slot.slot_id, saved_pos, len(accepted_in)
            )
        slot.proposer.append_accepted(accepted_in)

        eos_ids = self.protocol.stop_ids_for_mode("text")
        emitted_seq = draft[:n_acc] + [bonus_tok]
        for idx_e, t in enumerate(emitted_seq):
            if t in eos_ids:
                # Roll back any extra accepted tokens after EOS so KV stays exact if prefix-cached
                n_keep = 1 + min(idx_e, n_acc)
                if idx_e < n_acc:
                    self.npu.lib.so4_engine_slot_rollback_to_step(
                        self.npu.eng, slot.slot_id, saved_pos, n_keep
                    )
                if dspark_ok:
                    self._dspark.ingest(pos_before, accepted_in[:n_keep])
                slot.finished = True
                slot.finish_reason = "stop"
                return True
            slot.all_token_ids.append(t)
            self._emit_text_token(slot, t)
            if slot.finished:
                n_keep = 1 + min(idx_e, n_acc)
                if idx_e < n_acc:
                    self.npu.lib.so4_engine_slot_rollback_to_step(
                        self.npu.eng, slot.slot_id, saved_pos, n_keep
                    )
                if dspark_ok:
                    self._dspark.ingest(pos_before, accepted_in[:n_keep])
                return True

        if dspark_ok:
            self._dspark.ingest(pos_before, accepted_in)

        # Check if we crossed a 16-token block boundary cleanly right at pos!
        pos_now = self.npu.lib.so4_engine_slot_get_pos(self.npu.eng, slot.slot_id)
        if pos_now % KV_BLOCK_SIZE == 0 and len(slot.all_token_ids) >= pos_now:
            cs_snap = self._snapshot_conv(slot.slot_id)
            slot.block_table = self.cache.insert_blocks(
                slot.all_token_ids[:pos_now], slot.prep.block_media_tags, slot.block_table, pos_now // KV_BLOCK_SIZE, cs_snap
            )
            blk_arr = (ctypes.c_int * len(slot.block_table))(*slot.block_table)
            self.npu.lib.so4_engine_slot_update_blocks(self.npu.eng, slot.slot_id, blk_arr, len(slot.block_table))

        e1 = self.npu.embed([slot.last_token_id])
        slot.next_embed = np.ascontiguousarray(e1[0], dtype=np.float32)
        return True

    def _step_batch(self) -> None:
        slots = [s for s in self._active_slots.values() if not s.finished and s.next_embed is not None]
        if not slots:
            return

        # Single-sequence lossless M=8 spec fast path when queue is empty!
        if len(slots) == 1 and (self.max_batch == 1 or (not self._pending_reqs and self._req_queue.empty())):
            s0 = slots[0]
            if self._can_use_spec(s0):
                if self._step_single_spec(s0):
                    if s0.finished:
                        self._finalize_slot(s0)
                    return

        B = len(slots)
        slot_ids = (ctypes.c_int * B)()
        emb_batch = np.empty((B, self.npu.H), dtype=np.float32)

        for i, s in enumerate(slots):
            pos = self.npu.lib.so4_engine_slot_get_pos(self.npu.eng, s.slot_id)
            self._ensure_slot_blocks(s, pos + 1)
            slot_ids[i] = s.slot_id
            emb_batch[i] = s.next_embed
            if s.last_token_id >= 0 and s.output_mode == "text":
                s.proposer.append_accepted([s.last_token_id])

        logits_batch = np.empty((B, self.npu.vocab_pad), dtype=np.float32)
        argmax_batch = (ctypes.c_int * B)()
        need_hidden = any(s.output_mode != "text" for s in slots)
        hidden_batch = np.empty((B, self.npu.H), dtype=np.float32) if need_hidden else None

        pos_b0 = self.npu.lib.so4_engine_slot_get_pos(self.npu.eng, slots[0].slot_id) if B == 1 else -1

        # ONE batched NPU + Zen 5 VNNI pass for ALL B concurrent sequences!
        self.npu.lib.so4_engine_step_batch(
            self.npu.eng,
            slot_ids,
            emb_batch.ctypes.data,
            B,
            logits_batch.ctypes.data,
            argmax_batch,
            hidden_batch.ctypes.data if hidden_batch is not None else 0,
        )

        # Keep DSpark draft KV locked in step on M=1 fallback, or invalidate on B > 1
        if self._dspark is not None:
            if (
                B == 1
                and self._dspark_slot_id == slots[0].slot_id
                and self._dspark.synced
                and len(self._dspark.ctx_tokens) == pos_b0
                and slots[0].last_token_id >= 0
            ):
                self._dspark.ingest(pos_b0, [slots[0].last_token_id])
            elif B > 1:
                self._dspark.invalidate()
                self._dspark_slot_id = -1

        # Snapshot ConvState at any 16-token block boundary crossed during text decode!
        for i, s in enumerate(slots):
            if not s.audio_frames:
                pos_now = self.npu.lib.so4_engine_slot_get_pos(self.npu.eng, s.slot_id)
                if pos_now > 0 and pos_now % KV_BLOCK_SIZE == 0 and len(s.all_token_ids) >= pos_now:
                    cs_snap = self._snapshot_conv(s.slot_id)
                    s.block_table = self.cache.insert_blocks(
                        s.all_token_ids[:pos_now], s.prep.block_media_tags, s.block_table, pos_now // KV_BLOCK_SIZE, cs_snap
                    )
                    blk_arr = (ctypes.c_int * len(s.block_table))(*s.block_table)
                    self.npu.lib.so4_engine_slot_update_blocks(self.npu.eng, s.slot_id, blk_arr, len(s.block_table))

            s.last_logits = logits_batch[i, : self.npu.vocab_size]
            if hidden_batch is not None:
                s.last_hidden = hidden_batch[i]
            self._consume_slot_prediction(s)

        for s in list(self._active_slots.values()):
            if s.finished:
                self._finalize_slot(s)

    def _handle_control(self, ctrl: _ControlRequest) -> None:
        try:
            if ctrl.action == "evict":
                cid = ctrl.model
                if self.active_spec is not None and self.active_spec.canonical_id == cid:
                    fallback = self.allowed_specs()[0]
                    for sp in self.allowed_specs():
                        if sp.canonical_id == self.default_model:
                            fallback = sp
                            break
                    self._load_model(fallback, count_swap=False)
                evicted = self._resident.pop(cid, None)
                if evicted is not None and evicted.npu is not self.npu:
                    try:
                        evicted.npu.close()
                    except Exception as exc:
                        print(f"[SCHED] Warning closing evicted NPU model {cid}: {exc}", flush=True)
                self._cpu_cache.pop(cid, None)
                self._update_health_snapshot()
        except Exception as exc:
            ctrl.error = str(exc)
        finally:
            ctrl.done_event.set()

    def _drain_incoming_queue(self, block: bool = False) -> None:
        if block:
            try:
                item = self._req_queue.get(timeout=0.05)
                if item is not None:
                    self._pending_reqs.append(item)
            except queue.Empty:
                return
        while True:
            try:
                item = self._req_queue.get_nowait()
                if item is not None:
                    self._pending_reqs.append(item)
            except queue.Empty:
                break

    def _fail_req(self, req: GenerationRequest | DecisionRequest, msg: str) -> None:
        if isinstance(req, DecisionRequest):
            if req.loop is not None and req.future is not None and not req.future.done():
                try:
                    req.loop.call_soon_threadsafe(req.future.set_exception, ValueError(msg))
                except RuntimeError:
                    pass
        else:
            self._emit(req, StreamEvent(kind="error", error=msg))

    def _run_decision(self, req: DecisionRequest) -> None:
        try:
            if self.d1 is None:
                raise ValueError(
                    f"Active model {self.active_spec.canonical_id} does not support Decisions API (use model='d1-Omni-2B')"
                )
            res = self.d1.decide(
                state=req.state,
                questions=req.questions,
                media=req.media,
                assets=req.assets,
                score_readout=req.score_readout,
                abstain_below=req.abstain_below,
                set_size=req.set_size,
            )
            self._total_decisions += 1
            if req.loop is not None and req.future is not None and not req.future.done():
                req.loop.call_soon_threadsafe(req.future.set_result, res)
        except Exception as exc:
            self._fail_req(req, str(exc))

    def _run_loop(self) -> None:
        try:
            self._load_model(resolve_model_spec(self.default_model), count_swap=False)
            if self.preload_all:
                self._preload_all_models()
        except Exception as exc:
            self._init_error = exc
            self._ready_event.set()
            return
        self._ready_event.set()

        while not self._stop_flag.is_set():
            self._drain_incoming_queue(block=(not self._active_slots and not self._pending_reqs))
            if self._stop_flag.is_set():
                break

            # Process control requests once active slots finish draining (or immediately if unrelated)
            while self._pending_reqs and isinstance(self._pending_reqs[0], _ControlRequest):
                ctrl = self._pending_reqs[0]
                if self._active_slots and self.active_spec is not None and self.active_spec.canonical_id == ctrl.model:
                    break
                self._pending_reqs.popleft()
                self._handle_control(ctrl)

            # Handle hot-swap check when head of pending queue wants a different model
            if self._pending_reqs and not isinstance(self._pending_reqs[0], _ControlRequest):
                head = self._pending_reqs[0]
                default_m = "d1-Omni-2B" if isinstance(head, DecisionRequest) else self.default_model
                try:
                    head_spec = resolve_model_spec(head.model, default_m)
                except ValueError as exc:
                    bad = self._pending_reqs.popleft()
                    self._fail_req(bad, str(exc))
                    continue
                if not self.is_model_allowed(head_spec.canonical_id):
                    bad = self._pending_reqs.popleft()
                    self._fail_req(
                        bad,
                        f"Model {head_spec.canonical_id} is not enabled on this server instance (available: {[s.canonical_id for s in self.allowed_specs()]})",
                    )
                    continue

                if head_spec.canonical_id != self.active_spec.canonical_id:
                    if not self.auto_swap:
                        bad = self._pending_reqs.popleft()
                        self._fail_req(
                            bad,
                            f"Model {head_spec.canonical_id} requested but server is pinned to {self.active_spec.canonical_id} (--no-auto-swap)",
                        )
                        continue
                    if not self._active_slots:
                        try:
                            self._load_model(head_spec)
                        except Exception as exc:
                            bad = self._pending_reqs.popleft()
                            self._fail_req(bad, f"Model hot-swap failed: {exc}")
                            continue
                    # else: finish draining active slots before hot-swapping!

            # Admit pending requests matching the currently loaded model
            while self._pending_reqs:
                head = self._pending_reqs[0]
                if isinstance(head, _ControlRequest):
                    if self._active_slots and self.active_spec is not None and self.active_spec.canonical_id == head.model:
                        break
                    self._pending_reqs.popleft()
                    self._handle_control(head)
                    continue
                default_m = "d1-Omni-2B" if isinstance(head, DecisionRequest) else self.default_model
                try:
                    sp = resolve_model_spec(head.model, default_m)
                except ValueError as exc:
                    bad = self._pending_reqs.popleft()
                    self._fail_req(bad, str(exc))
                    continue
                if not self.is_model_allowed(sp.canonical_id):
                    bad = self._pending_reqs.popleft()
                    self._fail_req(
                        bad,
                        f"Model {sp.canonical_id} is not enabled on this server instance (available: {[s.canonical_id for s in self.allowed_specs()]})",
                    )
                    continue
                if sp.canonical_id != self.active_spec.canonical_id:
                    break  # Hold until active slots drain for hot-swap
                if isinstance(head, DecisionRequest):
                    dreq = self._pending_reqs.popleft()
                    if not dreq.cancel_event.is_set():
                        self._run_decision(dreq)
                    continue
                if not self._free_slot_ids:
                    break
                req = self._pending_reqs.popleft()
                if req.cancel_event.is_set():
                    continue
                sid = self._free_slot_ids.popleft()
                slot = self._admit_request(req, sid)
                if slot is None:
                    self._free_slot_ids.append(sid)
                elif slot.finished:
                    self._active_slots[sid] = slot
                    self._finalize_slot(slot)
                else:
                    self._active_slots[sid] = slot

            # Run ONE continuous-batching step across all active slots (B = 1..8)
            if self._active_slots:
                self._step_batch()

            self._update_health_snapshot()

        # Clean shutdown: release XDNA2 NPU context!
        self._shutdown_all()
