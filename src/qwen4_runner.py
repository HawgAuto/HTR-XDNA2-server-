#!/usr/bin/env python3
"""
Qwen4-35B-A3B Native XDNA2 NPU + Zen 5 Runner with SSD PLE Offload & Bounded Hot PLE LRU Cache.
ZERO GPU touch — runs 100% on AMD Strix Halo XDNA2 NPU (32 AIE2P cores) + 16-core Zen 5 AVX-512.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OMP_PLACES", "cores")
os.environ.setdefault("OMP_PROC_BIND", "close")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from jinja2 import Environment
from jinja2.ext import Extension
from tokenizers import Tokenizer

Q4_N_LAYERS = 40
Q4_VOCAB = 248320
Q4_MAX_SLOTS = 16
Q4_MAX_VERIFY_M = 48
Q4_EOS_IDS = {248046, 248044}  # <|im_end|>, <|endoftext|>


class _GenerationExtension(Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class NgramIndex:
    """Wave 22A: O(1) incremental n-gram lookup index over FULL prompt+output history (no window cap!)."""

    __slots__ = ("_tokens", "_pos3", "_pos4", "_pos5", "_indexed", "_min_n")

    def __init__(self, initial_tokens: list[int] | None = None, min_n: int = 3) -> None:
        self._tokens: list[int] = []
        self._pos3: dict[tuple[int, int, int], int] = {}
        self._pos4: dict[tuple[int, int, int, int], int] = {}
        self._pos5: dict[tuple[int, int, int, int, int], int] = {}
        self._indexed: int = 0
        self._min_n: int = 4 if min_n >= 4 else 3
        if initial_tokens:
            self.sync(initial_tokens)

    def sync(self, seen_ids: list[int]) -> None:
        """Wave 49: C-speed zip-update incremental n-gram index (skips unused 3-gram when min_n=4!)."""
        old_n = self._indexed
        new_n = len(seen_ids)
        if new_n <= old_n:
            return
        self._tokens = seen_ids
        if self._min_n <= 3 and new_n >= 4:
            p0 = 0 if old_n < 4 else (old_n - 3)
            end = new_n - 3
            if end - p0 <= 8:
                pos3 = self._pos3
                for p in range(p0, end):
                    pos3[(seen_ids[p], seen_ids[p + 1], seen_ids[p + 2])] = p
            else:
                s = seen_ids
                self._pos3.update(zip(zip(s[p0:end], s[p0 + 1:end + 1], s[p0 + 2:end + 2]), range(p0, end)))
        if new_n >= 5:
            p0 = 0 if old_n < 5 else (old_n - 4)
            end = new_n - 4
            if end - p0 <= 8:
                pos4 = self._pos4
                for p in range(p0, end):
                    pos4[(seen_ids[p], seen_ids[p + 1], seen_ids[p + 2], seen_ids[p + 3])] = p
            else:
                s = seen_ids
                self._pos4.update(zip(zip(s[p0:end], s[p0 + 1:end + 1], s[p0 + 2:end + 2], s[p0 + 3:end + 3]), range(p0, end)))
        if new_n >= 6:
            p0 = 0 if old_n < 6 else (old_n - 5)
            end = new_n - 5
            if end - p0 <= 8:
                pos5 = self._pos5
                for p in range(p0, end):
                    pos5[(seen_ids[p], seen_ids[p + 1], seen_ids[p + 2], seen_ids[p + 3], seen_ids[p + 4])] = p
            else:
                s = seen_ids
                self._pos5.update(zip(zip(s[p0:end], s[p0 + 1:end + 1], s[p0 + 2:end + 2], s[p0 + 3:end + 3], s[p0 + 4:end + 4]), range(p0, end)))
        self._indexed = new_n

    def draft(
        self,
        seen_ids: list[int],
        stop_ids: set[int] | None = None,
        max_draft: int = 7,
        min_n: int = 3,
    ) -> list[int]:
        """O(1) lookup of longest recent n-gram match (5 -> 4 -> 3) with adaptive draft length."""
        if len(seen_ids) != self._indexed:
            self.sync(seen_ids)
        n_tot = len(seen_ids)
        if n_tot < max(5, min_n + 2) or max_draft <= 0:
            return []
        stops = stop_ids or Q4_EOS_IDS
        checks = (
            (5, self._pos5, max_draft),
            (4, self._pos4, min(max_draft, 5)),
            (3, self._pos3, min(max_draft, 3)),
        )
        for ng, tbl, cap in checks:
            if ng < min_n or n_tot <= ng:
                continue
            key = tuple(seen_ids[n_tot - ng:])
            p = tbl.get(key)
            if p is not None:
                c0 = p + ng
                k_lim = min(cap, n_tot - c0)
                if k_lim > 0:
                    out: list[int] = []
                    for t in seen_ids[c0:c0 + k_lim]:
                        if t in stops:
                            break
                        out.append(int(t))
                    if out:
                        return out
        return []



class BoundedSAM:
    """Bounded Suffix Automaton (<1 MiB) tracking exact MOST-RECENT strictly-earlier endpos."""

    __slots__ = (
        "_toks", "_next", "_link", "_len", "_end",
        "_last", "_best_len", "_best_ep", "_max_toks",
    )

    def __init__(self, max_toks: int = 8192) -> None:
        self._max_toks = max(512, int(max_toks))
        self.reset()

    def reset(self) -> None:
        self._toks: list[int] = []
        self._next: list[dict[int, int]] = [{}]
        self._link: list[int] = [-1]
        self._len: list[int] = [0]
        self._end: list[int] = [-1]
        self._last: int = 0
        self._best_len: int = 0
        self._best_ep: int = -1

    def extend(self, tok: int) -> None:
        if len(self._toks) >= self._max_toks:
            tail = self._toks[self._max_toks // 2:]
            self.reset()
            for t in tail:
                self.extend(t)
        pos = len(self._toks)
        self._toks.append(tok)
        nxt = self._next
        lnk = self._link
        ln = self._len
        end = self._end

        cur = len(nxt)
        nxt.append({})
        lnk.append(0)
        ln.append(ln[self._last] + 1)
        end.append(pos)

        p = self._last
        while p != -1 and tok not in nxt[p]:
            nxt[p][tok] = cur
            p = lnk[p]
        if p == -1:
            target = 0
            lnk[cur] = 0
        else:
            q = nxt[p][tok]
            if ln[p] + 1 == ln[q]:
                target = q
                lnk[cur] = q
            else:
                clone = len(nxt)
                nxt.append(nxt[q].copy())
                lnk.append(lnk[q])
                ln.append(ln[p] + 1)
                end.append(end[q])
                while p != -1 and nxt[p].get(tok) == q:
                    nxt[p][tok] = clone
                    p = lnk[p]
                lnk[q] = clone
                lnk[cur] = clone
                target = clone
        self._last = cur
        if target > 0:
            self._best_len = ln[target]
            self._best_ep = end[target]
            # Propagate most-recent occurrence up suffix links for all matchable states (len >= 3)
            v = target
            while v > 0 and ln[v] >= 3 and end[v] != pos:
                end[v] = pos
                v = lnk[v]
        else:
            self._best_len = 0
            self._best_ep = -1

    def query_self_longest(self) -> tuple[int, int]:
        """O(1) query for longest suffix of self._toks occurring strictly earlier (most recent)."""
        ep = self._best_ep
        if self._best_len <= 0 or ep < 0 or ep + 1 >= len(self._toks):
            return 0, -1
        return self._best_len, ep

    def query_external(self, tail_toks: list[int]) -> tuple[int, int]:
        """Walk tail_toks against this SAM to find longest matching suffix."""
        if not self._toks or not tail_toks:
            return 0, -1
        nxt = self._next
        lnk = self._link
        ln = self._len
        v = 0
        cur_l = 0
        for tok in tail_toks:
            while v != 0 and tok not in nxt[v]:
                v = lnk[v]
                cur_l = ln[v]
            nv = nxt[v].get(tok)
            if nv is not None:
                v = nv
                cur_l += 1
            else:
                v = 0
                cur_l = 0
        if v <= 0 or cur_l == 0:
            return 0, -1
        ep = self._end[v]
        if ep < 0 or ep + 1 >= len(self._toks):
            return 0, -1
        return cur_l, ep


class DualSAMDrafter:
    """Bounded (<2 MiB) Dual-SAM Suffix-Automaton Drafter with length-adaptive draft caps.
    Pairs a dynamic per-request SAM (<1 MiB) with an optional cross-turn ring SAM (<1 MiB).
    Provides exact longest-suffix matching in O(1) per token and exact 0-TV Dirac verification.
    """

    __slots__ = ("_dyn", "_ring", "_indexed", "_min_n", "_min_ring")

    def __init__(
        self,
        initial_tokens: list[int] | None = None,
        min_n: int = 4,
        ring_sam: BoundedSAM | None = None,
        min_ring: int = 5,
    ) -> None:
        self._dyn = BoundedSAM(max_toks=131072)
        self._ring = ring_sam
        self._indexed = 0
        self._min_n = max(3, int(min_n))
        self._min_ring = max(4, int(min_ring))
        if initial_tokens:
            self.sync(initial_tokens)

    def sync(self, seen_ids: list[int]) -> None:
        n = len(seen_ids)
        if n <= self._indexed:
            return
        dyn = self._dyn
        for i in range(self._indexed, n):
            dyn.extend(int(seen_ids[i]))
        self._indexed = n

    def draft(
        self,
        seen_ids: list[int],
        stop_ids: set[int] | None = None,
        max_draft: int = 7,
        min_n: int = 4,
    ) -> list[int]:
        if len(seen_ids) != self._indexed:
            self.sync(seen_ids)
        n_tot = len(seen_ids)
        req_min = max(self._min_n, int(min_n))
        if max_draft <= 0 or n_tot < max(5, req_min + 2):
            return []
        stops = stop_ids or Q4_EOS_IDS

        l_dyn, ep_dyn = self._dyn.query_self_longest()
        l_ring, ep_ring = (0, -1)
        if self._ring is not None and n_tot >= self._min_ring:
            l_ring, ep_ring = self._ring.query_external(seen_ids[-32:])

        if l_dyn >= req_min and l_dyn >= l_ring:
            best_l, best_ep, src_toks = l_dyn, ep_dyn, self._dyn._toks
        elif l_ring >= self._min_ring and self._ring is not None:
            best_l, best_ep, src_toks = l_ring, ep_ring, self._ring._toks
        else:
            return []

        # Spec Q22.2: Match-length-gated Deep-SAM Escalation (up to K=47, M=48; 0% overhead when L<8!)
        if best_l >= 20:
            cap = min(max_draft, Q4_MAX_VERIFY_M - 1)
        elif best_l >= 14:
            cap = min(max_draft, 31)
        elif best_l >= 8:
            cap = min(max_draft, 15)
        elif best_l >= 5:
            cap = min(max_draft, 7)
        elif best_l == 4:
            cap = min(max_draft, 5)
        else:
            cap = min(max_draft, 3)

        c0 = best_ep + 1
        k_lim = min(cap, len(src_toks) - c0)
        if k_lim <= 0:
            return []
        out: list[int] = []
        for j in range(k_lim):
            t = int(src_toks[c0 + j])
            if t in stops:
                break
            out.append(t)
        return out


def make_suffix_drafter(
    initial_tokens: list[int] | None = None,
    min_n: int = 4,
    ring_sam: BoundedSAM | None = None,
) -> NgramIndex | DualSAMDrafter:
    """Factory returning DualSAMDrafter by default (HTR_DRAFTER=ngram falls back to NgramIndex)."""
    if os.environ.get("HTR_DRAFTER", "dualsam").strip().lower() == "ngram":
        return NgramIndex(initial_tokens, min_n=min_n)
    return DualSAMDrafter(initial_tokens, min_n=min_n, ring_sam=ring_sam)


def draft_ngram_tokens(
    seen_ids: list[int],
    stop_ids: set[int] | None = None,
    max_draft: int = 7,
    min_n: int = 3,
    max_n: int = 5,
    window: int = 4096,
) -> list[int]:
    """Ultra-fast O(window) prompt+output n-gram drafter (zero model overhead!)."""
    n_tot = len(seen_ids)
    if n_tot < min_n + 2 or max_draft <= 0:
        return []
    start = max(0, n_tot - window)
    stops = stop_ids or Q4_EOS_IDS
    for ng in range(min(max_n, n_tot - 1), min_n - 1, -1):
        pat = seen_ids[n_tot - ng:]
        last_t = pat[-1]
        lim = n_tot - ng - 1
        for pos in range(lim, start - 1, -1):
            if seen_ids[pos + ng - 1] == last_t and seen_ids[pos:pos + ng] == pat:
                # Adaptive draft length: longer n-gram match -> higher confidence -> up to K=7 (M=8)!
                cap = max_draft if ng >= 5 else (min(max_draft, 5) if ng == 4 else min(max_draft, 3))
                k_lim = min(cap, n_tot - (pos + ng))
                if k_lim <= 0:
                    continue
                cand = seen_ids[pos + ng:pos + ng + k_lim]
                out: list[int] = []
                for t in cand:
                    if t in stops:
                        break
                    out.append(int(t))
                if out:
                    return out
    return []


_FAST_TOPK_FN = None
_FAST_TOPK_IDX = np.empty(256, dtype=np.int32)
_FAST_TOPK_PROBS = np.empty(256, dtype=np.float64)
_FAST_DENSE_EVAL_FN = None
_FAST_DENSE_PICK_FN = None
_FAST_DENSE_THR_SUMS = np.empty(16, dtype=np.float64)
_FAST_DENSE_META = np.empty(4, dtype=np.float64)


def bind_fast_sampler(lib) -> None:
    global _FAST_TOPK_FN, _FAST_DENSE_EVAL_FN, _FAST_DENSE_PICK_FN
    if hasattr(lib, "q4_logits_topk_probs"):
        lib.q4_logits_topk_probs.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.q4_logits_topk_probs.restype = ctypes.c_int
        _FAST_TOPK_FN = lib.q4_logits_topk_probs
    if hasattr(lib, "q4_logits_dense_eval") and hasattr(lib, "q4_logits_dense_pick"):
        lib.q4_logits_dense_eval.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.q4_logits_dense_eval.restype = ctypes.c_int
        lib.q4_logits_dense_pick.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double,
        ]
        lib.q4_logits_dense_pick.restype = ctypes.c_int
        _FAST_DENSE_EVAL_FN = lib.q4_logits_dense_eval
        _FAST_DENSE_PICK_FN = lib.q4_logits_dense_pick


def _can_use_dense_c(logits: np.ndarray, temperature: float, top_p: float, top_k: int) -> bool:
    return (
        _FAST_DENSE_EVAL_FN is not None
        and _FAST_DENSE_PICK_FN is not None
        and logits.dtype == np.float32
        and logits.flags.c_contiguous
        and temperature > 1e-6
        and (top_k <= 0 or top_k >= logits.size)
        and (top_p <= 0.0 or top_p >= 1.0)
    )


def _prep_seen_ptr(repetition_penalty: float, seen_tokens: list[int] | np.ndarray | None) -> tuple[int, int, np.ndarray | None]:
    if repetition_penalty != 1.0 and seen_tokens is not None and len(seen_tokens) > 0:
        if isinstance(seen_tokens, np.ndarray) and seen_tokens.dtype == np.int64 and seen_tokens.flags.c_contiguous:
            seen_arr = seen_tokens
        else:
            seen_arr = np.ascontiguousarray(seen_tokens, dtype=np.int64)
        return int(seen_arr.ctypes.data), int(seen_arr.size), seen_arr
    return 0, 0, None


def _dense_sample_c(
    logits: np.ndarray,
    temperature: float,
    repetition_penalty: float,
    seen_tokens: list[int] | np.ndarray | None,
    rng: np.random.Generator,
    exclude_tok: int = -1,
) -> int:
    seen_ptr, n_seen, _keep = _prep_seen_ptr(repetition_penalty, seen_tokens)
    rc = int(_FAST_DENSE_EVAL_FN(
        logits.ctypes.data, int(logits.size),
        ctypes.c_float(float(temperature)),
        ctypes.c_float(float(repetition_penalty)), seen_ptr, n_seen,
        int(exclude_tok),
        _FAST_DENSE_THR_SUMS.ctypes.data, _FAST_DENSE_META.ctypes.data,
    ))
    if rc != 0:
        return -1
    u = float(rng.random())
    return int(_FAST_DENSE_PICK_FN(
        logits.ctypes.data, int(logits.size),
        ctypes.c_float(float(temperature)),
        ctypes.c_float(float(repetition_penalty)), seen_ptr, n_seen,
        int(exclude_tok),
        _FAST_DENSE_THR_SUMS.ctypes.data, _FAST_DENSE_META.ctypes.data,
        ctypes.c_double(u),
    ))


def _dense_verify_row_c(
    logits: np.ndarray,
    draft_tok: int,
    temperature: float,
    repetition_penalty: float,
    seen_tokens: list[int] | np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[bool, int]:
    """Q9.1: Exact 0-TV Leviathan acceptance + residual sampling in 16-core AVX-512 C (~16 us)."""
    seen_ptr, n_seen, _keep = _prep_seen_ptr(repetition_penalty, seen_tokens)
    rc = int(_FAST_DENSE_EVAL_FN(
        logits.ctypes.data, int(logits.size),
        ctypes.c_float(float(temperature)),
        ctypes.c_float(float(repetition_penalty)), seen_ptr, n_seen,
        int(draft_tok),
        _FAST_DENSE_THR_SUMS.ctypes.data, _FAST_DENSE_META.ctypes.data,
    ))
    if rc != 0:
        return False, -2  # signal fallback
    z_sum = float(_FAST_DENSE_META[1])
    exp_d = float(_FAST_DENSE_META[2])
    p_d = (exp_d / z_sum) if z_sum > 0.0 else 0.0
    if float(rng.random()) < p_d:
        return True, -1
    u_res = float(rng.random())
    r = int(_FAST_DENSE_PICK_FN(
        logits.ctypes.data, int(logits.size),
        ctypes.c_float(float(temperature)),
        ctypes.c_float(float(repetition_penalty)), seen_ptr, n_seen,
        int(draft_tok),
        _FAST_DENSE_THR_SUMS.ctypes.data, _FAST_DENSE_META.ctypes.data,
        ctypes.c_double(u_res),
    ))
    return False, r


def _sample_from_dist(
    idx: np.ndarray,
    probs: np.ndarray,
    rng: np.random.Generator,
    skip_single_rng: bool = True,
) -> int:
    n = len(idx)
    if n == 1:
        if not skip_single_rng:
            rng.random()
        return int(idx[0])
    if n <= 64:
        tot = 0.0
        for k in range(n):
            tot += float(probs[k])
        u = float(rng.random()) * tot
        acc = 0.0
        for k in range(n - 1):
            acc += float(probs[k])
            if u < acc:
                return int(idx[k])
        return int(idx[n - 1])
    return int(rng.choice(idx, p=probs))


def _logits_to_dist(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    repetition_penalty: float = 1.0,
    seen_tokens: list[int] | np.ndarray | None = None,
    copy: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Wave 62A + X2a: 16-core AVX-512 C zero-copy Top-K + Top-P distribution builder."""
    # Only route to the 256-entry AVX-512 C top-k heap for greedy (T<=1e-6) or explicit 0 < top_k <= 256.
    # Non-positive top_k (0, -1) and top_k >= V mean UNFILTERED full-vocabulary sampling (X0 fix).
    has_seen = (repetition_penalty != 1.0) and (seen_tokens is not None) and (len(seen_tokens) > 0)
    use_fast_c = (
        _FAST_TOPK_FN is not None
        and logits.dtype == np.float32
        and logits.flags.c_contiguous
        and (temperature <= 1e-6 or (0 < top_k <= 256) or ((top_k <= 0 or top_k >= logits.size) and 0.0 < top_p < 1.0))
    )
    if use_fast_c:
        if has_seen:
            if isinstance(seen_tokens, np.ndarray) and seen_tokens.dtype == np.int64 and seen_tokens.flags.c_contiguous:
                seen_arr = seen_tokens
            else:
                seen_arr = np.ascontiguousarray(seen_tokens, dtype=np.int64)
            seen_ptr = seen_arr.ctypes.data
            n_seen = int(seen_arr.size)
        else:
            seen_ptr = 0
            n_seen = 0
        n_out = int(_FAST_TOPK_FN(
            logits.ctypes.data, int(logits.size),
            ctypes.c_float(float(temperature)), ctypes.c_float(float(top_p)), int(top_k),
            ctypes.c_float(float(repetition_penalty)), seen_ptr, n_seen,
            _FAST_TOPK_IDX.ctypes.data, _FAST_TOPK_PROBS.ctypes.data,
        ))
        if n_out > 0:
            if copy:
                return _FAST_TOPK_IDX[:n_out].astype(np.int64, copy=True), _FAST_TOPK_PROBS[:n_out].copy()
            return _FAST_TOPK_IDX[:n_out], _FAST_TOPK_PROBS[:n_out]
    lg = logits.astype(np.float64, copy=True)
    if has_seen:
        uniq = np.unique(np.asarray(seen_tokens, dtype=np.int64))
        vals = lg[uniq]
        lg[uniq] = np.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
    if temperature <= 1e-6:
        am = int(np.argmax(lg))
        return np.array([am], dtype=np.int64), np.array([1.0], dtype=np.float64)
    lg /= float(temperature)
    if 0 < top_k < lg.size:
        idx = np.argpartition(lg, -top_k)[-top_k:]
        sub = lg[idx]
        order = np.argsort(sub)[::-1]
        idx = idx[order]
        sub = sub[order]
        sub = sub - float(sub[0])
        probs = np.exp(sub)
        s_p = float(probs.sum())
        probs /= (s_p if s_p > 0.0 else 1.0)
    else:
        # Unfiltered full-vocabulary softmax (top_k <= 0 or top_k >= V)
        m_lg = float(np.max(lg))
        probs = np.exp(lg - m_lg)
        s_p = float(probs.sum())
        probs /= (s_p if s_p > 0.0 else 1.0)
        if 0.0 < top_p < 1.0:
            # X2a: exact two-stage top-p probe (avoids O(V log V) full-vocab argsort when nucleus fits strictly inside top 256)
            if lg.size > 512:
                k_probe = 256
                p_idx = np.argpartition(probs, -k_probe)[-k_probe:]
                p_vals = probs[p_idx]
                p_ord = np.argsort(p_vals)[::-1]
                p_idx = p_idx[p_ord]
                p_vals = p_vals[p_ord]
                p_csum = np.cumsum(p_vals)
                p_cut = int(np.searchsorted(p_csum, top_p, side="left")) + 1
                if p_cut < k_probe and float(p_vals[p_cut - 1]) > float(p_vals[k_probe - 1]):
                    p_out = p_vals[:p_cut].copy()
                    s_c = float(p_out.sum())
                    p_out /= (s_c if s_c > 0.0 else 1.0)
                    return p_idx[:p_cut].astype(np.int64, copy=False), p_out
            order = np.argsort(probs)[::-1]
            idx = order
            probs = probs[order]
        else:
            return np.arange(lg.size, dtype=np.int64), probs
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs)
        cut = int(np.searchsorted(csum, top_p, side="left")) + 1
        cut = max(1, min(cut, len(probs)))
        idx = idx[:cut]
        probs = probs[:cut]
        s_c = float(probs.sum())
        probs /= (s_c if s_c > 0.0 else 1.0)
    return idx.astype(np.int64, copy=False), probs


def sample_token(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    repetition_penalty: float = 1.0,
    seen_tokens: list[int] | np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    if _can_use_dense_c(logits, temperature, top_p, top_k):
        if rng is None:
            rng = np.random.default_rng()
        tok_c = _dense_sample_c(logits, temperature, repetition_penalty, seen_tokens, rng, exclude_tok=-1)
        if tok_c >= 0:
            return tok_c
    idx, probs = _logits_to_dist(logits, temperature, top_p, top_k, repetition_penalty, seen_tokens, copy=False)
    if len(idx) == 1:
        return int(idx[0])
    if rng is None:
        rng = np.random.default_rng()
    return _sample_from_dist(idx, probs, rng)


class Qwen4ChatProtocol:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.is_file():
            tok_path = model_dir / "tokenizer-compat" / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        tpl_path = model_dir / "chat_template.jinja"
        if not tpl_path.is_file():
            tpl_path = model_dir / "tokenizer-compat" / "chat_template.jinja"
        self.template = None
        if tpl_path.is_file():
            env = Environment(extensions=[_GenerationExtension])
            env.filters["tojson"] = lambda obj, **kw: json.dumps(obj, ensure_ascii=False, **kw)
            self.template = env.from_string(tpl_path.read_text(encoding="utf-8"))

        self.im_start = self.tokenizer.token_to_id("<|im_start|>") or 248045
        self.im_end = self.tokenizer.token_to_id("<|im_end|>") or 248046
        self.eos_id = self.tokenizer.token_to_id("<|endoftext|>") or 248044
        self.stop_ids = {self.im_end, self.eos_id}

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special)

    def render_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = False,
        reasoning_effort: str | None = None,
    ) -> tuple[str, list[int]]:
        if self.template is not None:
            try:
                norm_msgs: list[dict[str, Any]] = []
                for m in messages:
                    mc = copy.deepcopy(m)
                    if mc.get("role") == "assistant" and mc.get("tool_calls"):
                        for tc in mc["tool_calls"]:
                            if isinstance(tc, dict):
                                fn = tc.get("function")
                                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                                    try:
                                        parsed_a = json.loads(fn["arguments"])
                                        fn["arguments"] = parsed_a if isinstance(parsed_a, dict) else {"raw": fn["arguments"]}
                                    except Exception:
                                        fn["arguments"] = {"raw": fn["arguments"]}
                                elif isinstance(tc.get("arguments"), str):
                                    try:
                                        parsed_a = json.loads(tc["arguments"])
                                        tc["arguments"] = parsed_a if isinstance(parsed_a, dict) else {"raw": tc["arguments"]}
                                    except Exception:
                                        tc["arguments"] = {"raw": tc["arguments"]}
                    norm_msgs.append(mc)
                eff = reasoning_effort
                if eff == "medium":
                    eff = "high"
                if eff not in (None, "xhigh", "high", "low", "off"):
                    eff = None
                et = enable_thinking
                if et is False and eff not in (None, "off"):
                    eff = "off"
                elif et is True and eff == "off":
                    eff = "high"
                rendered = self.template.render(
                    messages=norm_msgs,
                    tools=tools or None,
                    add_generation_prompt=True,
                    enable_thinking=et,
                    reasoning_effort=eff,
                )
                return rendered, self.encode(rendered)
            except Exception:
                pass
        # Clean ChatML fallback
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "") or ""
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        if enable_thinking is False:
            parts.append("<think>\n\n</think>\n\n")
        rendered = "".join(parts)
        return rendered, self.encode(rendered)

    @staticmethod
    def parse_assistant_output(
        raw_text: str,
        thinking_prefilled: bool = False,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[str, str | None, list[dict[str, Any]] | None]:
        """Parse Qwen4 </think> reasoning and XML/JSON <tool_call> (plus bare <function=...>) blocks into OpenAI fields."""
        text = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        reasoning: str | None = None
        body = text

        if "</think>" in text:
            before, after = text.split("</think>", 1)
            if before.lstrip().startswith("<think>"):
                before = before.lstrip()[len("<think>"):]
            r_clean = before.strip()
            if r_clean:
                reasoning = r_clean
            body = after.lstrip("\r\n")
        elif thinking_prefilled:
            # Truncated mid-thought or model omitted </think> before emitting tool call
            r_clean = text.lstrip()
            if r_clean.startswith("<think>"):
                r_clean = r_clean[len("<think>"):]
            reasoning = r_clean.strip() or None
            body = ""

        # Build declared tool name set & parameter type map from tool schemas (if supplied)
        param_types: dict[str, dict[str, str]] = {}
        declared_tools: set[str] = set()
        if tools:
            for t in tools:
                fn = t.get("function", t) if isinstance(t, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    fname = str(fn["name"])
                    declared_tools.add(fname)
                    props = (fn.get("parameters") or {}).get("properties") or {}
                    param_types[fname] = {
                        str(k): str(v.get("type", "")) for k, v in props.items() if isinstance(v, dict)
                    }

        def _coerce_val(fn_name: str, p_name: str, raw_v: str) -> Any:
            v_s = raw_v
            # Strip single leading/trailing newline added by Qwen4 XML format
            if v_s.startswith("\n"):
                v_s = v_s[1:]
            if v_s.endswith("\n"):
                v_s = v_s[:-1]
            expected = param_types.get(fn_name, {}).get(p_name, "")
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
                # Also parse clean integer/float literals if schema didn't force string
                if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", st):
                    try:
                        return json.loads(st)
                    except Exception:
                        pass
            return v_s

        def _append_xml_fn(fn_name: str, fn_body: str, out_list: list[dict[str, Any]]) -> None:
            args: dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([^>\r\n]+)>([\s\S]*?)</parameter>", fn_body):
                pn = pm.group(1).strip()
                args[pn] = _coerce_val(fn_name, pn, pm.group(2))
            out_list.append({
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            })

        tool_calls: list[dict[str, Any]] = []

        def _extract_wrapped(src: str) -> str:
            def _extract_tc(match: re.Match[str]) -> str:
                inner = match.group(1).strip()
                m_fn = re.search(r"<function=([^>\r\n]+)>([\s\S]*?)</function>", inner)
                if m_fn:
                    _append_xml_fn(m_fn.group(1).strip(), m_fn.group(2), tool_calls)
                    return ""
                # JSON fallback inside <tool_call>{...}</tool_call>
                try:
                    obj = json.loads(inner)
                    if isinstance(obj, dict) and "name" in obj:
                        a = obj.get("arguments", {})
                        tool_calls.append({
                            "id": f"call_{uuid.uuid4().hex[:24]}",
                            "type": "function",
                            "function": {
                                "name": str(obj["name"]),
                                "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False),
                            },
                        })
                        return ""
                except Exception:
                    pass
                return match.group(0)
            return re.sub(r"<tool_call>([\s\S]*?)</tool_call>", _extract_tc, src).strip()

        def _extract_bare_functions(src: str, require_declared: bool) -> str:
            def _extract_fn(match: re.Match[str]) -> str:
                fn_name = match.group(1).strip()
                if require_declared and fn_name not in declared_tools:
                    return match.group(0)
                _append_xml_fn(fn_name, match.group(2), tool_calls)
                return ""
            return re.sub(
                r"<function=([^>\r\n]+)>([\s\S]*?)</function>(?:\s*</tool_call>)?",
                _extract_fn,
                src,
            ).strip()

        # 1. Standard <tool_call>...</tool_call> in body
        if "<tool_call>" in body:
            body = _extract_wrapped(body)

        # 2. If model forgot </think> before <tool_call>...</tool_call>, extract from reasoning
        if not tool_calls and reasoning and "<tool_call>" in reasoning:
            reasoning = _extract_wrapped(reasoning) or None

        # 3. Bare <function=...>...</function> fallback (without <tool_call> wrapper)
        if not tool_calls and "<function=" in body:
            body = _extract_bare_functions(body, require_declared=bool(declared_tools))

        # 4. Bare <function=...>...</function> inside unclosed reasoning when model omitted both </think> and <tool_call>
        if not tool_calls and declared_tools and reasoning and "<function=" in reasoning:
            reasoning = _extract_bare_functions(reasoning, require_declared=True) or None

        return body, reasoning, (tool_calls if tool_calls else None)


class _Q4SnapshotPlan(ctypes.Structure):
    _fields_ = [
        ("total_bytes", ctypes.c_uint64),
        ("base_bytes", ctypes.c_uint64),
        ("logits_bytes", ctypes.c_uint64),
        ("mtp_bytes", ctypes.c_uint64),
        ("seq_len", ctypes.c_int32),
        ("mtp_kv_len", ctypes.c_int32),
        ("mtp_pend_n", ctypes.c_int32),
        ("gdn_rep_pending", ctypes.c_int32),
        ("eligible", ctypes.c_int32),
    ]


class Qwen4NpuModel:
    def __init__(
        self,
        model_dir: str | Path,
        repo_root: str | Path = os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        max_seq: int = 8192,
        ple_cache_bytes: int | None = None,
        ple_storage: str = "ssd",
        ple_format: str = "auto",
        npu_pf_min_m: int = 200,
        npu_moe_min_cnt: int = 999,
        moe_dec_mode: int = 0,
        lm_mode: int = 2,
        prefix_cache_bytes: int | None = None,
        enable_mtp: bool | None = None,
        dfly2_path: str | None = None,
        photon_adapter: str | None = None,
        photon_min_len: int | None = None,
        photon_dsa_budget: int | None = None,
        photon_hops: int | None = None,
        kv_cache_dir: str | None = None,
        kv_cache_gb: float | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.repo_root = Path(repo_root)
        self.max_seq = int(max_seq)
        if prefix_cache_bytes is None:
            prefix_cache_bytes = int(os.environ.get("HTR_Q4_PREFIX_CACHE_BYTES", str(4 * 1024**3)))
        self.prefix_cache_max_bytes = max(0, int(prefix_cache_bytes))
        self._prefix_cache: OrderedDict[tuple[int, ...], tuple[int, int, int, bool]] = OrderedDict()
        self._prefix_hits: dict[tuple[int, ...], int] = {}
        self._nvme_hits_map: dict[tuple[int, ...], int] = {}
        # value: (snap_ptr, nbytes, last_argmax, has_logits)
        self._prefix_cache_bytes = 0
        self._slot_tokens: list[list[int]] = [[] for _ in range(Q4_MAX_SLOTS)]
        self._slot_last_am: list[int] = [-1] * Q4_MAX_SLOTS
        self._slot_last_lg: list[np.ndarray | None] = [None] * Q4_MAX_SLOTS
        self._spec_logits_buf: np.ndarray | None = None
        self._seen_buf: np.ndarray | None = None
        self.prefix_hits = 0
        self.hot_slot_hits = 0
        self.prefix_misses = 0
        self.prefix_saved_tokens = 0
        self.prefix_evictions = 0
        self.prefix_saves_rejected_budget = 0
        # Spec Q22.1: NVMe Tier-2 Persistent Prefix Snapshot Cache (.q4snap)
        if kv_cache_dir is None:
            kv_cache_dir = os.environ.get("HTR_Q4_KV_CACHE_DIR", "") or None
        if kv_cache_gb is None:
            kv_cache_gb = float(os.environ.get("HTR_Q4_KV_CACHE_GB", "16.0"))
        self._nvme_dir: Path | None = Path(kv_cache_dir) if kv_cache_dir else None
        self._nvme_max_bytes: int = max(0, int(float(kv_cache_gb) * (1024 ** 3)))
        self._nvme_min_toks: int = max(64, int(os.environ.get("HTR_Q4_NVME_MIN_TOKS", "256")))
        self._nvme_cache: OrderedDict[tuple[int, ...], tuple[str, int, int, bool]] = OrderedDict()
        self._nvme_bytes: int = 0
        self._model_fp: int = 0
        self.nvme_hits = 0
        self.nvme_writes = 0
        self.nvme_evictions = 0
        self.nvme_load_ms = 0.0
        self.spec_attempts = 0
        self.spec_drafted = 0
        self.spec_accepted = 0
        self.ngram_attempts = 0
        self.ngram_drafted = 0
        self.ngram_accepted = 0
        self.mtp_attempts = 0
        self.mtp_drafted = 0
        self.mtp_accepted = 0
        self.tree_forks = 0
        self.tree_branch_b_hits = 0
        self.tree_branch_b_extra_toks = 0
        self.tree_enabled = os.environ.get('HTR_Q4_TREE', '1') != '0'
        self.tree_kb = int(os.environ.get('HTR_Q4_TREE_KB', '1'))
        self.tree_min_p2 = float(os.environ.get('HTR_Q4_TREE_MIN_P2', '0.22'))
        self.mtp_loaded = False
        self.mtp_enabled = False
        self.dfly2_loaded = False
        self.dfly2_enabled = False
        self.photon_loaded = False
        self.photon_enabled = False

        t0 = time.perf_counter()
        self.manifest = json.loads((self.model_dir / "manifest_qwen4.json").read_text())
        ple_lm4_dir = self.model_dir / "ple_lm4"
        ple_fp8g_dir = self.model_dir / "ple_fp8g"
        # PLE placement/format: --ple-format {auto,lm4,fp8g,bf16}, --ple-storage {ssd,ram}.
        # Legacy env HTR_PLE_LM4=1 / HTR_PLE_FP8G=1 still force a format when ple_format=="auto".
        fmt = (ple_format or "auto").lower()
        if fmt == "auto":
            if os.environ.get("HTR_PLE_LM4") == "1":
                fmt = "lm4"
            elif os.environ.get("HTR_PLE_FP8G") == "1":
                fmt = "fp8g"
            elif (ple_lm4_dir / "ple_ssd_manifest.json").exists():
                fmt = "lm4"
            elif (ple_fp8g_dir / "ple_ssd_manifest.json").exists():
                fmt = "fp8g"
            else:
                fmt = "bf16"
        fmt_dirs = {"lm4": ple_lm4_dir, "fp8g": ple_fp8g_dir, "bf16": self.model_dir}
        if fmt not in fmt_dirs:
            raise ValueError(f"unknown ple_format {ple_format!r} (use auto|lm4|fp8g|bf16)")
        if not (fmt_dirs[fmt] / "ple_ssd_manifest.json").exists():
            raise FileNotFoundError(f"PLE format {fmt!r} requested but {fmt_dirs[fmt]}/ple_ssd_manifest.json is missing")
        self.ple_base_dir = fmt_dirs[fmt]
        self.ple_format = fmt
        storage = (ple_storage or "ssd").lower()
        if storage not in ("ssd", "ram"):
            raise ValueError(f"unknown ple_storage {ple_storage!r} (use ssd|ram)")
        self.ple_storage = storage
        # 'ram' = UMA-resident mmap (no SSD I/O, no LRU); 'ssd' = on-demand NVMe reads + optional hot-row LRU cache.
        os.environ["HTR_PLE_UMA"] = "1" if storage == "ram" else "0"
        self.ple_manifest = json.loads((self.ple_base_dir / "ple_ssd_manifest.json").read_text())
        self.protocol = Qwen4ChatProtocol(self.model_dir)

        self._dll_dirs = []
        if os.name == "nt":
            _add_dll = getattr(os, "add_dll_directory", None)
            if _add_dll is not None:
                try:
                    self._dll_dirs.append(_add_dll(str(self.repo_root)))
                except OSError:
                    pass
            _lib_name = "libqwen4_so4.dll"
        else:
            _lib_name = "libqwen4_so4.so"
        self.lib = ctypes.CDLL(str(self.repo_root / _lib_name))
        self._bind_ctypes()

        self.dense_bpw = float(self.manifest.get("dense_bpw", 3.0))
        dense_weights_file = self.manifest.get("dense_weights_file", "weights_dense_so4.bin")
        kdir = str(self.repo_root / "kernels" / "qwen4").encode()
        self.eng = self.lib.q4_engine_create(
            kdir,
            str(self.model_dir / "lut_vldb4x32.bin").encode(),
            str(self.model_dir / "codebook_i8.npy").encode(),
            str(self.model_dir / dense_weights_file).encode(),
            str(self.model_dir / "wsum_dense.bin").encode(),
            str(self.model_dir / "weights_bf16_aux.bin").encode(),
            str(self.model_dir / "embed_tokens.bf16.bin").encode(),
            self.max_seq,
        )
        if not self.eng:
            raise RuntimeError("q4_engine_create failed!")
        if self.dense_bpw >= 4.5:
            cb_k5 = self.manifest.get("dense_codebook_file", "codebook_k5_i8.npy")
            lut_k5 = self.manifest.get("dense_lut_file", "lut_k5_vldb4x32.bin")
            rc_k5 = self.lib.q4_engine_enable_k5_dense(
                self.eng,
                str(self.model_dir / cb_k5).encode(),
                str(self.model_dir / lut_k5).encode(),
                kdir,
            )
            if rc_k5 != 0:
                raise RuntimeError(f"q4_engine_enable_k5_dense failed rc={rc_k5}")

        self.lib.q4_engine_set_tunables(self.eng, npu_pf_min_m, npu_moe_min_cnt, moe_dec_mode, lm_mode)

        params = np.load(self.model_dir / "params_qwen4.npz")
        dm = self.manifest["dense_matrices"]
        am = self.manifest["aux_bf16"]

        def f32(key: str) -> np.ndarray:
            return np.ascontiguousarray(params[key], dtype=np.float32)

        def i64(key: str) -> np.ndarray:
            return np.ascontiguousarray(params[key], dtype=np.int64)

        # 1. Register SSD PLE + Hot-Row LRU Cache + Layer-1 PLE weights
        parts = self.ple_manifest["parts"]
        nparts = len(parts)
        c_paths = (ctypes.c_char_p * nparts)(*[(p["path"] if os.path.isabs(p["path"]) else str(self.ple_base_dir / p["path"])).encode() for p in parts])
        c_bases = np.ascontiguousarray([p["offset"] for p in parts], dtype=np.int64)
        c_rows = np.ascontiguousarray([p["rows"] for p in parts], dtype=np.int64)
        cache_b = (
            ctypes.c_uint64(0xFFFFFFFFFFFFFFFF).value
            if ple_cache_bytes is None
            else int(ple_cache_bytes)
        )

        p_mults = i64("ple.layer_multipliers")
        p_sizes = i64("ple.ngram_heads_vocab_sizes")
        p_offs = i64("ple.ngram_heads_offsets")
        p_conv = f32("ple.conv1d")
        p_nk = f32("ple.norm_key")
        p_nq = f32("ple.norm_query")
        p_nc = f32("ple.norm_conv")
        pk, pv = dm["ple.key_proj"], dm["ple.value_proj"]
        pk_su, pk_sv, pk_rs = f32("ple.key_proj.su"), f32("ple.key_proj.sv"), f32("ple.key_proj.rs")
        pv_su, pv_sv, pv_rs = f32("ple.value_proj.su"), f32("ple.value_proj.sv"), f32("ple.value_proj.rs")

        rc = self.lib.q4_engine_init_ple_ssd(
            self.eng, c_paths, c_bases.ctypes.data, c_rows.ctypes.data,
            nparts, int(self.ple_manifest["shard_stride"]), int(self.ple_manifest["row_bytes"]),
            int(self.ple_manifest["total_rows"]), ctypes.c_uint64(cache_b),
            p_mults.ctypes.data, p_sizes.ctypes.data, p_offs.ctypes.data,
            p_conv.ctypes.data, p_nk.ctypes.data, p_nq.ctypes.data, p_nc.ctypes.data,
            pk["offset"], pk["nbytes"], pk["wsum_offset"], pk_su.ctypes.data, pk_sv.ctypes.data, pk_rs.ctypes.data,
            pv["offset"], pv["nbytes"], pv["wsum_offset"], pv_su.ctypes.data, pv_sv.ctypes.data, pv_rs.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_init_ple_ssd failed rc={rc}")
        if self.ple_manifest.get("dtype") == "FP8G" and hasattr(self.lib, "q4_engine_set_ple_fp8g"):
            self.lib.q4_engine_set_ple_fp8g(self.eng, ctypes.c_float(float(self.ple_manifest["global_scale"])))
        elif self.ple_manifest.get("dtype") == "LM4" and hasattr(self.lib, "q4_engine_set_ple_lm4"):
            c_arr = np.ascontiguousarray(self.ple_manifest["centroids_bf16"], dtype=np.uint16)
            if len(c_arr) != 16:
                raise RuntimeError(f"Invalid LM4 centroids_bf16 length: {len(c_arr)}")
            self.lib.q4_engine_set_ple_lm4(self.eng, c_arr.ctypes.data)

        # 2. Register Final HC Mixer & LM Head
        fhc_n = f32("final_hc.norm")
        lm0, lm1 = dm["lm_head_h0"], dm["lm_head_h1"]
        lm0_su, lm0_sv, lm0_rs = f32("lm_head_h0.su"), f32("lm_head_h0.sv"), f32("lm_head_h0.rs")
        lm1_su, lm1_sv, lm1_rs = f32("lm_head_h1.su"), f32("lm_head_h1.sv"), f32("lm_head_h1.rs")
        self.lib.q4_engine_set_final_and_lm(
            self.eng,
            fhc_n.ctypes.data, am["final_hc.down"]["offset"], am["final_hc.up"]["offset"],
            lm0["offset"], lm0["nbytes"], lm0["wsum_offset"], lm0_su.ctypes.data, lm0_sv.ctypes.data, lm0_rs.ctypes.data,
            lm1["offset"], lm1["nbytes"], lm1["wsum_offset"], lm1_su.ctypes.data, lm1_sv.ctypes.data, lm1_rs.ctypes.data,
        )

        # 3. Register all 40 Layers + MoE Weights (auto-supports clean sharded MoE bins or legacy L00..L39)
        moe_shards = self.manifest.get("moe_weight_shards")
        moe_lps = int(self.manifest.get("moe_layers_per_shard", 10))
        moe_sc_file = self.manifest.get("moe_scales_file")
        moe_ws_file = self.manifest.get("moe_wsum_file")
        n_exp = int(self.manifest.get("num_experts", 256))
        moe_w_layer_bytes = n_exp * (
            int(self.manifest.get("moe_w13_bytes", 786432))
            + int(self.manifest.get("moe_w2_bytes", 393216))
        )
        moe_sc_layer_bytes = n_exp * int(self.manifest.get("moe_scales_floats_per_expert", 8704)) * 4
        moe_ws_layer_bytes = n_exp * int(self.manifest.get("moe_wsum_ints_per_expert", 3072)) * 4
        use_sharded_w = bool(
            moe_shards
            and moe_lps > 0
            and len(moe_shards) * moe_lps >= Q4_N_LAYERS
            and all((self.model_dir / s).is_file() for s in moe_shards)
        )
        use_sharded_sc = bool(moe_sc_file and (self.model_dir / moe_sc_file).is_file())
        use_sharded_ws = bool(moe_ws_file and (self.model_dir / moe_ws_file).is_file())

        layer_types = self.manifest["layer_types"]
        gdn_i = 0
        qsa_i = 0
        for l in range(Q4_N_LAYERS):
            is_qsa = 1 if layer_types[l] == "full_attention" else 0
            sub_idx = qsa_i if is_qsa else gdn_i
            if is_qsa:
                qsa_i += 1
            else:
                gdn_i += 1

            ahc_n = f32(f"L{l}.attn_hc.norm")
            ahc_i = f32(f"L{l}.attn_hc.inject")
            mhc_n = f32(f"L{l}.mlp_hc.norm")
            mhc_i = f32(f"L{l}.mlp_hc.inject")

            in_name = f"L{l}.qkv" if is_qsa else f"L{l}.qkvz"
            out_name = f"L{l}.o_proj" if is_qsa else f"L{l}.out_proj"
            mi, mo = dm[in_name], dm[out_name]
            mi_su, mi_sv, mi_rs = f32(f"{in_name}.su"), f32(f"{in_name}.sv"), f32(f"{in_name}.rs")
            mo_su, mo_sv, mo_rs = f32(f"{out_name}.su"), f32(f"{out_name}.sv"), f32(f"{out_name}.rs")

            if not is_qsa:
                gA = f32(f"L{l}.gdn.A_log")
                gdt = f32(f"L{l}.gdn.dt_bias")
                gc = f32(f"L{l}.gdn.conv1d")
                ga = f32(f"L{l}.gdn.in_a")
                gb = f32(f"L{l}.gdn.in_b")
                gn = f32(f"L{l}.gdn.norm")
                q_args = (0, 0, 0, 0, 0)
                g_args = (gA.ctypes.data, gdt.ctypes.data, gc.ctypes.data, ga.ctypes.data, gb.ctypes.data, gn.ctypes.data)
            else:
                qqn = f32(f"L{l}.qsa.q_norm")
                qkn = f32(f"L{l}.qsa.k_norm")
                qiqn = f32(f"L{l}.qsa.idx_q_norm")
                qikn = f32(f"L{l}.qsa.idx_k_norm")
                g_args = (0, 0, 0, 0, 0, 0)
                q_args = (qqn.ctypes.data, qkn.ctypes.data, qiqn.ctypes.data, qikn.ctypes.data, am[f"L{l}.qsa.idx_qk_proj"]["offset"])

            sh13, sh2 = dm[f"L{l}.sh_w13"], dm[f"L{l}.sh_w2"]
            sh13_su, sh13_sv, sh13_rs = f32(f"L{l}.sh_w13.su"), f32(f"L{l}.sh_w13.sv"), f32(f"L{l}.sh_w13.rs")
            sh2_su, sh2_sv, sh2_rs = f32(f"L{l}.sh_w2.su"), f32(f"L{l}.sh_w2.sv"), f32(f"L{l}.sh_w2.rs")
            rw = f32(f"L{l}.router_w")
            sgw = f32(f"L{l}.sh_gate_w")

            moe_w_spec = (
                f"{self.model_dir / moe_shards[l // moe_lps]}@{(l % moe_lps) * moe_w_layer_bytes}"
                if use_sharded_w else str(self.model_dir / f"weights_moe_L{l:02d}.bin")
            )
            moe_sc_spec = (
                f"{self.model_dir / moe_sc_file}@{l * moe_sc_layer_bytes}"
                if use_sharded_sc else str(self.model_dir / f"scales_moe_L{l:02d}.bin")
            )
            moe_ws_spec = (
                f"{self.model_dir / moe_ws_file}@{l * moe_ws_layer_bytes}"
                if use_sharded_ws else str(self.model_dir / f"wsum_moe_L{l:02d}.bin")
            )

            self.lib.q4_engine_register_layer(
                self.eng, l, is_qsa, sub_idx,
                ahc_n.ctypes.data, ahc_i.ctypes.data, am[f"L{l}.attn_hc.down"]["offset"], am[f"L{l}.attn_hc.up"]["offset"],
                mhc_n.ctypes.data, mhc_i.ctypes.data, am[f"L{l}.mlp_hc.down"]["offset"], am[f"L{l}.mlp_hc.up"]["offset"],
                mi["shape"][0], mi["offset"], mi["nbytes"], mi["wsum_offset"], mi_su.ctypes.data, mi_sv.ctypes.data, mi_rs.ctypes.data,
                mo["offset"], mo["nbytes"], mo["wsum_offset"], mo_su.ctypes.data, mo_sv.ctypes.data, mo_rs.ctypes.data,
                *g_args, *q_args,
                sh13["offset"], sh13["nbytes"], sh13["wsum_offset"], sh13_su.ctypes.data, sh13_sv.ctypes.data, sh13_rs.ctypes.data,
                sh2["offset"], sh2["nbytes"], sh2["wsum_offset"], sh2_su.ctypes.data, sh2_sv.ctypes.data, sh2_rs.ctypes.data,
                rw.ctypes.data, sgw.ctypes.data,
                moe_w_spec.encode(),
                moe_sc_spec.encode(),
                moe_ws_spec.encode(),
            )

        params.close()

        # 4. Q5.2: Optional Zen 5 AVX-512 DFly2 drafter (116 MiB, 0 B draft KV, -399 MiB vs MTP-3)
        if dfly2_path is None:
            dfly2_path = os.environ.get("HTR_DFLY2_PATH", "") or None
        if dfly2_path and os.path.isfile(dfly2_path) and hasattr(self.lib, "q4_engine_load_dfly2"):
            rc_df = int(self.lib.q4_engine_load_dfly2(self.eng, str(dfly2_path).encode()))
            if rc_df != 0:
                raise RuntimeError(f"q4_engine_load_dfly2({dfly2_path}) failed rc={rc_df}")
            self.dfly2_loaded = True
            self.dfly2_enabled = True

        # 4b. Q6.2: Optional PHOTON v3 Mode-A + PHOTON-DSA prefill accelerator (opt-in!)
        if photon_adapter is None:
            photon_adapter = os.environ.get("HTR_PHOTON_ADAPTER", "") or None
        if photon_min_len is None:
            photon_min_len = int(os.environ.get("HTR_PHOTON_MIN_LEN", "8192"))
        if photon_dsa_budget is None:
            photon_dsa_budget = int(os.environ.get("HTR_PHOTON_DSA_BUDGET", "2048"))
        if photon_hops is None:
            photon_hops = int(os.environ.get("HTR_PHOTON_HOPS", "1"))
        self.photon_hops = max(0, min(3, int(photon_hops)))
        if photon_adapter and os.path.isfile(photon_adapter) and hasattr(self.lib, "q4_engine_load_photon"):
            rc_ph = int(self.lib.q4_engine_load_photon(
                self.eng, str(photon_adapter).encode(), int(photon_min_len), int(photon_dsa_budget)
            ))
            if rc_ph != 0:
                raise RuntimeError(f"q4_engine_load_photon({photon_adapter}) failed rc={rc_ph}")
            if hasattr(self.lib, "q4_engine_set_photon_hops"):
                self.lib.q4_engine_set_photon_hops(self.eng, int(self.photon_hops))
            self.photon_loaded = True
            self.photon_enabled = True

        # 5. Wave 36A: Auto-load lean Native MTP sidecar (~344 MiB) unless DFly2 is active or MTP disabled
        mtp_manifest_path = self.model_dir / "manifest_mtp.json"
        if enable_mtp is None:
            enable_mtp = (not self.dfly2_loaded) and (os.environ.get("HTR_DISABLE_MTP", "0") != "1")
        elif self.dfly2_loaded:
            enable_mtp = False
        if enable_mtp and mtp_manifest_path.is_file():
            self._load_mtp(mtp_manifest_path)

        self.lib.q4_slot_reset(self.eng, 0)
        self.load_time_s = time.perf_counter() - t0
        st = self.get_stats()
        mtp_tag = " | Native MTP: ON (~344 MiB)" if self.mtp_loaded else (" | Native DFly2: ON (116 MiB, 0 B draft KV)" if self.dfly2_loaded else "")
        bb_tag = f" | Dense: SO4-K{self.dense_bpw:.1f}" if self.dense_bpw >= 4.5 else ""
        print(
            f"[Qwen4-35B-A3B NPU] Loaded 40 layers in {self.load_time_s:.2f}s{bb_tag}{mtp_tag} | "
            f"PLE SSD: {self.ple_manifest['total_rows']:,} rows ({self.ple_manifest['total_rows']*self.ple_manifest['row_bytes']/1024**3:.2f} GiB on NVMe) | "
            f"Hot PLE LRU Cache: {st['ple_cache_arena_mb']:.1f} MiB ({st['ple_cache_cap_rows']:,} rows)",
            flush=True,
        )

        self._nvme_init()

    def _load_mtp(self, manifest_path: Path) -> None:
        m_mtp = json.loads(manifest_path.read_text())
        p_mtp = np.load(self.model_dir / "params_mtp.npz")
        dm = m_mtp["dense_matrices"]
        am = m_mtp["aux_bf16"]

        def f32(key: str) -> np.ndarray:
            return np.ascontiguousarray(p_mtp[key], dtype=np.float32)

        pfe = f32("pre_fc_norm_embedding")
        pfh = f32("pre_fc_norm_hidden")
        fhcn = f32("final_hc.norm")
        ahcn = f32("L0.attn_hc.norm")
        ahci = f32("L0.attn_hc.inject")
        mhcn = f32("L0.mlp_hc.norm")
        mhci = f32("L0.mlp_hc.inject")

        mi, mo = dm["L0.qkv"], dm["L0.o_proj"]
        mi_su, mi_sv, mi_rs = f32("L0.qkv.su"), f32("L0.qkv.sv"), f32("L0.qkv.rs")
        mo_su, mo_sv, mo_rs = f32("L0.o_proj.su"), f32("L0.o_proj.sv"), f32("L0.o_proj.rs")

        qqn = f32("L0.qsa.q_norm")
        qkn = f32("L0.qsa.k_norm")
        qiqn = f32("L0.qsa.idx_q_norm")
        qikn = f32("L0.qsa.idx_k_norm")

        sh13, sh2 = dm["L0.sh_w13"], dm["L0.sh_w2"]
        sh13_su, sh13_sv, sh13_rs = f32("L0.sh_w13.su"), f32("L0.sh_w13.sv"), f32("L0.sh_w13.rs")
        sh2_su, sh2_sv, sh2_rs = f32("L0.sh_w2.su"), f32("L0.sh_w2.sv"), f32("L0.sh_w2.rs")
        rw = f32("L0.router_w")
        sgw = f32("L0.sh_gate_w")

        rc = self.lib.q4_engine_load_mtp(
            self.eng,
            str(self.model_dir / "weights_mtp_dense_so4.bin").encode(),
            str(self.model_dir / "wsum_mtp_dense.bin").encode(),
            str(self.model_dir / "weights_mtp_aux_bf16.bin").encode(),
            pfe.ctypes.data, pfh.ctypes.data,
            am["fc_embedding"]["offset"], am["fc_hidden"]["offset"],
            fhcn.ctypes.data, am["final_hc.down"]["offset"], am["final_hc.up"]["offset"],
            ahcn.ctypes.data, ahci.ctypes.data, am["L0.attn_hc.down"]["offset"], am["L0.attn_hc.up"]["offset"],
            mhcn.ctypes.data, mhci.ctypes.data, am["L0.mlp_hc.down"]["offset"], am["L0.mlp_hc.up"]["offset"],
            mi["offset"], mi["nbytes"], mi["wsum_offset"], mi_su.ctypes.data, mi_sv.ctypes.data, mi_rs.ctypes.data,
            mo["offset"], mo["nbytes"], mo["wsum_offset"], mo_su.ctypes.data, mo_sv.ctypes.data, mo_rs.ctypes.data,
            qqn.ctypes.data, qkn.ctypes.data, qiqn.ctypes.data, qikn.ctypes.data, am["L0.qsa.idx_qk_proj"]["offset"],
            sh13["offset"], sh13["nbytes"], sh13["wsum_offset"], sh13_su.ctypes.data, sh13_sv.ctypes.data, sh13_rs.ctypes.data,
            sh2["offset"], sh2["nbytes"], sh2["wsum_offset"], sh2_su.ctypes.data, sh2_sv.ctypes.data, sh2_rs.ctypes.data,
            rw.ctypes.data, sgw.ctypes.data,
            str(self.model_dir / "weights_mtp_moe.bin").encode(),
            str(self.model_dir / "scales_mtp_moe.bin").encode(),
            str(self.model_dir / "wsum_mtp_moe.bin").encode(),
        )
        p_mtp.close()
        if rc != 0:
            raise RuntimeError(f"q4_engine_load_mtp failed rc={rc}")
        self.mtp_loaded = True
        self.mtp_enabled = True
        k3_lm_path = os.environ.get("HTR_MTP_DRAFT_LM_K3", "").strip()
        if k3_lm_path and os.path.exists(k3_lm_path) and hasattr(self.lib, "q4_engine_load_mtp_draft_lm_k3"):
            if self.lib.q4_engine_load_mtp_draft_lm_k3(self.eng, k3_lm_path.encode()) == 0:
                self.set_mtp_opts(vocab_cap=65536, lm_np=0)
        sc_path = os.environ.get("HTR_SPEC_COST_JSON", "").strip()
        if sc_path and os.path.exists(sc_path) and hasattr(self.lib, "q4_engine_load_spec_cost"):
            _scd = json.loads(Path(sc_path).read_text())
            _cg = np.ascontiguousarray(_scd["cal_g"], dtype=np.float32)
            _ag = np.ascontiguousarray(_scd["abar_g"], dtype=np.float32)
            _cs = np.ascontiguousarray(_scd.get("cal_s", _scd["cal_g"]), dtype=np.float32)
            _as = np.ascontiguousarray(_scd.get("abar_s", _scd["abar_g"]), dtype=np.float32)
            self.lib.q4_engine_load_spec_cost(
                self.eng, _cg.ctypes.data, _ag.ctypes.data, _cs.ctypes.data, _as.ctypes.data,
                ctypes.c_float(float(_scd["t"][0])), ctypes.c_float(float(_scd["t"][1])),
            )
            self.lib.q4_engine_set_mtp_conf_mode(self.eng, 2)

    def _bind_ctypes(self) -> None:
        L = self.lib
        L.q4_engine_create.argtypes = [ctypes.c_char_p] * 7 + [ctypes.c_int]
        L.q4_engine_create.restype = ctypes.c_void_p
        L.q4_engine_enable_k5_dense.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        L.q4_engine_enable_k5_dense.restype = ctypes.c_int
        bind_fast_sampler(L)
        L.q4_engine_destroy.argtypes = [ctypes.c_void_p]
        L.q4_engine_set_tunables.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.q4_engine_init_ple_ssd.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_init_ple_ssd.restype = ctypes.c_int
        if hasattr(L, "q4_engine_set_ple_fp8g"):
            L.q4_engine_set_ple_fp8g.argtypes = [ctypes.c_void_p, ctypes.c_float]
            L.q4_engine_set_ple_fp8g.restype = None
        if hasattr(L, "q4_engine_set_ple_lm4"):
            L.q4_engine_set_ple_lm4.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.q4_engine_set_ple_lm4.restype = None
        if hasattr(L, "q4_engine_set_mtp_conf_mode"):
            L.q4_engine_set_mtp_conf_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.q4_engine_set_mtp_conf_mode.restype = None
        if hasattr(L, "q4_engine_load_mtp_draft_lm_k3"):
            L.q4_engine_load_mtp_draft_lm_k3.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.q4_engine_load_mtp_draft_lm_k3.restype = ctypes.c_int
        if hasattr(L, "q4_engine_load_spec_cost"):
            L.q4_engine_load_spec_cost.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
            ]
            L.q4_engine_load_spec_cost.restype = None
        if hasattr(L, "q4_engine_get_mtp_last_p1"):
            L.q4_engine_get_mtp_last_p1.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.q4_engine_get_mtp_last_p1.restype = ctypes.c_int
        L.q4_engine_set_final_and_lm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_register_layer.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ]
        L.q4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q4_slot_reset.restype = ctypes.c_int
        if hasattr(L, "q4_engine_set_slot_vision"):
            L.q4_engine_set_slot_vision.argtypes = [
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ]
            L.q4_engine_set_slot_vision.restype = ctypes.c_int
        if hasattr(L, "q4_engine_clear_slot_vision_embeds"):
            L.q4_engine_clear_slot_vision_embeds.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.q4_engine_clear_slot_vision_embeds.restype = ctypes.c_int
        L.q4_slot_get_seq_len.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q4_slot_get_seq_len.restype = ctypes.c_int
        L.q4_slot_save_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_void_p]
        L.q4_slot_save_snapshot.restype = ctypes.c_void_p
        if hasattr(L, "q4_slot_set_dedup_tokens"):
            L.q4_slot_set_dedup_tokens.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            L.q4_slot_set_dedup_tokens.restype = None
        if hasattr(L, "q4_slot_save_snapshot_dedup"):
            L.q4_slot_save_snapshot_dedup.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
            ]
            L.q4_slot_save_snapshot_dedup.restype = ctypes.c_void_p
        if hasattr(L, "q4_engine_get_qsa_pool_stats"):
            L.q4_engine_get_qsa_pool_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.q4_engine_get_qsa_pool_stats.restype = None
        if hasattr(L, "q4_snapshot_plan"):
            L.q4_snapshot_plan.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            L.q4_snapshot_plan.restype = ctypes.c_int
        if hasattr(L, "q4_slot_flush_gdn"):
            L.q4_slot_flush_gdn.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.q4_slot_flush_gdn.restype = ctypes.c_int
        L.q4_slot_restore_snapshot.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.q4_slot_restore_snapshot.restype = ctypes.c_int
        L.q4_snapshot_get_last.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        L.q4_snapshot_get_last.restype = ctypes.c_int
        L.q4_snapshot_bytes.argtypes = [ctypes.c_void_p]
        L.q4_snapshot_bytes.restype = ctypes.c_size_t
        L.q4_snapshot_free.argtypes = [ctypes.c_void_p]
        L.q4_snapshot_free_pooled.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(L, "q4_snapshot_save_file"):
            L.q4_snapshot_save_file.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
            L.q4_snapshot_save_file.restype = ctypes.c_int
        if hasattr(L, "q4_snapshot_load_file"):
            L.q4_snapshot_load_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
            L.q4_snapshot_load_file.restype = ctypes.c_void_p
        L.q4_engine_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        ]
        L.q4_engine_forward.restype = ctypes.c_int
        L.q4_engine_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        ]
        L.q4_engine_decode_batch.restype = ctypes.c_int
        L.q4_engine_prefill_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_prefill_batch.restype = ctypes.c_int
        L.q4_engine_spec_verify.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        ]
        L.q4_engine_spec_verify.restype = ctypes.c_int
        L.q4_engine_spec_commit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.q4_engine_spec_commit.restype = ctypes.c_int
        L.q4_engine_spec_verify_multi.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        ]
        L.q4_engine_spec_verify_multi.restype = ctypes.c_int
        L.q4_engine_spec_verify_multi_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_spec_verify_multi_ex.restype = ctypes.c_int
        L.q4_engine_spec_commit_multi.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
        ]
        L.q4_engine_spec_commit_multi.restype = ctypes.c_int
        L.q4_engine_mspec_draft_verify.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_mspec_draft_verify.restype = ctypes.c_int
        L.q4_engine_mspec_draft_verify_k.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_mspec_draft_verify_k.restype = ctypes.c_int
        L.q4_engine_spec_verify_multi_ragged.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_spec_verify_multi_ragged.restype = ctypes.c_int
        L.q4_engine_mspec_draft_verify_ragged.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_mspec_draft_verify_ragged.restype = ctypes.c_int
        L.q4_engine_set_hybrid_dec.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q4_engine_set_hc_int8.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q4_engine_set_so4_pf.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q4_engine_reset_prof.argtypes = [ctypes.c_void_p]
        L.q4_engine_get_prof.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.q4_engine_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        L.q4_engine_load_mtp.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ]
        L.q4_engine_load_mtp.restype = ctypes.c_int
        L.q4_engine_set_mtp.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q4_engine_set_mtp_opts.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.q4_engine_set_res_batch_moe.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        L.q4_engine_mtp_draft.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_float
        ]
        L.q4_engine_mtp_draft.restype = ctypes.c_int
        L.q4_engine_mtp_spec_greedy.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_mtp_spec_greedy.restype = ctypes.c_int
        if hasattr(L, "q4_engine_mtp_spec_greedy_ex"):
            L.q4_engine_mtp_spec_greedy_ex.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            L.q4_engine_mtp_spec_greedy_ex.restype = ctypes.c_int
        L.q4_engine_mtp_spec_verify.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.q4_engine_mtp_spec_verify.restype = ctypes.c_int
        if hasattr(L, "q4_engine_mtp_spec_verify_ex"):
            L.q4_engine_mtp_spec_verify_ex.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            L.q4_engine_mtp_spec_verify_ex.restype = ctypes.c_int
        if hasattr(L, "q4_engine_spec_verify_tree"):
            L.q4_engine_spec_verify_tree.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            L.q4_engine_spec_verify_tree.restype = ctypes.c_int
        if hasattr(L, "q4_engine_spec_commit_tree"):
            L.q4_engine_spec_commit_tree.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ]
            L.q4_engine_spec_commit_tree.restype = ctypes.c_int
        if hasattr(L, "q4_engine_mtp_spec_verify_tree"):
            L.q4_engine_mtp_spec_verify_tree.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
                ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            L.q4_engine_mtp_spec_verify_tree.restype = ctypes.c_int
        L.q4_engine_reset_mtp_prof.argtypes = [ctypes.c_void_p]
        L.q4_engine_get_mtp_prof.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(L, "q4_engine_load_photon"):
            L.q4_engine_load_photon.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            L.q4_engine_load_photon.restype = ctypes.c_int
            L.q4_engine_set_photon.argtypes = [ctypes.c_void_p, ctypes.c_int]
            if hasattr(L, "q4_engine_set_photon_hops"):
                L.q4_engine_set_photon_hops.argtypes = [ctypes.c_void_p, ctypes.c_int]
                L.q4_engine_set_photon_hops.restype = None
            L.q4_engine_get_photon_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(L, "q4_engine_load_dfly2"):
            L.q4_engine_load_dfly2.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.q4_engine_load_dfly2.restype = ctypes.c_int
            L.q4_engine_set_dfly2.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.q4_engine_dfly2_reset_prof.argtypes = [ctypes.c_void_p]
            L.q4_engine_dfly2_get_prof.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.q4_engine_dfly2_spec_greedy.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            L.q4_engine_dfly2_spec_greedy.restype = ctypes.c_int
            L.q4_engine_dfly2_spec_verify.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_float,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            L.q4_engine_dfly2_spec_verify.restype = ctypes.c_int

    def set_mtp(self, enabled: bool) -> None:
        if not self.mtp_loaded:
            self.mtp_enabled = False
            return
        self.lib.q4_engine_set_mtp(self.eng, 1 if enabled else 0)
        self.mtp_enabled = bool(enabled)

    def set_mtp_opts(self, vocab_cap: int = 81920, lm_np: int = 0) -> None:
        self.lib.q4_engine_set_mtp_opts(self.eng, int(vocab_cap), int(lm_np))

    def set_res_batch_moe(self, w13_cost: float = 26.5, w2_cost: float = 0.0) -> None:
        self.lib.q4_engine_set_res_batch_moe(
            self.eng, ctypes.c_float(float(w13_cost)), ctypes.c_float(float(w2_cost))
        )

    def mtp_draft(
        self,
        slot_id: int,
        last_tok: int,
        k: int = 2,
        min_margin: float = 1.0,
    ) -> list[int]:
        if not self.mtp_enabled or k <= 0:
            return []
        k_c = min(int(k), 7)
        out = np.empty(k_c, dtype=np.int64)
        n = int(self.lib.q4_engine_mtp_draft(
            self.eng, int(slot_id), int(last_tok), k_c, out.ctypes.data, ctypes.c_float(float(min_margin))
        ))
        return [int(out[i]) for i in range(n)] if n > 0 else []

    def reset_mtp_prof(self) -> None:
        self.lib.q4_engine_reset_mtp_prof(self.eng)

    def get_mtp_prof(self) -> dict[str, float]:
        p = np.zeros(4, dtype=np.float64)
        self.lib.q4_engine_get_mtp_prof(self.eng, p.ctypes.data)
        return {
            "sync_kv_ms": round(float(p[0]) * 1e3, 3),
            "fusion_hc_ms": round(float(p[1]) * 1e3, 3),
            "qsa_moe_ms": round(float(p[2]) * 1e3, 3),
            "lm_head_ms": round(float(p[3]) * 1e3, 3),
        }

    def reset(self, slot_id: int = 0) -> None:
        self.lib.q4_slot_reset(self.eng, slot_id)
        if 0 <= slot_id < Q4_MAX_SLOTS:
            self._slot_tokens[slot_id] = []
            self._slot_last_am[slot_id] = -1
            self._slot_last_lg[slot_id] = None

    def set_slot_vision(
        self,
        slot_id: int,
        pos3d: np.ndarray,
        rope_delta: int,
        img_positions: np.ndarray,
        img_embeds: np.ndarray,
    ) -> None:
        if not hasattr(self.lib, "q4_engine_set_slot_vision"):
            raise RuntimeError("libqwen4_so4.so does not export q4_engine_set_slot_vision; rebuild with scripts/build_qwen4.sh")
        p3 = np.ascontiguousarray(pos3d, dtype=np.int32)
        mrope_len = int(p3.shape[1]) if p3.ndim == 2 else 0
        ipos = np.ascontiguousarray(img_positions, dtype=np.int32)
        iemb = np.ascontiguousarray(img_embeds, dtype=np.float32)
        n_img = int(ipos.size)
        rc = self.lib.q4_engine_set_slot_vision(
            self.eng, int(slot_id),
            p3.ctypes.data if mrope_len > 0 else 0, mrope_len, int(rope_delta),
            ipos.ctypes.data if n_img > 0 else 0,
            iemb.ctypes.data if n_img > 0 else 0,
            n_img,
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_set_slot_vision failed rc={rc}")

    def clear_slot_vision_embeds(self, slot_id: int) -> None:
        if hasattr(self.lib, "q4_engine_clear_slot_vision_embeds"):
            self.lib.q4_engine_clear_slot_vision_embeds(self.eng, int(slot_id))

    def forward(
        self,
        token_ids: list[int],
        slot_id: int = 0,
        return_logits: bool = True,
        compute_lm: bool = True,
        reuse_buf: bool = False,
        cache_keys: list[int] | None = None,
    ) -> tuple[int, np.ndarray | None]:
        arr = np.ascontiguousarray(token_ids, dtype=np.int64)
        logits = (self._get_spec_logits_buf(1)[0] if reuse_buf else np.empty(Q4_VOCAB, dtype=np.float32)) if return_logits else None
        need_lm = compute_lm or return_logits
        argmax = ctypes.c_int32(-1)
        rc = self.lib.q4_engine_forward(
            self.eng, slot_id, arr.ctypes.data, len(arr),
            logits.ctypes.data if logits is not None else 0,
            ctypes.byref(argmax) if need_lm else 0,
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward failed rc={rc}")
        am = int(argmax.value) if need_lm else -1
        if 0 <= slot_id < Q4_MAX_SLOTS:
            rec_keys = cache_keys if cache_keys is not None else token_ids
            self._slot_tokens[slot_id].extend(int(t) for t in rec_keys)
            self._slot_last_am[slot_id] = am
            self._slot_last_lg[slot_id] = None if reuse_buf else (logits.copy() if logits is not None else None)
        return am, logits

    def step_batch(
        self,
        slot_ids: list[int],
        token_ids: list[int],
        return_logits: bool = False,
        reuse_buf: bool = False,
    ) -> tuple[list[int], np.ndarray | None]:
        B = len(slot_ids)
        if B == 1:
            am, lg = self.forward([token_ids[0]], slot_id=slot_ids[0], return_logits=return_logits, reuse_buf=reuse_buf)
            return [am], (lg[None, :] if lg is not None else None)
        s_arr = np.ascontiguousarray(slot_ids, dtype=np.int32)
        t_arr = np.ascontiguousarray(token_ids, dtype=np.int64)
        logits = (self._get_spec_logits_buf(B) if reuse_buf else np.empty((B, Q4_VOCAB), dtype=np.float32)) if return_logits else None
        ams = np.empty(B, dtype=np.int32)
        rc = self.lib.q4_engine_decode_batch(
            self.eng, s_arr.ctypes.data, t_arr.ctypes.data, B,
            logits.ctypes.data if logits is not None else 0,
            ams.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_decode_batch failed rc={rc}")
        out_ams = [int(x) for x in ams]
        for i, sid in enumerate(slot_ids):
            if 0 <= sid < Q4_MAX_SLOTS:
                self._slot_tokens[sid].append(int(token_ids[i]))
                self._slot_last_am[sid] = out_ams[i]
                self._slot_last_lg[sid] = None if reuse_buf else (logits[i].copy() if logits is not None else None)
        return out_ams, logits

    def prefill_batch(
        self,
        slot_ids: list[int],
        token_lists: list[list[int]],
        return_logits: bool = False,
        key_lists: list[list[int]] | None = None,
    ) -> tuple[list[int], np.ndarray | None]:
        """Packed variable-length multi-slot prefill (B = 1..8, sum(lens) <= 512)."""
        B = len(slot_ids)
        if B == 1:
            am, lg = self.forward(
                token_lists[0], slot_id=slot_ids[0], return_logits=return_logits,
                cache_keys=(key_lists[0] if key_lists is not None else None),
            )
            return [am], (lg[None, :] if lg is not None else None)
        flat: list[int] = []
        lens: list[int] = []
        for tl in token_lists:
            flat.extend(int(t) for t in tl)
            lens.append(len(tl))
        s_arr = np.ascontiguousarray(slot_ids, dtype=np.int32)
        t_arr = np.ascontiguousarray(flat, dtype=np.int64)
        l_arr = np.ascontiguousarray(lens, dtype=np.int32)
        logits = np.empty((B, Q4_VOCAB), dtype=np.float32) if return_logits else None
        ams = np.empty(B, dtype=np.int32)
        rc = self.lib.q4_engine_prefill_batch(
            self.eng, s_arr.ctypes.data, t_arr.ctypes.data, l_arr.ctypes.data, B,
            logits.ctypes.data if logits is not None else 0,
            ams.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_prefill_batch failed rc={rc}")
        out_ams = [int(x) for x in ams]
        for i, sid in enumerate(slot_ids):
            if 0 <= sid < Q4_MAX_SLOTS:
                rec = key_lists[i] if key_lists is not None else token_lists[i]
                self._slot_tokens[sid].extend(int(t) for t in rec)
                self._slot_last_am[sid] = out_ams[i]
                self._slot_last_lg[sid] = logits[i].copy() if logits is not None else None
        return out_ams, logits

    @staticmethod
    def _pop_2q_victim(cache: OrderedDict, hits_map: dict, protect_key=None):
        """Nefon a36288c transfer: 2Q LRU — evict oldest 0-hit probationary entry before protected hits>=1."""
        victim = None
        for k in cache:
            if protect_key is not None and k == protect_key:
                continue
            if hits_map.get(k, 0) == 0:
                victim = k
                break
        if victim is None:
            for k in cache:
                if protect_key is not None and k == protect_key:
                    continue
                victim = k
                break
        if victim is None:
            return None, None
        val = cache.pop(victim)
        hits_map.pop(victim, None)
        return victim, val

    def _put_prefix_snapshot(
        self,
        slot_id: int,
        last_am: int = -1,
        last_lg: np.ndarray | None = None,
        protect_key: tuple[int, ...] | None = None,
    ) -> None:
        if self.prefix_cache_max_bytes <= 0:
            return
        toks = self._slot_tokens[slot_id]
        if len(toks) < 24:
            return
        key = tuple(toks)
        if protect_key is not None and key == protect_key:
            if key in self._prefix_cache:
                self._prefix_cache.move_to_end(key)
            return
        existing = self._prefix_cache.get(key)
        is_upgrade = False
        if existing is not None:
            if last_lg is not None and not existing[3]:
                is_upgrade = True
            else:
                self._prefix_cache.move_to_end(key)
                return

        prot_bytes = (
            self._prefix_cache[protect_key][1]
            if (protect_key is not None and protect_key in self._prefix_cache)
            else 0
        )

        # X1 transactional pre-admission: plan exact payload bytes BEFORE mutating cache, copying, or freeing existing upgrade entry.
        if hasattr(self.lib, "q4_snapshot_plan"):
            plan = _Q4SnapshotPlan()
            rc = int(self.lib.q4_snapshot_plan(self.eng, slot_id, 1 if last_lg is not None else 0, ctypes.byref(plan)))
            if rc != 0 or not plan.eligible:
                return
            if int(plan.total_bytes) + prot_bytes > self.prefix_cache_max_bytes:
                # Preserve exact GDN canonicalization point without allocating or copying snapshot payload!
                if plan.gdn_rep_pending > 0 and hasattr(self.lib, "q4_slot_flush_gdn"):
                    self.lib.q4_slot_flush_gdn(self.eng, slot_id)
                self.prefix_saves_rejected_budget += 1
                return

        lg_ptr = last_lg.ctypes.data if last_lg is not None else 0
        tok_arr = None
        if hasattr(self.lib, "q4_slot_set_dedup_tokens"):
            tok_arr = np.asarray(toks, dtype=np.int32)
            self.lib.q4_slot_set_dedup_tokens(self.eng, slot_id, tok_arr.ctypes.data, int(tok_arr.size))
        sn = self.lib.q4_slot_save_snapshot(self.eng, slot_id, int(last_am), lg_ptr)
        if not sn:
            return
        nb = int(self.lib.q4_snapshot_bytes(ctypes.c_void_p(sn)))
        if nb + prot_bytes > self.prefix_cache_max_bytes:
            self.lib.q4_snapshot_free_pooled(self.eng, ctypes.c_void_p(sn))
            self.prefix_saves_rejected_budget += 1
            return

        # Commit transactionally: compute net bytes accounting for replaced upgrade entry, evict non-protected LRU victims, then install.
        replace_bytes = existing[1] if is_upgrade else 0
        net_bytes = self._prefix_cache_bytes - replace_bytes + nb
        victims: list[tuple[int, ...]] = []
        if net_bytes > self.prefix_cache_max_bytes:
            cur = net_bytes
            # Nefon a36288c 2Q LRU: evict 0-hit probationary entries before protected hits>=1 entries
            for pass_hot in (False, True):
                if cur <= self.prefix_cache_max_bytes:
                    break
                for k, v in self._prefix_cache.items():
                    if k == protect_key or (is_upgrade and k == key):
                        continue
                    is_hot = self._prefix_hits.get(k, 0) > 0
                    if is_hot != pass_hot:
                        continue
                    victims.append(k)
                    cur -= v[1]
                    if cur <= self.prefix_cache_max_bytes:
                        break
            if cur > self.prefix_cache_max_bytes:
                self.lib.q4_snapshot_free_pooled(self.eng, ctypes.c_void_p(sn))
                self.prefix_saves_rejected_budget += 1
                return

        for vk in victims:
            old = self._prefix_cache.pop(vk)
            self._prefix_hits.pop(vk, None)
            self._prefix_cache_bytes -= old[1]
            self.lib.q4_snapshot_free_pooled(self.eng, ctypes.c_void_p(old[0]))
            self.prefix_evictions += 1

        if is_upgrade:
            old_up = self._prefix_cache.pop(key)
            self._prefix_cache_bytes -= old_up[1]
            self.lib.q4_snapshot_free_pooled(self.eng, ctypes.c_void_p(old_up[0]))

        self._prefix_cache[key] = (int(sn), nb, int(last_am), last_lg is not None)
        self._prefix_cache_bytes += nb
        if self._nvme_dir is not None and len(key) >= self._nvme_min_toks:
            self._nvme_put(key, int(sn), int(last_am), last_lg is not None)

    def _compute_model_fp(self) -> int:
        h = hashlib.blake2b(digest_size=8)
        mpath = self.model_dir / "manifest_qwen4.json"
        h.update(mpath.read_bytes() if mpath.is_file() else str(self.model_dir).encode())
        h.update(f"|ple={getattr(self, 'ple_format_active', 'auto')}|bf16gdn={os.environ.get('HTR_GDN_BF16_STATE', '1')}|mtp={int(self.mtp_loaded)}".encode())
        return int.from_bytes(h.digest(), "little")

    def _nvme_key_hex(self, key: tuple[int, ...]) -> str:
        arr = np.asarray(key, dtype=np.int32)
        h = hashlib.blake2b(arr.tobytes(), digest_size=16)
        h.update(self._model_fp.to_bytes(8, "little"))
        return h.hexdigest()

    def _nvme_index_path(self) -> Path:
        assert self._nvme_dir is not None
        return self._nvme_dir / "index.json"

    def _nvme_save_index(self) -> None:
        if self._nvme_dir is None:
            return
        idx_obj = {
            "version": 1,
            "model_fp": self._model_fp,
            "entries": [
                {
                    "hex": fname[:-7] if fname.endswith(".q4snap") else fname,
                    "file": fname,
                    "bytes": int(fbytes),
                    "last_am": int(lam),
                    "has_logits": bool(hlg),
                    "seq_len": len(k),
                }
                for k, (fname, fbytes, lam, hlg) in self._nvme_cache.items()
            ],
        }
        tmp = self._nvme_dir / f"index.json.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(idx_obj))
        os.replace(tmp, self._nvme_index_path())

    def _nvme_init(self) -> None:
        self._model_fp = self._compute_model_fp()
        if self._nvme_dir is None or self._nvme_max_bytes <= 0 or self.prefix_cache_max_bytes <= 0:
            self._nvme_dir = None
            return
        if not (hasattr(self.lib, "q4_snapshot_save_file") and hasattr(self.lib, "q4_snapshot_load_file")):
            self._nvme_dir = None
            return
        self._nvme_dir.mkdir(parents=True, exist_ok=True)
        idx_path = self._nvme_index_path()
        if not idx_path.is_file():
            return
        try:
            data = json.loads(idx_path.read_text())
        except Exception:
            return
        if int(data.get("model_fp", -1)) != self._model_fp:
            return
        loaded = 0
        for ent in data.get("entries", []):
            khex = str(ent.get("hex", ""))
            fname = str(ent.get("file", f"{khex}.q4snap"))
            spath = self._nvme_dir / fname
            tpath = self._nvme_dir / f"{khex}.tok"
            if not (spath.is_file() and tpath.is_file()):
                continue
            try:
                toks = tuple(np.fromfile(tpath, dtype=np.int32).tolist())
            except Exception:
                continue
            if not toks or len(toks) > self.max_seq:
                continue
            fbytes = int(spath.stat().st_size)
            self._nvme_cache[toks] = (fname, fbytes, int(ent.get("last_am", -1)), bool(ent.get("has_logits", False)))
            self._nvme_bytes += fbytes
            loaded += 1
        while self._nvme_bytes > self._nvme_max_bytes and self._nvme_cache:
            _, (fn, fb, _, _) = self._nvme_cache.popitem(last=False)
            self._nvme_bytes -= fb
            try:
                (self._nvme_dir / fn).unlink(missing_ok=True)
                (self._nvme_dir / (fn[:-7] + ".tok")).unlink(missing_ok=True)
            except Exception:
                pass
        if loaded > 0:
            print(f"[qwen4] NVMe Tier-2 prefix cache mounted: {self._nvme_dir} ({loaded} entries, {self._nvme_bytes / (1024**2):.1f} MiB)", flush=True)

    def _nvme_put(self, key: tuple[int, ...], sn_ptr: int, last_am: int, has_logits: bool) -> None:
        if self._nvme_dir is None or self._nvme_max_bytes <= 0:
            return
        ex = self._nvme_cache.get(key)
        if ex is not None:
            if ex[3] or not has_logits:
                self._nvme_cache.move_to_end(key)
                return
        khex = self._nvme_key_hex(key)
        fname = f"{khex}.q4snap"
        spath = self._nvme_dir / fname
        tpath = self._nvme_dir / f"{khex}.tok"
        rc = int(self.lib.q4_snapshot_save_file(
            self.eng, ctypes.c_void_p(sn_ptr), str(spath).encode(), ctypes.c_uint64(self._model_fp)
        ))
        if rc != 0 or not spath.is_file():
            return
        ttmp = self._nvme_dir / f"{khex}.tok.tmp.{os.getpid()}"
        np.asarray(key, dtype=np.int32).tofile(ttmp)
        os.replace(ttmp, tpath)
        fbytes = int(spath.stat().st_size)
        if ex is not None:
            self._nvme_bytes -= ex[1]
            self._nvme_cache.pop(key, None)
        self._nvme_cache[key] = (fname, fbytes, int(last_am), bool(has_logits))
        self._nvme_bytes += fbytes
        self.nvme_writes += 1
        while self._nvme_bytes > self._nvme_max_bytes and len(self._nvme_cache) > 1:
            vk, vval = self._pop_2q_victim(self._nvme_cache, self._nvme_hits_map, protect_key=key)
            if vk is None: break
            fn, fb, _, _ = vval
            self._nvme_bytes -= fb
            self.nvme_evictions += 1
            try:
                (self._nvme_dir / fn).unlink(missing_ok=True)
                (self._nvme_dir / (fn[:-7] + ".tok")).unlink(missing_ok=True)
            except Exception:
                pass
        self._nvme_save_index()

    def _nvme_find_best(self, seq: list[int], min_len: int, return_logits: bool) -> tuple[tuple[int, ...] | None, int]:
        if not self._nvme_cache or self._nvme_dir is None:
            return None, 0
        n = len(seq)
        best_key: tuple[int, ...] | None = None
        best_len = min_len
        for key, entry in self._nvme_cache.items():
            kl = len(key)
            if kl <= best_len or kl > n:
                continue
            if kl == n:
                if return_logits and not entry[3]:
                    continue
                if not return_logits and entry[2] < 0:
                    continue
            if key[0] == seq[0] and key[-1] == seq[kl - 1] and key[kl >> 1] == seq[kl >> 1]:
                if tuple(seq[:kl]) == key:
                    best_len = kl
                    best_key = key
        return best_key, (best_len if best_key is not None else 0)

    def _nvme_promote(self, key: tuple[int, ...]) -> tuple[int, int, int, bool] | None:
        if self._nvme_dir is None or key not in self._nvme_cache:
            return None
        fname, _fb, last_am, has_lg = self._nvme_cache[key]
        spath = self._nvme_dir / fname
        if not spath.is_file():
            self._nvme_cache.pop(key, None)
            return None
        t0 = time.perf_counter()
        sn = self.lib.q4_snapshot_load_file(self.eng, str(spath).encode(), ctypes.c_uint64(self._model_fp))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not sn:
            return None
        nb = int(self.lib.q4_snapshot_bytes(ctypes.c_void_p(sn)))
        if nb > self.prefix_cache_max_bytes:
            self.lib.q4_snapshot_free_pooled(self.eng, ctypes.c_void_p(sn))
            return None
        while self._prefix_cache_bytes + nb > self.prefix_cache_max_bytes and self._prefix_cache:
            _, old = self._pop_2q_victim(self._prefix_cache, self._prefix_hits)
            if old is None: break
            self._prefix_cache_bytes -= old[1]
            self.lib.q4_snapshot_free_pooled(self.eng, ctypes.c_void_p(old[0]))
            self.prefix_evictions += 1
        entry = (int(sn), nb, int(last_am), bool(has_lg))
        self._prefix_cache[key] = entry
        self._prefix_cache_bytes += nb
        self._nvme_cache.move_to_end(key)
        self._nvme_hits_map[key] = self._nvme_hits_map.get(key, 0) + 1
        self.nvme_hits += 1
        self.nvme_load_ms += dt_ms
        return entry

    def _find_boundary_splits(self, prompt_ids: list[int], matched_len: int) -> list[int]:
        """Wave 25A: Find natural system/multi-turn <|im_end|> boundaries PLUS exact semantic
        paragraph-break ('\\n\\n', token 271) or 64-tok block snapshot inside long user/RAG bodies
        so sequential RAG-in-user & multi-turn requests reuse 95%+ of shared prefixes with ZERO
        redundant near-end splits!
        """
        if self.prefix_cache_max_bytes <= 0:
            return []
        im_end = self.protocol.im_end
        n = len(prompt_ids)
        splits: list[int] = []
        prev = matched_len
        # 1. System-end and multi-turn history <|im_end|> boundaries (skip tiny <64 tok splits that double cold short-prompt TTFT!)
        for i in range(max(64, matched_len), n - 16):
            if prompt_ids[i] == im_end:
                cut = i + 1
                if cut < n and prompt_ids[cut] == 198:  # '\n'
                    cut += 1
                min_gap = 64
                if cut - prev >= min_gap and cut <= n - 16:
                    splits.append(cut)
                    prev = cut
                    if len(splits) >= 3:
                        break
        # 2. Long user/RAG body snapshot: if tail after last split is >= 320 toks, snap right at the last
        #    '\n\n' (token 271) before the question (caches 100% of the shared RAG document!), else 64-tok grid!
        last_cut = splits[-1] if splits else matched_len
        if n - last_cut >= 320:
            doc_cut = -1
            lo = max(last_cut + 192, n - 160)
            hi = n - 14
            for i in range(hi, lo - 1, -1):
                if prompt_ids[i] == 271:  # '\n\n' in Qwen BPE
                    doc_cut = i + 1
                    break
            if doc_cut < 0:
                blk = ((n - 40) // 64) * 64
                if blk - last_cut >= 192 and n - blk >= 16:
                    doc_cut = blk
            if doc_cut > last_cut and n - doc_cut >= 14:
                splits.append(doc_cut)
        # Wave 32A: Drop tiny (<96 tok) initial system-prompt split when a long (>=320 tok) doc/multi-turn split
        # follows right after — avoids an extra full 40-layer 11.52 GiB weight pass (~85 ms) on cold long RAG!
        if len(splits) >= 2 and (splits[0] - matched_len) < 96 and (splits[-1] - splits[0]) >= 320:
            splits.pop(0)
        return splits

    def prepare_slot_prefix(
        self,
        free_slots: list[int],
        prompt_ids: list[int],
        return_logits: bool = False,
        cache_keys: list[int] | None = None,
    ) -> tuple[int, int, int, np.ndarray | None]:
        """Select optimal free slot (Hot-Slot > Prefix Cache > Cold) WITHOUT running delta forward yet.
        Returns (slot, matched_len, exact_am_or_neg1, exact_lg_or_None).
        """
        match_seq = cache_keys if cache_keys is not None else prompt_ids
        n = len(match_seq)
        best_hot_slot = -1
        best_hot_len = 0
        for s in free_slots:
            st = self._slot_tokens[s]
            sl = len(st)
            if sl == 0 or sl > n:
                continue
            if sl == n:
                if return_logits and self._slot_last_lg[s] is None:
                    continue
                if not return_logits and self._slot_last_am[s] < 0:
                    continue
            if st[0] == match_seq[0] and st[-1] == match_seq[sl - 1] and match_seq[:sl] == st:
                if sl > best_hot_len:
                    best_hot_len = sl
                    best_hot_slot = s

        best_cache_key: tuple[int, ...] | None = None
        best_cache_len = 0
        if self._prefix_cache:
            for key, entry in self._prefix_cache.items():
                kl = len(key)
                if kl <= best_hot_len or kl <= best_cache_len or kl > n:
                    continue
                if kl == n:
                    if return_logits and not entry[3]:
                        continue
                    if not return_logits and entry[2] < 0:
                        continue
                if key[0] == match_seq[0] and key[-1] == match_seq[kl - 1] and key[kl >> 1] == match_seq[kl >> 1]:
                    if tuple(match_seq[:kl]) == key:
                        best_cache_len = kl
                        best_cache_key = key

        best_nvme_key, best_nvme_len = self._nvme_find_best(match_seq, max(best_hot_len, best_cache_len), return_logits)
        if best_nvme_key is not None and best_nvme_len > max(best_hot_len, best_cache_len):
            if self._nvme_promote(best_nvme_key) is not None:
                best_cache_key = best_nvme_key
                best_cache_len = best_nvme_len

        if best_hot_slot >= 0 and best_hot_len >= best_cache_len:
            slot = best_hot_slot
            self.hot_slot_hits += 1
            self.prefix_saved_tokens += best_hot_len
            if best_hot_len == n:
                lg = self._slot_last_lg[slot].copy() if (return_logits and self._slot_last_lg[slot] is not None) else None
                return slot, n, self._slot_last_am[slot], lg
            return slot, best_hot_len, -1, None
        if best_cache_key is not None:
            slot = min(free_slots, key=lambda s: len(self._slot_tokens[s]))
            if best_cache_key in self._prefix_cache:
                self._prefix_cache.move_to_end(best_cache_key)
            if len(self._slot_tokens[slot]) >= 64:
                self._put_prefix_snapshot(
                    slot, self._slot_last_am[slot], self._slot_last_lg[slot], protect_key=best_cache_key
                )
            entry = self._prefix_cache.get(best_cache_key)
            if entry is None:
                self.reset(slot)
                self.prefix_misses += 1
                return slot, 0, -1, None
            self._prefix_cache.move_to_end(best_cache_key)
            self._prefix_hits[best_cache_key] = self._prefix_hits.get(best_cache_key, 0) + 1
            rc = self.lib.q4_slot_restore_snapshot(self.eng, slot, ctypes.c_void_p(entry[0]))
            if rc != 0:
                raise RuntimeError(f"q4_slot_restore_snapshot failed rc={rc}")
            self._slot_tokens[slot] = list(best_cache_key)
            self.prefix_hits += 1
            self.prefix_saved_tokens += best_cache_len
            if best_cache_len == n:
                am_c = ctypes.c_int32(0)
                lg = np.empty(Q4_VOCAB, dtype=np.float32) if return_logits else None
                rc2 = self.lib.q4_snapshot_get_last(
                    ctypes.c_void_p(entry[0]), ctypes.byref(am_c), lg.ctypes.data if lg is not None else 0
                )
                if rc2 != 0:
                    raise RuntimeError(f"q4_snapshot_get_last failed rc={rc2}")
                self._slot_last_am[slot] = int(am_c.value)
                self._slot_last_lg[slot] = lg.copy() if lg is not None else None
                return slot, n, int(am_c.value), lg
            return slot, best_cache_len, -1, None
        slot = min(free_slots, key=lambda s: len(self._slot_tokens[s]))
        if len(self._slot_tokens[slot]) >= 64:
            self._put_prefix_snapshot(slot, self._slot_last_am[slot], self._slot_last_lg[slot])
        self.reset(slot)
        self.prefix_misses += 1
        return slot, 0, -1, None

    def select_and_prefill(
        self,
        free_slots: list[int],
        prompt_ids: list[int],
        return_logits: bool = False,
        defer_snapshot: bool = False,
    ) -> tuple[int, int, np.ndarray | None, int]:
        """Pick optimal free slot (Zero-Copy Hot-Slot > Prefix Cache > Cold) and prefill delta tokens.
        Returns (chosen_slot, argmax, logits_or_None, cached_prefix_tokens).
        When defer_snapshot=True, sets self._pending_snap=(slot, am, lg_or_None) so caller can emit
        the first SSE token immediately before calling flush_deferred_snapshot()!
        """
        self._pending_snap: tuple[int, int, np.ndarray | None] | None = None
        n = len(prompt_ids)
        best_hot_slot = -1
        best_hot_len = 0
        for s in free_slots:
            st = self._slot_tokens[s]
            sl = len(st)
            if sl == 0 or sl > n:
                continue
            if sl == n:
                if return_logits and self._slot_last_lg[s] is None:
                    continue
                if not return_logits and self._slot_last_am[s] < 0:
                    continue
            if st[0] == prompt_ids[0] and st[-1] == prompt_ids[sl - 1] and prompt_ids[:sl] == st:
                if sl > best_hot_len:
                    best_hot_len = sl
                    best_hot_slot = s

        best_cache_key: tuple[int, ...] | None = None
        best_cache_len = 0
        if self._prefix_cache:
            for key, entry in self._prefix_cache.items():
                kl = len(key)
                if kl <= best_hot_len or kl <= best_cache_len or kl > n:
                    continue
                if kl == n:
                    if return_logits and not entry[3]:
                        continue
                    if not return_logits and entry[2] < 0:
                        continue
                if key[0] == prompt_ids[0] and key[-1] == prompt_ids[kl - 1] and key[kl >> 1] == prompt_ids[kl >> 1]:
                    if tuple(prompt_ids[:kl]) == key:
                        best_cache_len = kl
                        best_cache_key = key

        best_nvme_key, best_nvme_len = self._nvme_find_best(prompt_ids, max(best_hot_len, best_cache_len), return_logits)
        if best_nvme_key is not None and best_nvme_len > max(best_hot_len, best_cache_len):
            if self._nvme_promote(best_nvme_key) is not None:
                best_cache_key = best_nvme_key
                best_cache_len = best_nvme_len

        # Case 1: Zero-Copy Hot-Slot Continuation (0.0 ms restore!)
        was_hot_hit = False
        if best_hot_slot >= 0 and best_hot_len >= best_cache_len:
            was_hot_hit = True
            slot = best_hot_slot
            matched = best_hot_len
            self.hot_slot_hits += 1
            self.prefix_saved_tokens += matched
            if matched == n:
                lg = self._slot_last_lg[slot].copy() if (return_logits and self._slot_last_lg[slot] is not None) else None
                return slot, self._slot_last_am[slot], lg, matched
        # Case 2: LRU Prefix State Cache Hit (~0.7 ms parallel restore!)
        elif best_cache_key is not None:
            # Prefer an empty/shortest free slot to preserve other hot conversations
            slot = min(free_slots, key=lambda s: len(self._slot_tokens[s]))
            if best_cache_key in self._prefix_cache:
                self._prefix_cache.move_to_end(best_cache_key)
            # Snapshot evicted hot conversation if valuable (never evicting best_cache_key!)
            if len(self._slot_tokens[slot]) >= 64:
                self._put_prefix_snapshot(
                    slot, self._slot_last_am[slot], self._slot_last_lg[slot], protect_key=best_cache_key
                )
            entry = self._prefix_cache.get(best_cache_key)
            if entry is None:
                self.reset(slot)
                matched = 0
            else:
                self._prefix_cache.move_to_end(best_cache_key)
                self._prefix_hits[best_cache_key] = self._prefix_hits.get(best_cache_key, 0) + 1
                rc = self.lib.q4_slot_restore_snapshot(self.eng, slot, ctypes.c_void_p(entry[0]))
                if rc != 0:
                    raise RuntimeError(f"q4_slot_restore_snapshot failed rc={rc}")
                self._slot_tokens[slot] = list(best_cache_key)
                matched = best_cache_len
                self.prefix_hits += 1
                self.prefix_saved_tokens += matched
                if matched == n:
                    am_c = ctypes.c_int32(0)
                    lg = np.empty(Q4_VOCAB, dtype=np.float32) if return_logits else None
                    rc2 = self.lib.q4_snapshot_get_last(
                        ctypes.c_void_p(entry[0]), ctypes.byref(am_c), lg.ctypes.data if lg is not None else 0
                    )
                    if rc2 != 0:
                        raise RuntimeError(f"q4_snapshot_get_last failed rc={rc2}")
                    self._slot_last_am[slot] = int(am_c.value)
                    self._slot_last_lg[slot] = lg.copy() if lg is not None else None
                    return slot, int(am_c.value), lg, matched
        # Case 3: Cold miss
        else:
            slot = min(free_slots, key=lambda s: len(self._slot_tokens[s]))
            if len(self._slot_tokens[slot]) >= 64:
                self._put_prefix_snapshot(slot, self._slot_last_am[slot], self._slot_last_lg[slot])
            self.reset(slot)
            matched = 0
            self.prefix_misses += 1

        # Wave 16C: Multi-boundary snapshots (system + multi-doc RAG + multi-turn) with ZERO LM-head overhead!
        for split_at in self._find_boundary_splits(prompt_ids, matched):
            if split_at > matched:
                self.forward(prompt_ids[matched:split_at], slot_id=slot, return_logits=False, compute_lm=False)
                self._put_prefix_snapshot(slot, -1, None)
                matched = split_at

        am, lg = self.forward(prompt_ids[matched:], slot_id=slot, return_logits=return_logits)
        # Cache full prompt prefix ONLY when it adds substantial new prefix (>= 64 toks beyond last boundary/cache)
        # so sequential RAG questions over a cached doc don't flood LRU with useless 90 MiB leaf snapshots!
        if n >= 32 and not was_hot_hit and (n - matched >= 64 or matched == 0):
            if defer_snapshot:
                self._pending_snap = (slot, am, lg if return_logits else None)
            else:
                self._put_prefix_snapshot(slot, am, lg if return_logits else None)
        return slot, am, lg, best_hot_len if was_hot_hit else best_cache_len

    def flush_deferred_snapshot(self) -> None:
        ps = getattr(self, "_pending_snap", None)
        if ps is not None:
            self._pending_snap = None
            self._put_prefix_snapshot(ps[0], ps[1], ps[2])

    def snapshot_slot_if_long(self, slot_id: int) -> None:
        if 0 <= slot_id < Q4_MAX_SLOTS and len(self._slot_tokens[slot_id]) >= 64:
            self._put_prefix_snapshot(slot_id, self._slot_last_am[slot_id], self._slot_last_lg[slot_id])

    def spec_step_greedy(
        self,
        slot_id: int,
        last_tok: int,
        draft_tokens: list[int],
        source: str = "ngram",
    ) -> tuple[list[int], int]:
        """Verify [last_tok, *draft_tokens] in 1 batched pass with exact state rollback/commit.
        Returns (emitted_tokens, n_accepted_drafts).
        """
        K = len(draft_tokens)
        if K <= 0 or K >= Q4_MAX_VERIFY_M:
            am, _ = self.forward([last_tok], slot_id=slot_id, return_logits=False)
            return [am], 0
        toks = [int(last_tok)] + [int(t) for t in draft_tokens]
        M = len(toks)
        t_arr = np.ascontiguousarray(toks, dtype=np.int64)
        ams = np.empty(M, dtype=np.int32)
        rc = self.lib.q4_engine_spec_verify(self.eng, slot_id, t_arr.ctypes.data, M, 0, ams.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"q4_engine_spec_verify failed rc={rc}")

        acc = 0
        while acc < K and int(ams[acc]) == draft_tokens[acc]:
            acc += 1
        n_commit = acc + 1
        rc2 = self.lib.q4_engine_spec_commit(self.eng, slot_id, n_commit)
        if rc2 != 0:
            raise RuntimeError(f"q4_engine_spec_commit failed rc={rc2}")

        bonus = int(ams[acc])
        emitted = list(draft_tokens[:acc]) + [bonus]
        if 0 <= slot_id < Q4_MAX_SLOTS:
            self._slot_tokens[slot_id].extend(toks[:n_commit])
            self._slot_last_am[slot_id] = bonus
            self._slot_last_lg[slot_id] = None
        self.spec_attempts += 1
        self.spec_drafted += K
        self.spec_accepted += acc
        if source == "mtp":
            self.mtp_attempts += 1
            self.mtp_drafted += K
            self.mtp_accepted += acc
        else:
            self.ngram_attempts += 1
            self.ngram_drafted += K
            self.ngram_accepted += acc
        return emitted, acc

    def _get_spec_logits_buf(self, rows: int) -> np.ndarray:
        """Wave 62A: Lazy pre-faulted reusable spec logits buffer (eliminates 2,000 mmap faults + TLB shootdown/step!)."""
        if self._spec_logits_buf is None or self._spec_logits_buf.shape[0] < rows:
            cap = max(Q4_MAX_SLOTS, rows)
            self._spec_logits_buf = np.zeros((cap, Q4_VOCAB), dtype=np.float32)
        return self._spec_logits_buf[:rows]

    def _verify_draft_rows(
        self,
        logits_all: np.ndarray,
        row_offset: int,
        draft_tokens: list[int],
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        seen_tokens: list[int] | np.ndarray | None,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        """X2a: Zero-copy Leviathan rejection-sampling verifier with reusable int64 seen buffer."""
        K = len(draft_tokens)
        seen_buf: np.ndarray | None = None
        n_seen = 0
        if repetition_penalty != 1.0 and seen_tokens is not None:
            n_seen = len(seen_tokens)
            need = n_seen + K
            if self._seen_buf is None or self._seen_buf.size < need:
                cap = max(need, 256, (self._seen_buf.size * 2) if self._seen_buf is not None else 0)
                self._seen_buf = np.empty(cap, dtype=np.int64)
            seen_buf = self._seen_buf
            if n_seen > 0:
                seen_buf[:n_seen] = seen_tokens

        acc = 0
        bonus = -1
        use_dense_c = _can_use_dense_c(logits_all[row_offset], temperature, top_p, top_k)
        for j in range(K):
            cur_seen = seen_buf[:n_seen] if (seen_buf is not None and n_seen > 0) else None
            d = draft_tokens[j]
            if use_dense_c:
                accepted_c, r_c = _dense_verify_row_c(
                    logits_all[row_offset + j], d, temperature, repetition_penalty, cur_seen, rng
                )
                if r_c != -2:
                    if accepted_c:
                        acc += 1
                        if seen_buf is not None:
                            seen_buf[n_seen] = d
                            n_seen += 1
                        continue
                    bonus = r_c
                    break
            idx, probs = _logits_to_dist(
                logits_all[row_offset + j], temperature, top_p, top_k, repetition_penalty, cur_seen, copy=False
            )
            n_idx = len(idx)
            hit_i = -1
            if n_idx <= 64:
                for k in range(n_idx):
                    if int(idx[k]) == d:
                        hit_i = k
                        break
            else:
                hits = np.flatnonzero(idx == d)
                if hits.size > 0:
                    hit_i = int(hits[0])
            p_d = float(probs[hit_i]) if hit_i >= 0 else 0.0
            if float(rng.random()) < p_d:
                acc += 1
                if seen_buf is not None:
                    seen_buf[n_seen] = d
                    n_seen += 1
            else:
                # Exact residual distribution: p'(x) proportional to max(0, p(x) - 1_{x==d})
                if hit_i >= 0:
                    probs[hit_i] = 0.0
                s = float(probs.sum())
                if s > 1e-12:
                    probs /= s
                    bonus = _sample_from_dist(idx, probs, rng, skip_single_rng=False)
                else:
                    bonus = int(idx[0])
                break

        if bonus < 0:
            cur_seen = seen_buf[:n_seen] if (seen_buf is not None and n_seen > 0) else None
            if use_dense_c:
                tok_c = _dense_sample_c(
                    logits_all[row_offset + K], temperature, repetition_penalty, cur_seen, rng, exclude_tok=-1
                )
                if tok_c >= 0:
                    bonus = tok_c
            if bonus < 0:
                idx, probs = _logits_to_dist(
                    logits_all[row_offset + K], temperature, top_p, top_k, repetition_penalty, cur_seen, copy=False
                )
                bonus = _sample_from_dist(idx, probs, rng)

        return acc, bonus

    def spec_step_sampled(
        self,
        slot_id: int,
        last_tok: int,
        draft_tokens: list[int],
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        seen_tokens: list[int] | None = None,
        rng: np.random.Generator | None = None,
        source: str = "ngram",
    ) -> tuple[list[int], int]:
        """Wave 12A: Lossless Leviathan rejection-sampling speculative verification for temperature > 0!
        Exact target distribution equivalence for deterministic n-gram drafts (q(d)=1).
        """
        K = len(draft_tokens)
        if rng is None:
            rng = np.random.default_rng()
        if K <= 0 or K >= Q4_MAX_VERIFY_M:
            am, lg = self.forward([last_tok], slot_id=slot_id, return_logits=True)
            tok = sample_token(lg, temperature, top_p, top_k, repetition_penalty, seen_tokens, rng)
            return [tok], 0
        toks = [int(last_tok)] + [int(t) for t in draft_tokens]
        M = len(toks)
        t_arr = np.ascontiguousarray(toks, dtype=np.int64)
        logits_all = self._get_spec_logits_buf(M)
        ams = np.empty(M, dtype=np.int32)
        rc = self.lib.q4_engine_spec_verify(self.eng, slot_id, t_arr.ctypes.data, M, logits_all.ctypes.data, ams.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"q4_engine_spec_verify failed rc={rc}")

        acc, bonus = self._verify_draft_rows(
            logits_all, 0, draft_tokens, temperature, top_p, top_k, repetition_penalty, seen_tokens, rng
        )

        n_commit = acc + 1
        rc2 = self.lib.q4_engine_spec_commit(self.eng, slot_id, n_commit)
        if rc2 != 0:
            raise RuntimeError(f"q4_engine_spec_commit failed rc={rc2}")

        emitted = list(draft_tokens[:acc]) + [bonus]
        if 0 <= slot_id < Q4_MAX_SLOTS:
            self._slot_tokens[slot_id].extend(toks[:n_commit])
            self._slot_last_am[slot_id] = int(ams[acc])
            self._slot_last_lg[slot_id] = None
        self.spec_attempts += 1
        self.spec_drafted += K
        self.spec_accepted += acc
        if source == "mtp":
            self.mtp_attempts += 1
            self.mtp_drafted += K
            self.mtp_accepted += acc
        else:
            self.ngram_attempts += 1
            self.ngram_drafted += K
            self.ngram_accepted += acc
        return emitted, acc

    def mtp_spec_step_greedy(
        self,
        slot_id: int,
        last_tok: int,
        k: int = 3,
        min_margin: float = 1.2,
        preset_draft: list[int] | None = None,
    ) -> tuple[list[int], int] | None:
        """Wave 36B + 67A: Fused 1-epoch Stacked N-gram Preset + Native MTP draft + target spec_verify + overlapped-exit spec_commit!"""
        use_dfly2 = self.dfly2_enabled and not self.mtp_enabled
        if (not self.mtp_enabled and not use_dfly2) or k <= 0:
            return None
        k_c = min(int(k), 7)
        emitted_arr = np.empty(k_c + 1, dtype=np.int64)
        n_dr = ctypes.c_int(0)
        n_ac = ctypes.c_int(0)
        np_len = 0
        if use_dfly2:
            df_mm = max(float(min_margin), 1.5)
            n_emit = int(self.lib.q4_engine_dfly2_spec_greedy(
                self.eng, int(slot_id), int(last_tok), k_c, ctypes.c_float(df_mm),
                emitted_arr.ctypes.data, ctypes.byref(n_dr), ctypes.byref(n_ac),
            ))
        elif preset_draft:
            pre_arr = np.asarray(preset_draft[:k_c], dtype=np.int64)
            np_len = int(pre_arr.size)
            n_emit = int(self.lib.q4_engine_mtp_spec_greedy_ex(
                self.eng, int(slot_id), int(last_tok), k_c, ctypes.c_float(float(min_margin)),
                pre_arr.ctypes.data, np_len,
                emitted_arr.ctypes.data, ctypes.byref(n_dr), ctypes.byref(n_ac),
            ))
        else:
            n_emit = int(self.lib.q4_engine_mtp_spec_greedy(
                self.eng, int(slot_id), int(last_tok), k_c, ctypes.c_float(float(min_margin)),
                emitted_arr.ctypes.data, ctypes.byref(n_dr), ctypes.byref(n_ac),
            ))
        if n_emit < 0:
            raise RuntimeError(f"q4_engine_mtp_spec_greedy failed rc={n_emit}")
        if n_emit == 0:
            return None
        acc = int(n_ac.value)
        nd = int(n_dr.value)
        emitted = [int(emitted_arr[i]) for i in range(n_emit)]
        if 0 <= slot_id < Q4_MAX_SLOTS:
            self._slot_tokens[slot_id].append(int(last_tok))
            if acc > 0:
                self._slot_tokens[slot_id].extend(emitted[:acc])
            self._slot_last_am[slot_id] = emitted[acc]
            self._slot_last_lg[slot_id] = None
        self.spec_attempts += 1
        self.spec_drafted += nd
        self.spec_accepted += acc
        if np_len > 0:
            ng_dr = min(nd, np_len)
            ng_ac = min(acc, ng_dr)
            self.ngram_attempts += 1
            self.ngram_drafted += ng_dr
            self.ngram_accepted += ng_ac
            if nd > ng_dr:
                self.mtp_attempts += 1
                self.mtp_drafted += nd - ng_dr
                self.mtp_accepted += max(0, acc - ng_dr)
        else:
            self.mtp_attempts += 1
            self.mtp_drafted += nd
            self.mtp_accepted += acc
        return emitted, acc

    def _verify_tree_rows(
        self,
        logits_all: np.ndarray,
        draft_a: list[int],
        draft_b: list[int],
        d_fork: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        seen_tokens: list[int] | np.ndarray | None,
        rng: np.random.Generator,
    ) -> tuple[list[int], list[int], int, bool, int]:
        """Q7.1: Exact 0-TV Leviathan tree rejection sampling with Branch-B rescue!
        Returns (emitted, path, n_accepted, hit_branch_b, extra_b_toks).
        """
        n_a = len(draft_a)
        n_b = len(draft_b)
        seen_buf: np.ndarray | None = None
        n_seen = 0
        if repetition_penalty != 1.0 and seen_tokens is not None:
            n_seen = len(seen_tokens)
            need = n_seen + n_a + n_b
            if self._seen_buf is None or self._seen_buf.size < need:
                cap = max(need, 256, (self._seen_buf.size * 2) if self._seen_buf is not None else 0)
                self._seen_buf = np.empty(cap, dtype=np.int64)
            seen_buf = self._seen_buf
            if n_seen > 0:
                seen_buf[:n_seen] = seen_tokens

        def _find_hit(idx: np.ndarray, d: int) -> int:
            n_idx = len(idx)
            if n_idx <= 64:
                for k_i in range(n_idx):
                    if int(idx[k_i]) == d:
                        return k_i
                return -1
            hits = np.flatnonzero(idx == d)
            return int(hits[0]) if hits.size > 0 else -1

        path: list[int] = [0]
        emitted: list[int] = []
        bonus = -1
        hit_b = False
        extra_b = 0

        use_dense_c = _can_use_dense_c(logits_all[0], temperature, top_p, top_k)
        for j in range(n_a):
            cur_seen = seen_buf[:n_seen] if (seen_buf is not None and n_seen > 0) else None
            d = draft_a[j]
            accepted = False
            r = -1
            if use_dense_c:
                accepted_c, r_c = _dense_verify_row_c(
                    logits_all[j], d, temperature, repetition_penalty, cur_seen, rng
                )
                if r_c != -2:
                    accepted, r = accepted_c, r_c
                else:
                    use_dense_c = False
            if not use_dense_c:
                idx, probs = _logits_to_dist(
                    logits_all[j], temperature, top_p, top_k, repetition_penalty, cur_seen, copy=False
                )
                hit_i = _find_hit(idx, d)
                p_d = float(probs[hit_i]) if hit_i >= 0 else 0.0
                if float(rng.random()) < p_d:
                    accepted = True
                else:
                    if hit_i >= 0:
                        probs[hit_i] = 0.0
                    s = float(probs.sum())
                    if s > 1e-12:
                        probs /= s
                        r = _sample_from_dist(idx, probs, rng, skip_single_rng=False)
                    else:
                        r = int(idx[0])
            if accepted:
                path.append(1 + j)
                emitted.append(d)
                if seen_buf is not None:
                    seen_buf[n_seen] = d
                    n_seen += 1
            else:
                # Exact 0-TV Branch-B Rescue: r is an exact residual sample from p_target(row j)!
                if n_b > 0 and j == d_fork and r == draft_b[0]:
                    hit_b = True
                    b_root = 1 + n_a
                    path.append(b_root)
                    emitted.append(r)
                    extra_b = 1
                    if seen_buf is not None:
                        seen_buf[n_seen] = r
                        n_seen += 1
                    # Continue exact Leviathan verification along Branch B[1..n_b-1]
                    b_rejected = False
                    for kb in range(1, n_b):
                        cur_seen = seen_buf[:n_seen] if (seen_buf is not None and n_seen > 0) else None
                        db = draft_b[kb]
                        b_acc = False
                        b_res = -1
                        if use_dense_c:
                            b_acc_c, b_res_c = _dense_verify_row_c(
                                logits_all[b_root + kb - 1], db, temperature, repetition_penalty, cur_seen, rng
                            )
                            if b_res_c != -2:
                                b_acc, b_res = b_acc_c, b_res_c
                            else:
                                use_dense_c = False
                        if not use_dense_c:
                            b_idx, b_probs = _logits_to_dist(
                                logits_all[b_root + kb - 1], temperature, top_p, top_k, repetition_penalty, cur_seen, copy=False
                            )
                            bh = _find_hit(b_idx, db)
                            p_db = float(b_probs[bh]) if bh >= 0 else 0.0
                            if float(rng.random()) < p_db:
                                b_acc = True
                            else:
                                if bh >= 0:
                                    b_probs[bh] = 0.0
                                bs = float(b_probs.sum())
                                if bs > 1e-12:
                                    b_probs /= bs
                                    b_res = _sample_from_dist(b_idx, b_probs, rng, skip_single_rng=False)
                                else:
                                    b_res = int(b_idx[0])
                        if b_acc:
                            path.append(b_root + kb)
                            emitted.append(db)
                            extra_b += 1
                            if seen_buf is not None:
                                seen_buf[n_seen] = db
                                n_seen += 1
                        else:
                            bonus = b_res
                            b_rejected = True
                            break
                    if not b_rejected:
                        cur_seen = seen_buf[:n_seen] if (seen_buf is not None and n_seen > 0) else None
                        if use_dense_c:
                            bonus = _dense_sample_c(
                                logits_all[b_root + n_b - 1], temperature, repetition_penalty, cur_seen, rng, exclude_tok=-1
                            )
                        else:
                            b_idx, b_probs = _logits_to_dist(
                                logits_all[b_root + n_b - 1], temperature, top_p, top_k, repetition_penalty, cur_seen, copy=False
                            )
                            bonus = _sample_from_dist(b_idx, b_probs, rng, skip_single_rng=False)
                    emitted.append(bonus)
                    return emitted, path, len(path) - 1, hit_b, extra_b

                bonus = r
                emitted.append(bonus)
                return emitted, path, len(path) - 1, False, 0

        # All n_a Branch A tokens accepted -> sample bonus from row n_a
        cur_seen = seen_buf[:n_seen] if (seen_buf is not None and n_seen > 0) else None
        if use_dense_c:
            bonus = _dense_sample_c(
                logits_all[n_a], temperature, repetition_penalty, cur_seen, rng, exclude_tok=-1
            )
        else:
            idx, probs = _logits_to_dist(
                logits_all[n_a], temperature, top_p, top_k, repetition_penalty, cur_seen, copy=False
            )
            bonus = _sample_from_dist(idx, probs, rng, skip_single_rng=False)
        emitted.append(bonus)
        return emitted, path, n_a, False, 0

    def mtp_spec_step_sampled(
        self,
        slot_id: int,
        last_tok: int,
        k: int = 3,
        min_margin: float = 1.2,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        seen_tokens: list[int] | None = None,
        rng: np.random.Generator | None = None,
        preset_draft: list[int] | None = None,
    ) -> tuple[list[int], int] | None:
        """Wave 36B + 67A + Q7.1: Fused 1-epoch SMART 2-Branch DDTree / Stacked N-gram + Native MTP + Exact 0-TV Leviathan!"""
        use_dfly2 = self.dfly2_enabled and not self.mtp_enabled
        if (not self.mtp_enabled and not use_dfly2) or k <= 0:
            return None
        if rng is None:
            rng = np.random.default_rng()
        k_c = min(int(k), 7)
        use_tree = (
            self.tree_enabled
            and self.tree_kb > 0
            and not use_dfly2
            and temperature >= 0.5
            and hasattr(self.lib, "q4_engine_mtp_spec_verify_tree")
            and hasattr(self.lib, "q4_engine_spec_commit_tree")
        )
        np_len = 0
        if use_tree:
            ka = min(k_c, 6)
            kb = min(self.tree_kb, 2, max(0, 7 - ka))
            tok_arr = np.empty(8, dtype=np.int64)
            par_arr = np.empty(8, dtype=np.int32)
            d_fork_c = ctypes.c_int32(-1)
            n_a_c = ctypes.c_int32(0)
            n_b_c = ctypes.c_int32(0)
            logits_all = self._get_spec_logits_buf(8)
            ams = np.empty(8, dtype=np.int32)
            pre_ptr = 0
            if preset_draft:
                pre_arr = np.asarray(preset_draft[:ka], dtype=np.int64)
                np_len = int(pre_arr.size)
                pre_ptr = pre_arr.ctypes.data
            m_tot = int(self.lib.q4_engine_mtp_spec_verify_tree(
                self.eng, int(slot_id), int(last_tok),
                ka, kb, ctypes.c_float(float(min_margin)),
                ctypes.c_float(float(self.tree_min_p2)), ctypes.c_float(float(temperature)),
                pre_ptr, np_len,
                tok_arr.ctypes.data, par_arr.ctypes.data,
                ctypes.byref(d_fork_c), ctypes.byref(n_a_c), ctypes.byref(n_b_c),
                logits_all.ctypes.data, ams.ctypes.data,
            ))
            if m_tot < 0:
                raise RuntimeError(f"q4_engine_mtp_spec_verify_tree failed rc={m_tot}")
            if m_tot <= 1:
                return None
            n_a = int(n_a_c.value)
            n_b = int(n_b_c.value)
            d_fork = int(d_fork_c.value)
            nd = n_a + n_b
            draft_a = [int(tok_arr[1 + i]) for i in range(n_a)]
            draft_b = [int(tok_arr[1 + n_a + i]) for i in range(n_b)]
            if n_b > 0:
                self.tree_forks += 1
                emitted, path, acc, hit_b, extra_b = self._verify_tree_rows(
                    logits_all, draft_a, draft_b, d_fork,
                    temperature, top_p, top_k, repetition_penalty, seen_tokens, rng,
                )
                if hit_b:
                    self.tree_branch_b_hits += 1
                    self.tree_branch_b_extra_toks += extra_b
                path_arr = np.asarray(path, dtype=np.int32)
                rc2 = self.lib.q4_engine_spec_commit_tree(self.eng, slot_id, path_arr.ctypes.data, len(path))
                if rc2 != 0:
                    raise RuntimeError(f"q4_engine_spec_commit_tree failed rc={rc2}")
                if 0 <= slot_id < Q4_MAX_SLOTS:
                    self._slot_tokens[slot_id].append(int(last_tok))
                    if len(emitted) > 1:
                        self._slot_tokens[slot_id].extend(emitted[:-1])
                    self._slot_last_am[slot_id] = int(ams[path[-1]])
                    self._slot_last_lg[slot_id] = None
            else:
                acc, bonus = self._verify_draft_rows(
                    logits_all, 0, draft_a, temperature, top_p, top_k, repetition_penalty, seen_tokens, rng
                )
                n_commit = acc + 1
                rc2 = self.lib.q4_engine_spec_commit(self.eng, slot_id, n_commit)
                if rc2 != 0:
                    raise RuntimeError(f"q4_engine_spec_commit failed rc={rc2}")
                emitted = list(draft_a[:acc]) + [bonus]
                if 0 <= slot_id < Q4_MAX_SLOTS:
                    self._slot_tokens[slot_id].append(int(last_tok))
                    if acc > 0:
                        self._slot_tokens[slot_id].extend(draft_a[:acc])
                    self._slot_last_am[slot_id] = int(ams[acc])
                    self._slot_last_lg[slot_id] = None
        else:
            draft_arr = np.empty(k_c, dtype=np.int64)
            logits_all = self._get_spec_logits_buf(k_c + 1)
            ams = np.empty(k_c + 1, dtype=np.int32)
            if use_dfly2:
                df_mm = max(float(min_margin), 1.5)
                nd = int(self.lib.q4_engine_dfly2_spec_verify(
                    self.eng, int(slot_id), int(last_tok), k_c, ctypes.c_float(df_mm),
                    draft_arr.ctypes.data, logits_all.ctypes.data, ams.ctypes.data,
                ))
            elif preset_draft:
                pre_arr = np.asarray(preset_draft[:k_c], dtype=np.int64)
                np_len = int(pre_arr.size)
                nd = int(self.lib.q4_engine_mtp_spec_verify_ex(
                    self.eng, int(slot_id), int(last_tok), k_c, ctypes.c_float(float(min_margin)),
                    pre_arr.ctypes.data, np_len,
                    draft_arr.ctypes.data, logits_all.ctypes.data, ams.ctypes.data,
                ))
            else:
                nd = int(self.lib.q4_engine_mtp_spec_verify(
                    self.eng, int(slot_id), int(last_tok), k_c, ctypes.c_float(float(min_margin)),
                    draft_arr.ctypes.data, logits_all.ctypes.data, ams.ctypes.data,
                ))
            if nd < 0:
                raise RuntimeError(f"q4_engine_mtp_spec_verify failed rc={nd}")
            if nd == 0:
                return None
            draft_tokens = [int(draft_arr[i]) for i in range(nd)]
            acc, bonus = self._verify_draft_rows(
                logits_all, 0, draft_tokens, temperature, top_p, top_k, repetition_penalty, seen_tokens, rng
            )
            n_commit = acc + 1
            rc2 = self.lib.q4_engine_spec_commit(self.eng, slot_id, n_commit)
            if rc2 != 0:
                raise RuntimeError(f"q4_engine_spec_commit failed rc={rc2}")
            emitted = list(draft_tokens[:acc]) + [bonus]
            if 0 <= slot_id < Q4_MAX_SLOTS:
                self._slot_tokens[slot_id].append(int(last_tok))
                if acc > 0:
                    self._slot_tokens[slot_id].extend(draft_tokens[:acc])
                self._slot_last_am[slot_id] = int(ams[acc])
                self._slot_last_lg[slot_id] = None
        self.spec_attempts += 1
        self.spec_drafted += nd
        self.spec_accepted += acc
        if np_len > 0:
            ng_dr = min(nd, np_len)
            ng_ac = min(acc, ng_dr)
            self.ngram_attempts += 1
            self.ngram_drafted += ng_dr
            self.ngram_accepted += ng_ac
            if nd > ng_dr:
                self.mtp_attempts += 1
                self.mtp_drafted += nd - ng_dr
                self.mtp_accepted += max(0, acc - ng_dr)
        else:
            self.mtp_attempts += 1
            self.mtp_drafted += nd
            self.mtp_accepted += acc
        return emitted, acc

    def spec_step_multi_batch(
        self,
        slot_ids: list[int],
        last_toks: list[int],
        preset_drafts: list[int] | list[list[int]],
        need_logits_flags: list[bool],
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_ks: list[int] | None = None,
        repetition_penalties: list[float] | None = None,
        seen_lists: list[list[int]] | None = None,
        rngs: list[np.random.Generator] | None = None,
        k_per_slot: int = 1,
        min_margin: float = 0.0,
        max_k_per_slot: list[int] | None = None,
    ) -> tuple[list[list[int]], list[int]] | None:
        """Concurrent Multi-Slot Speculative Decoding with Per-Slot Ragged M<=12 Water-Filling!
        Supports B = 2..4 with asymmetric per-slot draft depth K_s (sum(1 + K_s) <= 12) allocated by
        highest marginal survival probability, for both greedy and exact lossless Leviathan rejection sampling.
        """
        B = len(slot_ids)
        K = int(k_per_slot)
        if B < 2 or B > Q4_MAX_SLOTS or K < 1 or K > 10:
            return None
        if len(preset_drafts) == B and isinstance(preset_drafts[0], (list, tuple)):
            flat_presets: list[int] = []
            for row in preset_drafts:
                if len(row) != K:
                    return None
                flat_presets.extend(int(x) for x in row)
        else:
            if len(preset_drafts) != B * K:
                return None
            flat_presets = [int(x) for x in preset_drafts]  # type: ignore[arg-type]

        if max_k_per_slot is not None:
            mk_list = [max(0, min(K, int(x))) for x in max_k_per_slot]
            if len(mk_list) != B:
                return None
        else:
            mk_list = [K] * B

        caller_step = K + 1
        s_arr = np.ascontiguousarray(slot_ids, dtype=np.int32)
        lt_arr = np.ascontiguousarray(last_toks, dtype=np.int64)
        dr_arr = np.ascontiguousarray(flat_presets, dtype=np.int64)
        mk_arr = np.ascontiguousarray(mk_list, dtype=np.int32)
        ams = np.empty(Q4_MAX_VERIFY_M, dtype=np.int32)
        used_mtp = np.zeros(B, dtype=np.int32)
        eff_ks = np.zeros(B, dtype=np.int32)
        any_lg = any(need_logits_flags)

        def _record_stats(s: int, eff_k: int, acc: int) -> None:
            self.spec_attempts += 1
            self.spec_drafted += eff_k
            self.spec_accepted += acc
            mtp_dr = 0
            mtp_ac = 0
            ng_dr = 0
            ng_ac = 0
            for j in range(eff_k):
                if flat_presets[s * K + j] < 0:
                    mtp_dr += 1
                    if j < acc:
                        mtp_ac += 1
                else:
                    ng_dr += 1
                    if j < acc:
                        ng_ac += 1
            if mtp_dr > 0:
                self.mtp_attempts += 1
                self.mtp_drafted += mtp_dr
                self.mtp_accepted += mtp_ac
            if ng_dr > 0:
                self.ngram_attempts += 1
                self.ngram_drafted += ng_dr
                self.ngram_accepted += ng_ac

        if not any_lg:
            ncs = np.empty(B, dtype=np.int32)
            emitted_flat = np.empty(B * caller_step, dtype=np.int64)
            rc = int(self.lib.q4_engine_mspec_draft_verify_ragged(
                self.eng, s_arr.ctypes.data, lt_arr.ctypes.data, dr_arr.ctypes.data,
                B, K, mk_arr.ctypes.data, ctypes.c_float(float(min_margin)),
                0, ams.ctypes.data, used_mtp.ctypes.data,
                1, ncs.ctypes.data, emitted_flat.ctypes.data, eff_ks.ctypes.data,
            ))
            if rc in (-4, -5):
                return None
            if rc != 0:
                raise RuntimeError(f"q4_engine_mspec_draft_verify_ragged(greedy) failed rc={rc}")
            emitted_out: list[list[int]] = []
            acc_out: list[int] = []
            for s in range(B):
                sid = int(slot_ids[s])
                nc = int(ncs[s])
                acc = nc - 1
                ek = int(eff_ks[s])
                em = [int(emitted_flat[s * caller_step + j]) for j in range(nc)]
                emitted_out.append(em)
                acc_out.append(acc)
                if 0 <= sid < Q4_MAX_SLOTS:
                    self._slot_tokens[sid].append(int(last_toks[s]))
                    for j in range(acc):
                        self._slot_tokens[sid].append(int(dr_arr[s * K + j]))
                    self._slot_last_am[sid] = em[-1]
                    self._slot_last_lg[sid] = None
                _record_stats(s, ek, acc)
            return emitted_out, acc_out

        # Mixed or all-sampled batch: exact lossless Leviathan rejection sampling per request!
        logits_all = self._get_spec_logits_buf(Q4_MAX_VERIFY_M)
        rc = int(self.lib.q4_engine_mspec_draft_verify_ragged(
            self.eng, s_arr.ctypes.data, lt_arr.ctypes.data, dr_arr.ctypes.data,
            B, K, mk_arr.ctypes.data, ctypes.c_float(float(min_margin)),
            logits_all.ctypes.data, ams.ctypes.data, used_mtp.ctypes.data,
            0, 0, 0, eff_ks.ctypes.data,
        ))
        if rc in (-4, -5):
            return None
        if rc != 0:
            raise RuntimeError(f"q4_engine_mspec_draft_verify_ragged(sampled) failed rc={rc}")

        emitted_out = []
        acc_out = []
        ncs_list: list[int] = []
        slot_offs: list[int] = []
        off = 0
        for s in range(B):
            ek = int(eff_ks[s])
            slot_offs.append(off)
            slot_drafts = [int(dr_arr[s * K + j]) for j in range(ek)]
            if not need_logits_flags[s]:
                acc = 0
                while acc < ek and int(ams[off + acc]) == slot_drafts[acc]:
                    acc += 1
                em = slot_drafts[:acc] + [int(ams[off + acc])]
            else:
                temp = temperatures[s] if temperatures is not None else 0.7
                tp = top_ps[s] if top_ps is not None else 0.95
                tk = top_ks[s] if top_ks is not None else 20
                rep = repetition_penalties[s] if repetition_penalties is not None else 1.0
                seen = seen_lists[s] if seen_lists is not None else None
                rng = rngs[s] if (rngs is not None and rngs[s] is not None) else np.random.default_rng()
                acc, bonus = self._verify_draft_rows(
                    logits_all, off, slot_drafts, temp, tp, tk, rep, seen, rng
                )
                em = slot_drafts[:acc] + [bonus]
            ncs_list.append(acc + 1)
            emitted_out.append(em)
            acc_out.append(acc)
            off += ek + 1

        ncs_arr = np.ascontiguousarray(ncs_list, dtype=np.int32)
        rc2 = int(self.lib.q4_engine_spec_commit_multi(self.eng, s_arr.ctypes.data, ncs_arr.ctypes.data, B))
        if rc2 != 0:
            raise RuntimeError(f"q4_engine_spec_commit_multi failed rc={rc2}")

        for s in range(B):
            sid = int(slot_ids[s])
            acc = acc_out[s]
            ek = int(eff_ks[s])
            if 0 <= sid < Q4_MAX_SLOTS:
                self._slot_tokens[sid].append(int(last_toks[s]))
                for j in range(acc):
                    self._slot_tokens[sid].append(int(dr_arr[s * K + j]))
                self._slot_last_am[sid] = int(ams[slot_offs[s] + acc])
                self._slot_last_lg[sid] = None
            _record_stats(s, ek, acc)
        return emitted_out, acc_out

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        slot_id: int = 0,
        use_spec: bool = True,
        mtp_k: int = 3,
        mtp_min_margin: float = 1.2,
    ) -> Iterator[dict[str, Any]]:
        self.reset(slot_id)
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        need_logits = (temperature > 1e-6) or (repetition_penalty != 1.0)
        t_pf0 = time.perf_counter()
        argmax, logits = self.forward(prompt_ids, slot_id=slot_id, return_logits=need_logits)
        pf_s = time.perf_counter() - t_pf0

        seen = list(prompt_ids)
        use_mtp_cfg = self.mtp_enabled and mtp_k > 0
        ngram_idx = make_suffix_drafter(seen, min_n=4 if use_mtp_cfg else 3) if use_spec else None
        tok = sample_token(logits, temperature, top_p, top_k, repetition_penalty, seen, rng) if need_logits else argmax
        t_dec0 = time.perf_counter()
        emitted = 0

        if tok in self.protocol.stop_ids or emitted >= max_tokens:
            return
        emitted += 1
        seen.append(tok)
        yield {
            "token_id": tok,
            "prefill_s": pf_s,
            "decode_s": time.perf_counter() - t_dec0,
            "emitted": emitted,
        }

        while emitted < max_tokens:
            rem = min(max_tokens - emitted, self.max_seq - 1 - len(seen))
            if rem <= 0:
                break
            out_toks: list[int] | None = None
            if use_spec and rem >= 2:
                use_mtp = self.mtp_enabled and mtp_k > 0
                ngram_d: list[int] = []
                if ngram_idx is not None and rem >= 3:
                    ngram_d = ngram_idx.draft(
                        seen, stop_ids=self.protocol.stop_ids, max_draft=min(Q4_MAX_VERIFY_M - 1, rem - 1),
                        min_n=4 if use_mtp else 3,
                    )
                if len(ngram_d) >= (3 if use_mtp else 1):
                    if need_logits:
                        out_toks, _acc = self.spec_step_sampled(
                            slot_id, tok, ngram_d,
                            temperature=temperature, top_p=top_p, top_k=top_k,
                            repetition_penalty=repetition_penalty, seen_tokens=seen, rng=rng,
                            source="ngram",
                        )
                    else:
                        out_toks, _acc = self.spec_step_greedy(slot_id, tok, ngram_d, source="ngram")
                elif use_mtp:
                    k_use = min(mtp_k, rem - 1)
                    if need_logits:
                        res = self.mtp_spec_step_sampled(
                            slot_id, tok, k=k_use, min_margin=mtp_min_margin,
                            temperature=temperature, top_p=top_p, top_k=top_k,
                            repetition_penalty=repetition_penalty, seen_tokens=seen, rng=rng,
                        )
                    else:
                        res = self.mtp_spec_step_greedy(slot_id, tok, k=k_use, min_margin=mtp_min_margin)
                    if res is not None:
                        out_toks, _acc = res
                elif ngram_d:
                    if need_logits:
                        out_toks, _acc = self.spec_step_sampled(
                            slot_id, tok, ngram_d,
                            temperature=temperature, top_p=top_p, top_k=top_k,
                            repetition_penalty=repetition_penalty, seen_tokens=seen, rng=rng,
                            source="ngram",
                        )
                    else:
                        out_toks, _acc = self.spec_step_greedy(slot_id, tok, ngram_d, source="ngram")
            if out_toks is not None:
                for nxt in out_toks:
                    if nxt in self.protocol.stop_ids:
                        return
                    emitted += 1
                    seen.append(nxt)
                    tok = nxt
                    yield {
                        "token_id": tok,
                        "prefill_s": pf_s,
                        "decode_s": time.perf_counter() - t_dec0,
                        "emitted": emitted,
                    }
                    if emitted >= max_tokens:
                        return
            else:
                argmax, logits = self.forward([tok], slot_id=slot_id, return_logits=need_logits, reuse_buf=True)
                tok = sample_token(logits, temperature, top_p, top_k, repetition_penalty, seen, rng) if need_logits else argmax
                if tok in self.protocol.stop_ids:
                    return
                emitted += 1
                seen.append(tok)
                yield {
                    "token_id": tok,
                    "prefill_s": pf_s,
                    "decode_s": time.perf_counter() - t_dec0,
                    "emitted": emitted,
                }

    def get_stats(self) -> dict[str, Any]:
        ple18 = np.zeros(18, dtype=np.uint64)
        eng4 = np.zeros(4, dtype=np.uint64)
        ple_s = ctypes.c_double(0.0)
        self.lib.q4_engine_get_stats(self.eng, ple18.ctypes.data, eng4.ctypes.data, ctypes.byref(ple_s))
        lookups = int(ple18[5])
        hits = int(ple18[6])
        return {
            "npu_dispatches": int(eng4[0]),
            "total_prefill_tokens": int(eng4[1]),
            "total_decode_tokens": int(eng4[2]),
            "slot0_seq_len": int(eng4[3]),
            "ple_time_s": round(float(ple_s.value), 4),
            "ple_cache_budget_mb": round(int(ple18[0]) / (1024**2), 1),
            "ple_cache_cap_rows": int(ple18[1]),
            "ple_cache_used_rows": int(ple18[2]),
            "ple_cache_arena_mb": round(int(ple18[3]) / (1024**2), 1),
            "ple_calls": int(ple18[4]),
            "ple_lookups": lookups,
            "ple_hits": hits,
            "ple_misses": int(ple18[7]),
            "ple_evictions": int(ple18[8]),
            "ple_hit_rate": round(hits / lookups, 4) if lookups > 0 else 0.0,
            "ple_ssd_runs": int(ple18[9]),
            "ple_ssd_mb_read": round(int(ple18[10]) / (1024**2), 2),
            "prefix_cache_entries": len(self._prefix_cache),
            "prefix_cache_mb": round(self._prefix_cache_bytes / (1024**2), 1),
            "prefix_cache_budget_mb": round(self.prefix_cache_max_bytes / (1024**2), 1),
            "prefix_hits": self.prefix_hits,
            "hot_slot_hits": self.hot_slot_hits,
            "prefix_misses": self.prefix_misses,
            "prefix_saved_tokens": self.prefix_saved_tokens,
            "prefix_evictions": self.prefix_evictions,
            "prefix_hit_rate": round(
                (self.prefix_hits + self.hot_slot_hits)
                / max(1, self.prefix_hits + self.hot_slot_hits + self.prefix_misses),
                4,
            ),
            "spec_attempts": self.spec_attempts,
            "spec_drafted": self.spec_drafted,
            "spec_accepted": self.spec_accepted,
            "spec_accept_rate": round(self.spec_accepted / max(1, self.spec_drafted), 4),
            "ngram_attempts": self.ngram_attempts,
            "ngram_drafted": self.ngram_drafted,
            "ngram_accepted": self.ngram_accepted,
            "ngram_accept_rate": round(self.ngram_accepted / max(1, self.ngram_drafted), 4),
            "mtp_loaded": self.mtp_loaded,
            "mtp_enabled": self.mtp_enabled,
            "mtp_attempts": self.mtp_attempts,
            "mtp_drafted": self.mtp_drafted,
            "mtp_accepted": self.mtp_accepted,
            "mtp_accept_rate": round(self.mtp_accepted / max(1, self.mtp_drafted), 4),
        }

    def close(self) -> None:
        for _, entry in self._prefix_cache.items():
            self.lib.q4_snapshot_free(ctypes.c_void_p(entry[0]))
        self._prefix_cache.clear()
        self._prefix_cache_bytes = 0
        if getattr(self, "eng", None):
            self.lib.q4_engine_destroy(self.eng)
            self.eng = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.join(os.environ.get("HTR_MODELS_DIR", "models"), "Qwen4-35B-A3B-HTR-SO4"))
    ap.add_argument("--repo-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--prompt", default="Explain what an AMD XDNA2 NPU is in two crisp sentences.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ple-cache-mb", type=int, default=2048, help="Hot-row LRU cache for SSD PLE (MiB, 0 disables; ignored for --ple-storage ram)")
    ap.add_argument("--ple-storage", choices=["ssd", "ram"], default="ssd", help="Keep PLE on NVMe SSD (default) or load into UMA RAM")
    ap.add_argument("--ple-format", choices=["auto", "lm4", "fp8g", "bf16"], default="auto", help="PLE table format (auto prefers 4-bit lm4)")
    ap.add_argument("--moe-dec-mode", type=int, default=0)
    ap.add_argument("--lm-mode", type=int, default=1)
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args()

    model = Qwen4NpuModel(
        args.model_dir,
        repo_root=args.repo_root,
        ple_cache_bytes=args.ple_cache_mb * 1024 * 1024,
        ple_storage=args.ple_storage,
        ple_format=args.ple_format,
        moe_dec_mode=args.moe_dec_mode,
        lm_mode=args.lm_mode,
    )
    _, ids = model.protocol.render_prompt([{"role": "user", "content": args.prompt}], enable_thinking=args.enable_thinking)
    print(f"Prompt tokens: {len(ids)}", flush=True)
    out_ids = []
    pf_s = 0.0
    t_d0 = None
    for ev in model.generate_stream(ids, max_tokens=args.max_tokens, temperature=args.temperature):
        if t_d0 is None:
            pf_s = ev["prefill_s"]
            t_d0 = time.perf_counter()
        out_ids.append(ev["token_id"])
    dec_s = (time.perf_counter() - t_d0) if t_d0 else 0.0
    text = model.protocol.decode(out_ids)
    print("\n=== OUTPUT ===")
    print(text)
    print("\n=== BENCHMARK & PLE STATS ===")
    pf_tps = len(ids) / max(pf_s, 1e-6)
    dec_tps = max(0, len(out_ids) - 1) / max(dec_s, 1e-6) if len(out_ids) > 1 else 0.0
    print(f"Prefill: {len(ids)} toks in {pf_s*1e3:.1f} ms ({pf_tps:.1f} tok/s)")
    print(f"Decode:  {len(out_ids)} toks in {dec_s:.2f} s ({dec_tps:.2f} tok/s)")
    print(json.dumps(model.get_stats(), indent=2))
    model.close()


if __name__ == "__main__":
    main()
