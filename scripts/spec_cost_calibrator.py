#!/usr/bin/env python3
"""
spec_cost_calibrator.py — 50-bin PAV isotonic calibration + exact
cost-optimal marginal stopping rule for dynamic speculative decoding depth (K=1..7).

Shared between:
  - htr-xdna-server (Qwen4-35B-A3B SO4 MTP, LFM3 DSpark) -> loads `spec_cost.json` into C engine
  - HTR-vllm (ERNIE-5.5 DSpark-5, Qwen3.8 MTP-3)         -> loads `spec_cost.json` in Python

Zero quality loss: only controls dynamic draft depth k (verification rejection sampling is unchanged).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import numpy as np


def pav_isotonic_weighted(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators (PAV) non-decreasing weighted isotonic regression on [0, 1]."""
    n = len(y)
    # Blocks: list of [sum_wy, sum_w, start, end]
    blocks: list[list[float | int]] = []
    for i in range(n):
        wi = float(w[i])
        yi = float(y[i])
        if wi <= 0.0:
            continue
        blocks.append([yi * wi, wi, i, i])
        while len(blocks) >= 2:
            b1 = blocks[-2]
            b2 = blocks[-1]
            if (b1[0] / b1[1]) > (b2[0] / b2[1]):
                b1[0] += b2[0]
                b1[1] += b2[1]
                b1[3] = b2[3]
                blocks.pop()
            else:
                break
    out = np.empty(n, dtype=np.float64)
    if not blocks:
        return np.linspace(0.05, 0.98, n, dtype=np.float64)
    # Fill fitted blocks and linearly interpolate any empty bins between blocks
    filled_x, filled_v = [], []
    for sum_wy, sum_w, s, e in blocks:
        v = min(1.0, max(0.0, sum_wy / sum_w))
        for idx in range(int(s), int(e) + 1):
            filled_x.append(idx)
            filled_v.append(v)
    out = np.interp(np.arange(n, dtype=np.float64), np.array(filled_x, dtype=np.float64), np.array(filled_v, dtype=np.float64))
    return np.clip(np.maximum.accumulate(out), 0.0, 1.0)


@dataclass
class SpecCostModel:
    cal_g: np.ndarray   # float32[50] greedy p1 -> acceptance probability
    abar_g: np.ndarray  # float32[8]  greedy conditional step acceptance (index 0 unused/1.0, 1..7)
    cal_s: np.ndarray   # float32[50] sampled p1 -> acceptance probability
    abar_s: np.ndarray  # float32[8]  sampled conditional step acceptance
    t_greedy: float     # verify_time / draft_time (greedy)
    t_sampled: float    # verify_time / draft_time (sampled)

    def should_continue(
        self,
        step_k: int,
        p1: float,
        prev_cum_survival: float,
        prev_exp_tokens: float,
        sampled: bool = False,
        max_k: int = 7,
    ) -> tuple[bool, float, float]:
        """Exact marginal throughput criterion for continuing after drafting token `step_k` (1-based).

        Given that we have already drafted steps 1..step_k (with `p1` at step_k), decide whether
        drafting step `step_k + 1` (or accepting step_k in the loop) improves expected tokens/time.
        Specifically, evaluates adding step `step_k` (1-based) to the current draft chain:
          E_tokens(k) = prev_exp_tokens + S_k
          rate(k)     = E_tokens(k) / (t + k)
          rate(k - 1) = prev_exp_tokens / (t + k - 1)
        Returns (keep_drafting_next, new_cum_survival, new_exp_tokens).
        """
        cal = self.cal_s if sampled else self.cal_g
        abar = self.abar_s if sampled else self.abar_g
        t = self.t_sampled if sampled else self.t_greedy
        b = int(min(49, max(0, int(p1 * 50.0))))
        p_hat = float(cal[b])
        if step_k >= 1 and step_k < len(abar) and abar[1] > 1e-6:
            # Mild conditional step-decay adjustment normalized at step 1
            p_hat = min(1.0, max(0.0, p_hat * float(abar[step_k]) / float(abar[1])))
        cum_s = prev_cum_survival * p_hat
        exp_tok = prev_exp_tokens + cum_s
        if step_k >= max_k:
            return False, cum_s, exp_tok
        # Expected marginal gain of drafting one MORE step (step_k + 1) using conditional abar[step_k+1]
        next_step = min(step_k + 1, len(abar) - 1)
        p_next_prior = float(abar[next_step])
        # Continue iff adding step_k+1 with expected survival (cum_s * p_next_prior) improves E_tok / (t + k)
        cur_rate = exp_tok / (t + float(step_k))
        nxt_rate = (exp_tok + cum_s * p_next_prior) / (t + float(step_k + 1))
        return (nxt_rate > cur_rate), cum_s, exp_tok

    def to_dict(self) -> dict:
        return {
            "schema": "htr-spec-cost-v1",
            "t": [round(float(self.t_greedy), 4), round(float(self.t_sampled), 4)],
            "cal_g": [round(float(x), 6) for x in self.cal_g],
            "abar_g": [round(float(x), 6) for x in self.abar_g],
            "cal_s": [round(float(x), 6) for x in self.cal_s],
            "abar_s": [round(float(x), 6) for x in self.abar_s],
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "SpecCostModel":
        d = json.loads(Path(path).read_text())
        return cls(
            cal_g=np.array(d["cal_g"], dtype=np.float32),
            abar_g=np.array(d["abar_g"], dtype=np.float32),
            cal_s=np.array(d["cal_s"], dtype=np.float32),
            abar_s=np.array(d["abar_s"], dtype=np.float32),
            t_greedy=float(d["t"][0]),
            t_sampled=float(d["t"][1]),
        )


def fit_spec_cost(
    greedy_records: Sequence[tuple[int, float, int]],
    sampled_records: Sequence[tuple[int, float, int]],
    t_greedy: float,
    t_sampled: float,
) -> SpecCostModel:
    """Fit 50-bin PAV isotonic calibration curves from (step_1based, draft_p1, accepted_01) traces."""
    def _fit_one(recs: Sequence[tuple[int, float, int]]) -> tuple[np.ndarray, np.ndarray]:
        bin_acc = np.zeros(50, dtype=np.float64)
        bin_cnt = np.zeros(50, dtype=np.float64)
        step_acc = np.zeros(8, dtype=np.float64)
        step_cnt = np.zeros(8, dtype=np.float64)
        for st, p1, acc in recs:
            b = int(min(49, max(0, int(p1 * 50.0))))
            bin_acc[b] += float(acc)
            bin_cnt[b] += 1.0
            if 1 <= st <= 7:
                step_acc[st] += float(acc)
                step_cnt[st] += 1.0
        # Add mild Beta(0.5, 0.5) smoothing on empty bins only via PAV over observed bins
        y = np.divide(bin_acc, np.maximum(bin_cnt, 1.0))
        cal = pav_isotonic_weighted(y, bin_cnt).astype(np.float32)
        abar = np.ones(8, dtype=np.float32)
        abar[0] = 1.0
        last_a = 0.65
        for k in range(1, 8):
            if step_cnt[k] > 0:
                last_a = float(step_acc[k] / step_cnt[k])
            else:
                last_a = max(0.35, last_a * 0.94)
            abar[k] = float(np.clip(last_a, 0.05, 0.99))
        return cal, abar

    cal_g, abar_g = _fit_one(greedy_records)
    if sampled_records:
        cal_s, abar_s = _fit_one(sampled_records)
    else:
        cal_s, abar_s = cal_g.copy(), abar_g.copy()
    return SpecCostModel(
        cal_g=cal_g, abar_g=abar_g,
        cal_s=cal_s, abar_s=abar_s,
        t_greedy=float(t_greedy), t_sampled=float(t_sampled),
    )


def _selftest():
    rng = np.random.default_rng(123)
    recs = []
    for _ in range(4000):
        p1 = float(rng.uniform(0.0, 1.0))
        st = int(rng.integers(1, 6))
        true_p = min(0.99, max(0.02, (p1 ** 0.85) * (0.97 ** (st - 1))))
        acc = 1 if rng.random() < true_p else 0
        recs.append((st, p1, acc))
    m = fit_spec_cost(recs, recs, t_greedy=9.0, t_sampled=9.2)
    assert np.all(np.diff(m.cal_g) >= -1e-7), "cal_g not monotonic!"
    # High confidence step 1 should continue; very low confidence step 1 should stop!
    cont_hi, _, _ = m.should_continue(1, 0.95, 1.0, 1.0, sampled=False, max_k=6)
    cont_lo, _, _ = m.should_continue(1, 0.03, 1.0, 1.0, sampled=False, max_k=6)
    assert cont_hi is True, "Expected continue at p1=0.95!"
    assert cont_lo is False, "Expected stop at p1=0.03!"
    print(f"SPEC_COST_SELFTEST_OK (cal_g[0]={m.cal_g[0]:.3f}, cal_g[25]={m.cal_g[25]:.3f}, cal_g[49]={m.cal_g[49]:.3f}, abar_g[1..5]={np.round(m.abar_g[1:6],3)})")


if __name__ == "__main__":
    _selftest()
