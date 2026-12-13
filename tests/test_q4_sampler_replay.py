"""Qwen4 X2a Host Sampler Replay Parity & Microbenchmark Test."""
import ctypes
import sys
import time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import qwen4_runner as R
from qwen4_server import _GenRequest


def _ref_logits_to_dist(logits, temperature, top_p, top_k, repetition_penalty, seen_tokens):
    """Exact pre-X2a reference implementation (always copies, full argsort on top_k<=0)."""
    use_fast_c = (
        R._FAST_TOPK_FN is not None
        and logits.dtype == np.float32
        and logits.flags.c_contiguous
        and (temperature <= 1e-6 or (0 < top_k <= 256))
    )
    if use_fast_c:
        if repetition_penalty != 1.0 and seen_tokens:
            seen_arr = np.ascontiguousarray(seen_tokens, dtype=np.int64)
            seen_ptr = seen_arr.ctypes.data
            n_seen = int(seen_arr.size)
        else:
            seen_ptr = 0
            n_seen = 0
        n_out = int(R._FAST_TOPK_FN(
            logits.ctypes.data, int(logits.size),
            ctypes.c_float(float(temperature)), ctypes.c_float(float(top_p)), int(top_k),
            ctypes.c_float(float(repetition_penalty)), seen_ptr, n_seen,
            R._FAST_TOPK_IDX.ctypes.data, R._FAST_TOPK_PROBS.ctypes.data,
        ))
        if n_out > 0:
            return R._FAST_TOPK_IDX[:n_out].astype(np.int64, copy=True), R._FAST_TOPK_PROBS[:n_out].copy()
    lg = logits.astype(np.float64, copy=True)
    if repetition_penalty != 1.0 and seen_tokens:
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
        m_lg = float(np.max(lg))
        probs = np.exp(lg - m_lg)
        s_p = float(probs.sum())
        probs /= (s_p if s_p > 0.0 else 1.0)
        if 0.0 < top_p < 1.0:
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


def _ref_verify_draft_rows(logits_all, row_offset, draft_tokens, temperature, top_p, top_k, repetition_penalty, seen_tokens, rng):
    K = len(draft_tokens)
    cur_seen = list(seen_tokens) if (repetition_penalty != 1.0 and seen_tokens is not None) else None
    acc = 0
    bonus = -1
    for j in range(K):
        idx, probs = _ref_logits_to_dist(
            logits_all[row_offset + j], temperature, top_p, top_k, repetition_penalty, cur_seen
        )
        d = draft_tokens[j]
        hit = np.where(idx == d)[0]
        p_d = float(probs[hit[0]]) if hit.size > 0 else 0.0
        if float(rng.random()) < p_d:
            acc += 1
            if cur_seen is not None:
                cur_seen.append(d)
        else:
            res_p = probs.copy()
            if hit.size > 0:
                res_p[hit[0]] = 0.0
            s = float(res_p.sum())
            if s > 1e-12:
                res_p /= s
                bonus = int(rng.choice(idx, p=res_p))
            else:
                bonus = int(idx[0])
            break
    if bonus < 0:
        idx, probs = _ref_logits_to_dist(
            logits_all[row_offset + K], temperature, top_p, top_k, repetition_penalty, cur_seen
        )
        bonus = int(idx[0]) if len(idx) == 1 else int(rng.choice(idx, p=probs))
    return acc, bonus


class _DummyModel:
    _seen_buf = None
    _verify_draft_rows = R.Qwen4NpuModel._verify_draft_rows


def main():
    L = ctypes.CDLL(str(REPO / "libqwen4_so4.so"))
    R.bind_fast_sampler(L)

    V = R.Q4_VOCAB
    data_rng = np.random.default_rng(20261213)
    dummy = _DummyModel()

    # Build diverse synthetic logits rows: peaked LLM-like, diffuse, single-dominant, long-tail
    rows = np.empty((6, V), dtype=np.float32)
    for r in range(4):
        rows[r] = data_rng.normal(-4.0, 2.0, size=V).astype(np.float32)
        hot = data_rng.integers(0, V, size=12)
        rows[r, hot] += np.linspace(18.0, 12.0, 12, dtype=np.float32)
    # Row 4: single overwhelming peak (p_0 ~ 1.0 -> single survivor after top_p=0.95)
    rows[4] = -20.0
    rows[4, 7777] = 30.0
    # Row 5: wide long tail (top_p=0.95 exceeds 256 tokens -> exercises full-vocab fallback)
    rows[5] = data_rng.normal(0.0, 2.5, size=V).astype(np.float32)

    seen_4096 = list(int(x) for x in data_rng.integers(0, V, size=4096))
    seen_arr = np.ascontiguousarray(seen_4096, dtype=np.int64)

    # Check _GenRequest.seen_for_sampler() incremental sync
    req = _GenRequest(
        req_id="t1", prompt_ids=seen_4096[:100], max_tokens=64, temperature=0.8,
        top_p=0.95, top_k=20, repetition_penalty=1.05, stop_seqs=[],
        rng=np.random.default_rng(1), loop=None, queue=None, seen_ids=list(seen_4096[:100]),
    )
    v0 = req.seen_for_sampler()
    assert isinstance(v0, np.ndarray) and v0.dtype == np.int64 and len(v0) == 100
    assert np.array_equal(v0, np.asarray(req.seen_ids, dtype=np.int64))
    req.seen_ids.extend([123, 456, 789])
    v1 = req.seen_for_sampler()
    assert len(v1) == 103 and np.array_equal(v1, np.asarray(req.seen_ids, dtype=np.int64))
    # Force reallocation growth
    req.seen_ids.extend(seen_4096[100:])
    v2 = req.seen_for_sampler()
    assert len(v2) == len(req.seen_ids) and np.array_equal(v2, np.asarray(req.seen_ids, dtype=np.int64))

    # 1) Exact parity sweep across configs & seeds
    configs = [
        ("k20_rep1", 1.0, 0.95, 20, 1.0, seen_4096),
        ("k20_rep105_list", 1.0, 0.95, 20, 1.05, seen_4096),
        ("k20_rep105_arr", 1.0, 0.95, 20, 1.05, seen_arr),
        ("k20_rep105_empty", 1.0, 0.95, 20, 1.05, []),
        ("k256_rep105", 0.8, 0.90, 256, 1.05, seen_arr),
        ("k1_greedy_like", 0.7, 0.95, 1, 1.05, seen_arr),
        ("t0_rep105", 0.0, 0.95, 20, 1.05, seen_arr),
        ("k0_peaked_tp95", 1.0, 0.95, 0, 1.0, seen_4096),
        ("k0_peaked_rep105", 1.0, 0.95, 0, 1.05, seen_arr),
        ("k0_tp10", 1.0, 1.0, 0, 1.0, seen_4096),
    ]

    top_toks = [int(np.argmax(rows[r])) for r in range(3)]
    draft_cases = [
        top_toks,                      # high accept (often accept-all or reject-last)
        [top_toks[0], 42, top_toks[2]], # reject middle
        [42, top_toks[1], top_toks[2]], # reject first
    ]

    total_checks = 0
    for name, temp, tp, tk, rep, sn in configs:
        for di, drafts in enumerate(draft_cases):
            n_seeds = 8 if tk == 0 else 40
            for sd in range(n_seeds):
                rng_ref = np.random.default_rng(1000 + sd * 17 + di)
                rng_opt = np.random.default_rng(1000 + sd * 17 + di)
                a_ref = _ref_verify_draft_rows(rows, 0, drafts, temp, tp, tk, rep, sn, rng_ref)
                a_opt = dummy._verify_draft_rows(rows, 0, drafts, temp, tp, tk, rep, sn, rng_opt)
                assert a_ref == a_opt, f"MISMATCH {name} case={di} seed={sd}: ref={a_ref} opt={a_opt}"
                assert rng_ref.bit_generator.state == rng_opt.bit_generator.state, (
                    f"RNG state mismatch {name} case={di} seed={sd}"
                )
                total_checks += 1

    # Single-survivor row 4 & long-tail row 5 parity (top_k=0, top_p=0.95)
    for row_i in (4, 5):
        for tk in (20, 0):
            for sd in range(10):
                r1 = np.random.default_rng(500 + sd)
                r2 = np.random.default_rng(500 + sd)
                idx_r, p_r = _ref_logits_to_dist(rows[row_i], 1.0, 0.95, tk, 1.0, None)
                t_ref = int(idx_r[0]) if len(idx_r) == 1 else int(r1.choice(idx_r, p=p_r))
                t_opt = R.sample_token(rows[row_i], 1.0, 0.95, tk, 1.0, None, r2)
                assert t_ref == t_opt, f"Row {row_i} tk={tk} seed={sd}: ref={t_ref} opt={t_opt}"
                assert r1.bit_generator.state == r2.bit_generator.state
                total_checks += 1

    print(f"PARITY PASS: {total_checks}/{total_checks} exact token + RNG-state matches!")

    # 2) Speedup microbenchmark
    def measure(label, fn, iters=300):
        for _ in range(10):
            fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1e6 / iters

    print("\n=== X2a Microbenchmark (4096-token seen history) ===")
    # B=1 K=3 verify (rep=1.0, k=20)
    rng_m1 = np.random.default_rng(7)
    rng_m2 = np.random.default_rng(7)
    t_ref = measure("ref", lambda: _ref_verify_draft_rows(rows, 0, top_toks, 1.0, 0.95, 20, 1.0, seen_4096, rng_m1))
    t_opt = measure("opt", lambda: dummy._verify_draft_rows(rows, 0, top_toks, 1.0, 0.95, 20, 1.0, seen_4096, rng_m2))
    print(f"  B=1 K=3 k=20 rep=1.00         : {t_ref:7.1f} -> {t_opt:7.1f} us/step ({t_ref/t_opt:.2f}x)")

    # B=1 K=3 verify (rep=1.05, list vs server int64 view)
    t_ref = measure("ref", lambda: _ref_verify_draft_rows(rows, 0, top_toks, 1.0, 0.95, 20, 1.05, seen_4096, rng_m1))
    t_opt_list = measure("opt_list", lambda: dummy._verify_draft_rows(rows, 0, top_toks, 1.0, 0.95, 20, 1.05, seen_4096, rng_m2))
    t_opt_arr = measure("opt_arr", lambda: dummy._verify_draft_rows(rows, 0, top_toks, 1.0, 0.95, 20, 1.05, seen_arr, rng_m2))
    print(f"  B=1 K=3 k=20 rep=1.05 (list)  : {t_ref:7.1f} -> {t_opt_list:7.1f} us/step ({t_ref/t_opt_list:.2f}x)")
    print(f"  B=1 K=3 k=20 rep=1.05 (srv_np): {t_ref:7.1f} -> {t_opt_arr:7.1f} us/step ({t_ref/t_opt_arr:.2f}x)")

    # B=4 M=12 verify (rep=1.05, 4 slots x K=2)
    def run_b4_ref():
        for _ in range(4):
            _ref_verify_draft_rows(rows, 0, top_toks[:2], 1.0, 0.95, 20, 1.05, seen_4096, rng_m1)
    def run_b4_opt():
        for _ in range(4):
            dummy._verify_draft_rows(rows, 0, top_toks[:2], 1.0, 0.95, 20, 1.05, seen_arr, rng_m2)
    t_ref = measure("b4_ref", run_b4_ref, 200)
    t_opt = measure("b4_opt", run_b4_opt, 200)
    print(f"  B=4 M=12 k=20 rep=1.05        : {t_ref:7.1f} -> {t_opt:7.1f} us/step ({t_ref/t_opt:.2f}x)")

    # Peaked LLM logits with top_k=0, top_p=0.95 (exact two-stage probe!)
    t_ref = measure("k0_ref", lambda: _ref_logits_to_dist(rows[0], 1.0, 0.95, 0, 1.0, None), 30)
    t_opt = measure("k0_opt", lambda: R._logits_to_dist(rows[0], 1.0, 0.95, 0, 1.0, None, copy=False), 30)
    print(f"  top_k=0 top_p=0.95 peaked row : {t_ref:7.1f} -> {t_opt:7.1f} us/row  ({t_ref/t_opt:.2f}x)")


    # 3) Q9.0 AVX-512 full-vocab dense (top_k=0, top_p=1.0) precision, rep_pen, and speedup checks
    print("\n=== Q9.0 Dense Full-Vocab Sampler (top_k=0, top_p=1.0) ===")
    worst_p_diff = 0.0
    for temp in (0.7, 1.0):
        for rep_p in (1.0, 1.15):
            sn_list = seen_4096 if rep_p != 1.0 else None
            sn_use = seen_arr if rep_p != 1.0 else None
            for row_i in (0, 4, 5):
                idx_r, p_r = _ref_logits_to_dist(rows[row_i], temp, 1.0, 0, rep_p, sn_list)
                focus = int(np.argmax(rows[row_i]))
                sp, ns, _k = R._prep_seen_ptr(rep_p, sn_use)
                rc = int(R._FAST_DENSE_EVAL_FN(
                    rows[row_i].ctypes.data, V, ctypes.c_float(temp), ctypes.c_float(rep_p),
                    sp, ns, focus, R._FAST_DENSE_THR_SUMS.ctypes.data, R._FAST_DENSE_META.ctypes.data,
                ))
                assert rc == 0
                p_c = float(R._FAST_DENSE_META[2]) / float(R._FAST_DENSE_META[1])
                diff = abs(p_c - float(p_r[focus]))
                if diff > worst_p_diff:
                    worst_p_diff = diff
                assert diff < 1e-6, f"Q9.0 p_focus diff too large: {diff}"
                # Check exact draw + RNG parity for sample_token on 8 seeds
                for sd in range(8):
                    r1 = np.random.default_rng(7000 + sd * 13 + row_i)
                    r2 = np.random.default_rng(7000 + sd * 13 + row_i)
                    t_ref = int(r1.choice(idx_r, p=p_r))
                    t_opt = R.sample_token(rows[row_i], temp, 1.0, 0, rep_p, sn_use, r2)
                    assert t_ref == t_opt, f"Q9.0 sample_token mismatch T={temp} rep={rep_p} row={row_i} sd={sd}: {t_ref} vs {t_opt}"
                    assert r1.bit_generator.state == r2.bit_generator.state
    rng_d1 = np.random.default_rng(99)
    rng_d2 = np.random.default_rng(99)
    t_ref_d = measure("dense_ref", lambda: _ref_verify_draft_rows(rows, 0, top_toks, 0.7, 1.0, 0, 1.0, None, rng_d1), 20)
    t_opt_d = measure("dense_opt", lambda: dummy._verify_draft_rows(rows, 0, top_toks, 0.7, 1.0, 0, 1.0, None, rng_d2), 200)
    print(f"  Q9.0 worst |p_focus_c - p_focus_fp64| = {worst_p_diff:.3e} (< 1e-6 PASS)")
    print(f"  B=1 K=3 T=0.7 top_p=1.0 top_k=0: {t_ref_d:7.1f} -> {t_opt_d:7.1f} us/step ({t_ref_d/t_opt_d:.1f}x faster!)")

if __name__ == "__main__":
    main()
