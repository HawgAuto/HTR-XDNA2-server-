"""Tests for Qwen4 X1 transactional snapshot admission + X0 top_k=0 contract fix."""
import ctypes
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "16"
REPO = Path(os.environ["QWEN4_TEST_REPO"])
MODEL_DIR = Path("/home/hawg/xdna-engine/models/Qwen4-35B-A3B-HTR-SO4-v4cal-K5bb")
sys.path.insert(0, str(REPO / "src"))
import qwen4_runner as R

V = 248320

def fp64_ref_probs(logits: np.ndarray, temperature: float, top_p: float, top_k: int) -> np.ndarray:
    x = logits.astype(np.float64) / float(temperature)
    if 0 < top_k < V:
        idx = np.argpartition(x, -top_k)[-top_k:]
        mask = np.zeros(V, dtype=bool)
        mask[idx] = True
        x = np.where(mask, x, -np.inf)
    m = np.max(x)
    e = np.exp(x - m)
    p = e / np.sum(e)
    if 0.0 < top_p < 1.0:
        order = np.argsort(p)[::-1]
        csum = np.cumsum(p[order])
        cut = int(np.searchsorted(csum, top_p, side="left")) + 1
        cut = max(1, min(cut, V))
        keep = order[:cut]
        out = np.zeros(V, dtype=np.float64)
        out[keep] = p[keep]
        out /= np.sum(out)
        return out
    return p

def test_topk_contract():
    flat = np.zeros(V, dtype=np.float32)
    tail = np.full(V, -20.0, dtype=np.float32)
    tail[:4000] = np.linspace(5.0, 2.0, 4000, dtype=np.float32)
    peaked = np.full(V, -12.0, dtype=np.float32)
    peaked[:15] = np.linspace(12.0, 7.5, 15, dtype=np.float32)

    for name, lg in [("flat", flat), ("long_tail", tail), ("peaked", peaked)]:
        for tk in [0, -1, 1, 20, 256, 257, V]:
            idx, probs = R._logits_to_dist(lg, temperature=1.0, top_p=0.95, top_k=tk)
            ref = fp64_ref_probs(lg, temperature=1.0, top_p=0.95, top_k=tk)
            ref_n = int(np.count_nonzero(ref > 0))
            assert len(idx) == ref_n, f"FAIL {name} top_k={tk}: len={len(idx)} != ref_n={ref_n}"
            assert abs(float(probs.sum()) - 1.0) < 1e-9, f"FAIL {name} top_k={tk}: sum={probs.sum()}"
            if name == "flat":
                # All V tokens are tied at 0.0; verify exact support size and uniform weights 1/ref_n
                assert np.max(np.abs(probs - 1.0 / ref_n)) < 1e-9
            else:
                cand = np.zeros(V, dtype=np.float64)
                cand[idx] = probs
                tvd = 0.5 * float(np.abs(cand - ref).sum())
                assert tvd < 1e-5, f"FAIL {name} top_k={tk}: tvd={tvd} (n={len(idx)} vs ref={ref_n})"
    print("[PASS] X0 top_k contract fix: top_k in {0,-1,1,20,256,257,V} exact vs FP64 across flat/tail/peaked!")

def test_x1_snapshots():
    proto = R.Qwen4ChatProtocol(MODEL_DIR)
    model = R.Qwen4NpuModel(
        MODEL_DIR,
        repo_root=REPO,
        max_seq=2048,
        ple_cache_bytes=512 * 1024 * 1024,
        ple_storage="ssd",
        ple_format="lm4",
        lm_mode=2,
        prefix_cache_bytes=512 * 1024 * 1024,
        enable_mtp=True,
    )

    _, ids_a = proto.render_prompt([{"role": "user", "content": "Explain unified memory architectures on modern APUs in detail. " * 4}])
    _, ids_b = proto.render_prompt([{"role": "user", "content": "Write a concise Python binary search function with edge cases. " * 4}])

    # 1) Exact plan byte verification (greedy vs sampled, with MTP enabled)
    model.lib.q4_slot_reset(model.eng, 0)
    am_a, lg_a = model.forward(ids_a, slot_id=0, return_logits=True)
    plan_g = R._Q4SnapshotPlan()
    plan_s = R._Q4SnapshotPlan()
    assert model.lib.q4_snapshot_plan(model.eng, 0, 0, ctypes.byref(plan_g)) == 0 and plan_g.eligible == 1
    assert model.lib.q4_snapshot_plan(model.eng, 0, 1, ctypes.byref(plan_s)) == 0 and plan_s.eligible == 1
    assert plan_s.total_bytes - plan_g.total_bytes == V * 4, "logits_bytes delta exact"

    sn_g = model.lib.q4_slot_save_snapshot(model.eng, 0, int(am_a), 0)
    assert sn_g
    actual_g = int(model.lib.q4_snapshot_bytes(ctypes.c_void_p(sn_g)))
    model.lib.q4_snapshot_free_pooled(model.eng, ctypes.c_void_p(sn_g))
    assert actual_g == int(plan_g.total_bytes), f"plan_g={plan_g.total_bytes} != actual_g={actual_g}"

    sn_s = model.lib.q4_slot_save_snapshot(model.eng, 0, int(am_a), lg_a.ctypes.data)
    assert sn_s
    actual_s = int(model.lib.q4_snapshot_bytes(ctypes.c_void_p(sn_s)))
    model.lib.q4_snapshot_free_pooled(model.eng, ctypes.c_void_p(sn_s))
    assert actual_s == int(plan_s.total_bytes), f"plan_s={plan_s.total_bytes} != actual_s={actual_s}"
    print(f"[PASS] X1 q4_snapshot_plan byte-exact: greedy={actual_g:,} B, sampled={actual_s:,} B (mtp={plan_g.mtp_bytes:,} B)")

    # 2) Pre-rejection at cap - 1: ZERO native save calls + preserved continuation
    save_calls = [0]
    orig_save = model.lib.q4_slot_save_snapshot
    def counted_save(*args):
        save_calls[0] += 1
        return orig_save(*args)
    model.lib.q4_slot_save_snapshot = counted_save

    model.prefix_cache_max_bytes = actual_g - 1
    model.prefix_saves_rejected_budget = 0
    model._put_prefix_snapshot(0, last_am=int(am_a), last_lg=None)
    assert save_calls[0] == 0, f"Expected 0 native save calls at cap-1, got {save_calls[0]}"
    assert model.prefix_saves_rejected_budget == 1
    assert len(model._prefix_cache) == 0

    # Exact cap == actual_g -> admitted!
    model.prefix_cache_max_bytes = actual_g
    model._put_prefix_snapshot(0, last_am=int(am_a), last_lg=None)
    assert save_calls[0] == 1 and len(model._prefix_cache) == 1
    print("[PASS] X1 cap-1 pre-rejection (0 native saves) and exact-cap admission")

    # 3) Protected-entry greedy->sampled upgrade rollback safety!
    # Put B in slot 1, cache B as protected entry, then attempt to upgrade A (greedy -> sampled) with 1 byte too little budget!
    model.lib.q4_slot_reset(model.eng, 1)
    am_b, _ = model.forward(ids_b, slot_id=1, return_logits=False)
    plan_b = R._Q4SnapshotPlan()
    assert model.lib.q4_snapshot_plan(model.eng, 1, 0, ctypes.byref(plan_b)) == 0
    key_a = tuple(model._slot_tokens[0])
    key_b = tuple(model._slot_tokens[1])
    model.prefix_cache_max_bytes = actual_g + int(plan_b.total_bytes)
    model._put_prefix_snapshot(1, last_am=int(am_b), last_lg=None)
    assert key_a in model._prefix_cache and key_b in model._prefix_cache

    # Now try upgrading key_a to sampled (needs +V*4 bytes) while protecting key_b! Budget is actual_s + plan_b - 1 (1 byte short)
    model.prefix_cache_max_bytes = actual_s + int(plan_b.total_bytes) - 1
    before_calls = save_calls[0]
    model._put_prefix_snapshot(0, last_am=int(am_a), last_lg=lg_a, protect_key=key_b)
    assert save_calls[0] == before_calls, "Failed upgrade must pre-reject with 0 native saves"
    assert key_a in model._prefix_cache and not model._prefix_cache[key_a][3], "Existing greedy snapshot MUST survive failed upgrade!"
    assert key_b in model._prefix_cache, "Protected entry MUST survive!"
    print("[PASS] X1 protected-entry greedy->sampled upgrade rollback preserves existing greedy entry & protected entry")

    # 4) Cross-slot restore + A/B/A parity against uninterrupted continuation
    model.lib.q4_slot_save_snapshot = orig_save
    uninterrupted = []
    tok = int(am_a)
    for _ in range(12):
        uninterrupted.append(tok)
        tok, _ = model.forward([tok], slot_id=0, return_logits=False)

    # Overwrite slot 0 with B, then restore A into BOTH slot 0 and slot 2 and verify exact continuation!
    model.lib.q4_slot_reset(model.eng, 0)
    model.forward(ids_b, slot_id=0, return_logits=False)
    sn_a_ptr = model._prefix_cache[key_a][0]
    for target_slot in (0, 2):
        assert model.lib.q4_slot_restore_snapshot(model.eng, target_slot, ctypes.c_void_p(sn_a_ptr)) == 0
        out = []
        tok = int(am_a)
        for _ in range(12):
            out.append(tok)
            tok, _ = model.forward([tok], slot_id=target_slot, return_logits=False)
        assert out == uninterrupted, f"slot {target_slot} mismatch: {out} != {uninterrupted}"
    print(f"[PASS] X1 A->B->A cross-slot restore exact continuation parity (12/12 tokens identical on slots 0 and 2)")

if __name__ == "__main__":
    test_topk_contract()
    test_x1_snapshots()
    print("ALL QWEN4 X1 + TOP_K=0 TESTS PASSED!")
