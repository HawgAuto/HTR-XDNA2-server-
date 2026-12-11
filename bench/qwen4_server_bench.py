#!/usr/bin/env python3
"""
Live qwen4_server.py concurrency client over OpenAI /v1/chat/completions SSE.
Measures end-to-end TTFT, decode tok/s, aggregate tok/s, per-request tok/s, /v1/stats, and server RSS.

Usage:  python3 bench/qwen4_server_bench.py PORT SERVER_PID [OUT_JSON]
Env:    BENCH_TEMPS  comma-separated temperatures to sweep (default "0.0,1.0")
Each (temperature, B in 1,2,4) point sends B concurrent requests (160 max tokens) using the first B prompts
below, with top_p=0.95 and top_k=20 (the model's recommended sampling settings).
"""
from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HOST = "127.0.0.1"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8199
SRV_PID = int(sys.argv[2]) if len(sys.argv) > 2 else 0
OUT_JSON = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("qwen4_server_bench.json")

PROMPTS = [
    ("code_py", "Write a clean, production-grade Python implementation of an LRU cache with TTL expiration and O(1) get/put using a doubly linked list and hash map, including type annotations and edge-case handling."),
    ("tech_expl", "Explain in detail how AMD XDNA2 NPU spatial dataflow tiles, DMA double buffering, and Zen 5 AVX-512 VNNI collaborate during speculative decoding of a Mixture-of-Experts language model."),
    ("math_reason", "Derive the optimal speculative decoding draft depth K* as a function of target-to-draft latency ratio t and per-step conditional acceptance probabilities alpha_1..alpha_K, and solve a concrete numerical example for t=7.2."),
    ("json_struct", "Generate a comprehensive OpenAPI 3.1 JSON schema specification for a multi-tenant inference telemetry service with endpoints for latency histograms, cache hit rates, and batch concurrency metrics."),
]


def get_json(path: str) -> dict[str, Any]:
    conn = http.client.HTTPConnection(HOST, PORT, timeout=30)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read().decode("utf-8")
    conn.close()
    assert resp.status == 200, f"GET {path} -> {resp.status}: {body}"
    return json.loads(body)


def read_pid_rss_mib(pid: int) -> dict[str, float]:
    if pid <= 0:
        return {}
    out = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:")):
                k, v = line.split(":", 1)
                out[k] = round(int(v.strip().split()[0]) / 1024.0, 1)
    except Exception:
        pass
    return out


def stream_one(prompt_text: str, max_tokens: int, temperature: float, req_tag: str) -> dict[str, Any]:
    payload = json.dumps({
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 42,
        "stream": True,
        "enable_thinking": False,
    }).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(HOST, PORT, timeout=300)
    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"POST failed {resp.status}"
    ttft_s = None
    chunks = 0
    usage = {}
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                chunks += 1
    total_s = time.perf_counter() - t0
    conn.close()
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    dec_s = max(1e-6, total_s - (ttft_s or 0.0))
    return {
        "tag": req_tag,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round((ttft_s or total_s) * 1e3, 2),
        "decode_s": round(dec_s, 3),
        "total_s": round(total_s, 3),
        "decode_tok_s": round(max(0, comp_toks - 1) / dec_s, 2),
        "e2e_tok_s": round(comp_toks / max(total_s, 1e-6), 2),
        "sse_chunks": chunks,
    }


def run_batch(B: int, temperature: float, max_tokens: int, unique_nonce: int, label: str) -> dict[str, Any]:
    st0 = get_json("/v1/stats")
    t_wall0 = time.perf_counter()
    # Add distinct tiny nonce prefix per run so prefix cache doesn't bypass prefill/alter concurrency timing
    req_prompts = [
        (PROMPTS[i][0], f"[Run {unique_nonce}.{i}] " + PROMPTS[i][1])
        for i in range(B)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
        futs = [
            ex.submit(stream_one, pt, max_tokens, temperature, f"{label}_{nm}")
            for nm, pt in req_prompts
        ]
        per_req = [f.result() for f in futs]
    wall_s = time.perf_counter() - t_wall0
    st1 = get_json("/v1/stats")

    tot_comp = sum(r["completion_tokens"] for r in per_req)
    max_ttft_s = max(r["ttft_ms"] for r in per_req) / 1e3
    mean_ttft_ms = sum(r["ttft_ms"] for r in per_req) / B
    # Aggregate decode window: from earliest first-token? Or wall - mean_ttft. Report both e2e and decode-window!
    agg_e2e_tps = tot_comp / max(wall_s, 1e-6)
    per_user_dec_tps = sum(r["decode_tok_s"] for r in per_req) / B
    agg_dec_tps = sum(r["decode_tok_s"] for r in per_req)

    d_spec_dr = st1["spec_drafted"] - st0["spec_drafted"]
    d_spec_ac = st1["spec_accepted"] - st0["spec_accepted"]
    d_mtp_dr = st1["mtp_drafted"] - st0["mtp_drafted"]
    d_mtp_ac = st1["mtp_accepted"] - st0["mtp_accepted"]
    d_ng_dr = st1["ngram_drafted"] - st0["ngram_drafted"]
    d_ng_ac = st1["ngram_accepted"] - st0["ngram_accepted"]
    h0 = st0.get("batch_steps_histogram", {})
    h1 = st1.get("batch_steps_histogram", {})
    d_hist = {k: h1.get(k, 0) - h0.get(k, 0) for k in set(h0) | set(h1) if h1.get(k, 0) - h0.get(k, 0) > 0}

    res = {
        "label": label,
        "B": B,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": tot_comp,
        "mean_ttft_ms": round(mean_ttft_ms, 2),
        "agg_e2e_tok_s": round(agg_e2e_tps, 2),
        "agg_decode_tok_s": round(agg_dec_tps, 2),
        "per_user_decode_tok_s": round(per_user_dec_tps, 2),
        "spec_drafted": d_spec_dr,
        "spec_accepted": d_spec_ac,
        "spec_accept_rate": round(d_spec_ac / max(1, d_spec_dr), 4),
        "mtp_drafted": d_mtp_dr,
        "mtp_accepted": d_mtp_ac,
        "mtp_accept_rate": round(d_mtp_ac / max(1, d_mtp_dr), 4),
        "ngram_drafted": d_ng_dr,
        "ngram_accepted": d_ng_ac,
        "batch_steps_delta": d_hist,
        "ple_hit_rate_cum": st1.get("ple_hit_rate"),
        "server_rss": read_pid_rss_mib(SRV_PID),
        "per_req": per_req,
    }
    print(
        f"[SERVER {label:16s}] B={B} T={temperature} | agg_dec={agg_dec_tps:6.2f} tok/s ({per_user_dec_tps:5.2f}/user) | "
        f"agg_e2e={agg_e2e_tps:6.2f} | TTFT={mean_ttft_ms:6.1f}ms | spec_acc={res['spec_accept_rate']*100:5.1f}% "
        f"(mtp={res['mtp_accept_rate']*100:5.1f}%) | steps={d_hist} | RSS={res['server_rss'].get('VmRSS',0):.0f} MiB",
        flush=True,
    )
    return res


def main() -> None:
    # Warmup 1 tiny request
    _ = stream_one("Say hello in one sentence.", 16, 0.0, "warmup")
    runs = []
    nonce = 1
    for temp in [float(t) for t in os.environ.get("BENCH_TEMPS", "0.0,1.0").split(",")]:
        ttag = "greedy" if temp == 0.0 else f"T{temp:g}"
        for B in (1, 2, 4):
            runs.append(run_batch(B, temp, 160, nonce, f"B{B}_{ttag}"))
            nonce += 1
    out = {
        "server_health": get_json("/health"),
        "final_stats": get_json("/v1/stats"),
        "server_rss_final": read_pid_rss_mib(SRV_PID),
        "runs": runs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved server concurrency results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
