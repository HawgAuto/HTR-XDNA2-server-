"""Extra live-server points: B=1 on each of the 4 prompts (mean decode tok/s) and B=3 concurrency.

Usage: python3 bench/qwen4_server_bench_extra.py PORT SERVER_PID OUT_JSON
Env:   BENCH_TEMPS  comma-separated temperatures for the B=3 point(s) (default "0.0,1.0")
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_server_bench as s

s.PORT = int(sys.argv[1])
s.SRV_PID = int(sys.argv[2])
out_path = Path(sys.argv[3])

_ = s.stream_one("Say hello in one sentence.", 16, 0.0, "warmup")
b1_4p = []
for idx, (nm, pt) in enumerate(s.PROMPTS):
    r = s.stream_one(f"[Extra2E.{idx}] " + pt, 160, 0.0, f"B1_g_{nm}")
    print(f"[SERVER B1_g_{nm:12s}] dec={r['decode_tok_s']:6.2f} tok/s | e2e={r['e2e_tok_s']:6.2f} | ttft={r['ttft_ms']:6.1f}ms | chunks={r['sse_chunks']}", flush=True)
    b1_4p.append(r)
avg_b1_dec = sum(r["decode_tok_s"] for r in b1_4p) / len(b1_4p)
tot_dec_tok = sum(r["completion_tokens"] - 1 for r in b1_4p)
tot_dec_s = sum(r["decode_s"] for r in b1_4p)
print(f"[SERVER B1_4prompt_g ] mean_dec={avg_b1_dec:6.2f} tok/s | weighted_dec={tot_dec_tok/tot_dec_s:6.2f} tok/s", flush=True)

import os
b3 = {}
for i, t in enumerate(float(x) for x in os.environ.get("BENCH_TEMPS", "0.0,1.0").split(",")):
    tag = "B3_greedy" if t == 0.0 else f"B3_T{t:g}"
    b3[tag] = s.run_batch(3, t, 160, 201 + i, tag)

out_path.write_text(json.dumps({
    "b1_4prompt_greedy": b1_4p,
    "b1_4prompt_mean_dec_tok_s": round(avg_b1_dec, 2),
    "b1_4prompt_weighted_dec_tok_s": round(tot_dec_tok / tot_dec_s, 2),
    **b3,
}, indent=2))
print(f"Saved {out_path}", flush=True)
