# Qwen4-35B-A3B on the XDNA2 NPU

Qwen4-35B-A3B is a 35B-parameter, 3B-active hybrid MoE: 40 layers mixing gated-delta-net (GDN) and sparse attention (QSA), 256 routed experts with top-8 routing, a shared expert, per-layer embeddings (PLE), and a native multi-token-prediction (MTP) head used for speculative decoding. This server runs it entirely on the XDNA2 NPU and Zen 5 CPU of AMD Strix Halo, with no GPU.

- Dense weights: `SO4-K5.0` (5.0 bits per weight). Routed MoE: `SO4-K3.0` (3.0 bits per weight).
- Speculative decoding: native MTP plus a lossless n-gram drafter.
- Prefix cache: zero-copy radix cache for multi-turn chat and shared RAG prefixes.
- Vision: optional, lazy-loaded CPU encoder (`vision_bf16.safetensors`, 852 MiB, costs nothing for text-only serving).
- Chat protocol: tool calling and thinking mode (`<think>`) are supported through the OpenAI API.

## Contents

- [Performance](#performance)
- [PLE table: placement and format](#ple-table-placement-and-format)
- [Memory](#memory)
- [Serving options](#serving-options)
- [Sampling](#sampling)
- [Method and caveats](#method-and-caveats)

---

## Performance

All numbers: one Strix Halo machine at 54 W sustained package power, checkpoint `Qwen4-35B-A3B-HTR-SO4-v4cal-K5bb` with the 4-bit `lm4` PLE table on SSD (2 GiB hot-row cache), live OpenAI server, zero GPU. Reproduce with the scripts in [`bench/`](../bench) (see [Method](#method-and-caveats)).

### Decode, live server

Launched with the defaults of `scripts/serve-qwen4-8102.sh` (no tuning files, default `--mtp-k`). Each point sends B concurrent streaming requests of up to 160 tokens, `top_p=0.95`, `top_k=20`. "Aggregate decode" is the sum of the per-stream decode rates; "end to end" divides total tokens by wall time including prefill.

| Concurrent streams | Sampling | Aggregate decode (tok/s) | Per stream (tok/s) | End to end (tok/s) | Speculative acceptance |
|---:|---|---:|---:|---:|---:|
| 1 | greedy | 89.9 | 89.9 | 83.7 | 67.6% |
| 1 | `T=1.0` | 68.3 | 68.3 | 64.2 | 63.9% |
| 2 | greedy | 98.7 | 49.4 | 81.7 | 62.4% |
| 2 | `T=1.0` | 90.2 | 45.1 | 74.4 | 57.3% |
| 3 | greedy | 113.2 | 37.7 | 103.0 | 69.8% |
| 3 | `T=1.0` | 113.0 | 37.7 | 103.5 | 69.2% |
| 4 | greedy | 127.6 | 31.9 | 110.6 | 75.9% |
| 4 | `T=1.0` | 126.7 | 31.7 | 106.3 | 67.6% |

The `B=1` rows use the first (code) prompt. Single-stream speed depends a lot on the text, because the speculative drafter accepts more tokens on predictable output. Greedy `B=1`, one prompt at a time:

| Prompt | Decode (tok/s) |
|---|---:|
| Python code (LRU cache) | 69.5 |
| Technical explanation | 63.8 |
| Math derivation | 71.8 |
| JSON schema | 80.4 |
| **Mean** | **71.4** |

Time to first token is about 140–175 ms for these short prompts at `B=1`, about 250–280 ms at `B=2`, and about 360–420 ms at `B=3`–`B=4`.

**Tuned launch.** A second run used `--mtp-k 6 --max-seq 20480 --max-batch 8 --lm-mode 2`, a pre-built draft-LM table (`HTR_MTP_DRAFT_LM_K3`, from `scripts/build_mtp_draft_lm_k3.py`) and a spec-cost file (`HTR_SPEC_COST_JSON`, from `scripts/spec_cost_calibrator.py`). Results were within run-to-run noise of the defaults:

| Concurrent streams | greedy (tok/s) | `T=1.0` (tok/s) |
|---:|---:|---:|
| 1 (code prompt) | 90.0 | 79.2 |
| 1 (mean of 4 prompts, two runs) | 76.3 and 71.6 | n/a |
| 2 | 97.6 | 91.7 |
| 3 | 111.9 and 112.3 | 111.5 |
| 4 | 132.3 | 128.1 |

Run-to-run variation is about 5% for the same configuration, and larger for single prompts. Treat differences below that as noise.

### Decode & Long-Context Prefill — Specs X0–Q21 (`main @ c8fb55c`, Dec 12–14)

Following 28 optimization commits across **Specs X0–Q21** (16-core AVX-512 full-vocab sampler & Leviathan verifier, native `B=2..8` single-pass batched MTP drafting, `M=16` verify cap, Layer-Outer `chunk_prefill_size=1024`, `0-TV` CED-MoE inside MTP, shared-KV multi-token QSA, BLAKE3-128 `PrefixRingCache`, native paired-BF16 GDN state `S` with Weyl dithering, K5 `k3_to_k5` lookahead prefetch, and opt-in Zen 5 AVX-512 **PHOTON v3** + **PHOTON-DSA**):

| Workload (Warm 54 W, Live HTTP, `PREFIX_CACHE_MB=0`) | Measured Result | Notes |
|---|---:|---|
| **`B=1` OpenAI-default (`T=0.7, top_p=1.0, top_k=0`)** | **`91.63 tok/s`** E2E (`+23.4%`) | Spec Q9.0 16-core AVX-512 full-vocab sampler (`74.2×` faster than Python; `B=2` = **`111.25 tok/s`**, `+24.5%`) |
| **`B=4` Concurrent Decode (`MTP-3`, 128 tok)** | **`139.66 tok/s`** mean (**`148.70`** peak) | Spec Q11–Q21 (`M=16` verify + paired-BF16 GDN + K5 lookahead PF) |
| **`B=8` Concurrent Decode (`MTP-3`, 128 tok)** | **`192.1–198.1 tok/s`** mean (**`203.39`** peak) | Spec Q18 single-pass batched MTP + Spec Q19 paired-BF16 GDN (`+9.78%` on `B=8`) + Spec Q21 K5 PF |
| **Concurrent Prefill + Active Decode (`6K` prompt)** | **`1.28 s`** short TTFT (`3.11×` faster) | Spec Q3.2b + Q8.0 Layer-Outer `chunk_prefill_size=1024` (`+21.6%` concurrent prefill) |
| **`16K` Long-Context Prefill (PHOTON v3, opt-in)** | **`5.55 s` (`2,909 tok/s`)** multi-topic · **`6.17 s` (`2,847 tok/s`)** needle | `--photon-adapter photon_qwen4_adapter_v3.hfp` (`112.46 MiB`, `C=8`), Spec Q6/Q14/Q15/Q17 Layer-Outer PHOTON-DSA; **`~1.95×`** vs exact 1× (`11.3 s`), 4/4 needle recall PASS |
| **GDN State & Prefix Snapshot RAM** | **`30 MiB/slot`** (`-50%`) · **`36.86 MiB`** snapshot (`-46%`) | Spec Q19 native paired-BF16 GDN state (`-240 MiB` at `B=8`, `0.000e+00` bit-exact snapshot restore, `KL = 0.000048` on 10K) |

### Decode, engine step time (Spec Q21.0, `main @ c8fb55c`)

Direct engine timings (warm 54 W sustained, `lm4` PLE, zero spec variance) comparing Dec 10 baseline vs Spec Q21.0:

| Config | Dec 10 (ms/step) | Spec Q21.0 (ms/step) | Notes |
|---|---:|---:|---|
| `B=1`, spec verify `M=4` | `44.70` | **`36.96`** (`30.95` warm steady) | `-17.3%` step time (`-27.8%` GDN SSM) |
| `B=8`, non-spec `M=8` | — | **`47.88`** (`43.68` Q19 steady) | `-32.5%` GDN SSM + K5 lookahead PF (`+2.0%..+3.1%`) |
| `B=4`, mspec `M=16` (was `M=12`) | `67.54` (`M=12`) | **`68.35`** (`M=16`) | +33% more tokens verified per step |
| `B=8`, mspec `M=16` | — | **`69.36`** | Full 8-stream multi-slot speculation |

### Specs Q22–Q23 — Lossless NVMe Tier-2, Deep-SAM `M=48`, `B=16` Batching & PHOTON Multi-Hop (`Dec 15`)

All numbers measured on the same 54 W Strix Halo machine (`Qwen4-35B-A3B-HTR-SO4-v4cal-K5bb`, `ple_lm4`, zero GPU):

| Feature / Workload | Measured Result | Parity / Notes |
|---|---:|---|
| **`B=1` Verify Scaling (`M=4 -> 8 -> 16 -> 24 -> 32 -> 48`)** | **`34.9 / 43.1 / 70.4 / 91.5 / 113.1 / 156.8 ms`** | **`306.2 peak tok/s`** at `M=48` (`Q4_MAX_VERIFY_M=48`, `Q4_GDN_REP_MAX=48`); 100% bit-exact full-accept + rollback |
| **`B=1` Deep-SAM Code Refactor (`K<=47` vs `K<=7`)** | **`242.8 tok/s`** (`16` vs `43` steps) | **`+30.4%`** over `K<=7`, **`3.4×`** over baseline MTP-3 (`47/47` accepted per step); 0% overhead on creative prompts |
| **`B=1` Live HTTP (`MTP-3`, greedy, code)** | **`111.3 tok/s`** decode (`102.9 tok/s` E2E) | `TTFT = 103 ms`, `3.37 tok/step` |
| **`B=12` Concurrent Decode (`MTP-3`, 128 tok, `PREFIX_CACHE_MB=0`)** | **`217.0 tok/s`** greedy / **`209.0 tok/s`** `T=0.7` | `175.8 tok/s` E2E, `18.1 tok/s/stream` (`Q4_MAX_SLOTS=16`) |
| **`B=16` Concurrent Decode (`MTP-3`, 128 tok, `PREFIX_CACHE_MB=0`)** | **`222.6 tok/s`** greedy / **`214.2 tok/s`** `T=0.7` | **`188.2 tok/s` E2E**, all 16 streams running multi-slot MTP (`4.12 tok/s/W` at 54 W!) |
| **NVMe Tier-2 `.q4snap` Persistent Prefix Cache (`11,037` toks)** | **`6,966 ms -> 15.2 ms`** (**`457.8×` faster**) | Across full cold engine restart (`161 MiB/snapshot`, `10.9 ms` load, `32/32` bit-exact); partial hit (new question) **`215.2 ms`** (**`32.4×`**) |
| **PHOTON v3 Multi-Hop (`--photon-hops {0,1,2,3}`, 32.6K Zero-Overlap 3-Hop)** | **`hop2`/`hop3`: `3/3` (100%)** vs `hop1` `2/3`, `hop0` `0/3` | `hop2`: **`3,323 tok/s` (`2.37×`)**, `hop3`: **`2,956 tok/s` (`2.11×`)** vs Exact `1,403 tok/s`; natural EOS decode |
| **PHOTON v3 67K Multi-Window 3-Hop (`67,202` toks, 5 windows)** | **`16.03 s` (`4,193 tok/s`, `2.97×`)** | Exact `1×` = `47.64 s` (`1,411 tok/s`); dynamic budget & 256-island / 512-chunk scaling |

**New CLI flags:**
- `--kv-cache-dir <dir>` / `--kv-cache-gb <float>` (env `HTR_Q4_KV_CACHE_DIR`, `HTR_Q4_KV_CACHE_GB`, default `16.0`): opt-in NVMe Tier-2 persistent `.q4snap` prefix cache across server restarts (100% lossless).
- `--max-batch 1..16`: supports up to 16 concurrent continuous-batching slots with multi-slot MTP speculation (`Q4_MAX_VERIFY_M=48`).
- `--photon-hops {0,1,2,3}` (env `HTR_PHOTON_HOPS`, default `1`): configurable demand-paged PHOTON-DSA retrieval hops (`0` = pure Mode-A, `1` = single-hop, `2`/`3` = multi-hop Bridge-Entity `IDF^2` + Contrastive Native-QSA `idx_comp_k[64..127]` semantic probe).

### Decode, earlier baseline engine step time (Dec 10)

Direct engine timings (no HTTP, PLE table mapped into memory), in milliseconds per verify step with speculative decoding on. These are step times, not token rates; tokens per step depend on acceptance.

| Config | ms per step | PLE gather per step |
|---|---:|---:|
| `B=1`, MTP | 44.70 | 0.25 ms |
| `B=2`, 8 tokens per step | 49.03 | 0.28 ms |
| `B=4`, 12 tokens per step | 67.54 | 0.45 ms |

### Prefill

Engine-level prefill (no HTTP), prefix cache off, unique prompts, `--max-seq 20480`:

| Prompt tokens | Prefill (tok/s) | Time to first token |
|---:|---:|---:|
| 512 | 1,189 | 430 ms |
| 2,048 | 1,765 | 1,160 ms |
| 8,185 | 1,539 | 5.3 s |
| 16,384 | 1,452 | 11.3 s |

Re-sending the same prompt with the PLE cache already warm was not faster (1,064 / 1,430 / 1,481 tok/s at 512 / 2,048 / 8,185 tokens). We have not investigated why.

---

## PLE table: placement and format

Qwen4 looks up a per-layer embedding row for each token. The table is large, so it can live on SSD or in memory, and it comes in three precisions.

| Format | Size | Directory in the checkpoint | How to get it |
|---|---:|---|---|
| `lm4` (4-bit, 16-centroid Lloyd-Max, one 64-byte row each) | **9.54 GiB** | `ple_lm4/` | `python3 scripts/q4_ple_lm4_convert.py <model_dir>` |
| `fp8g` (FP8, grouped) | 19.07 GiB | `ple_fp8g/` | `python3 scripts/q4_ple_fp8g_convert.py --model-dir <model_dir> --out-dir <model_dir>/ple_fp8g` |
| `bf16` | 38.15 GiB | `ple_bf16_*.bin` (shipped in the checkpoint) | n/a |

The published Hugging Face checkpoint (`hstolte/Qwen4-35B-A3B-HTR-SO4`) now ships **both** `ple_bf16_*.bin` and pre-converted `ple_lm4/` (`9.54 GiB`), plus the opt-in `photon_qwen4_adapter_v3.hfp` (`112.46 MiB`). You can still rebuild `ple_lm4/` from `ple_bf16_*.bin` in ~30 s using `scripts/q4_ple_lm4_convert.py`.

Accuracy of `lm4` against the BF16 table: signal-to-quantization-noise 20.1 dB, cosine similarity 0.995. On a 3-prompt, 120-token greedy check, `lm4` produced the same tokens as `fp8g` (120 of 120, KL divergence 0.000). We have not re-run a full perplexity evaluation on the current checkpoint.

| Flag | Values | Default | Effect |
|---|---|---|---|
| `--ple-storage` | `ssd`, `ram` | `ssd` | `ssd`: rows are read from NVMe on demand through `io_uring`. `ram`: the table is mapped read-only, so lookups hit memory and no SSD reads occur. |
| `--ple-cache-mb` | MiB, `0` disables | `2048` | Hot-row cache in front of the SSD path (ignored with `--ple-storage ram`). |
| `--ple-format` | `auto`, `lm4`, `fp8g`, `bf16` | `auto` | `auto` uses `lm4` if `ple_lm4/` exists, then `fp8g`, then `bf16`. Errors if the requested format is missing. |

The older environment variables `HTR_PLE_LM4=1` and `HTR_PLE_FP8G=1` still select a format when `--ple-format auto` is used.

**Which to use:** `ssd` keeps the table off your memory budget and is the default. `ram` avoids SSD I/O entirely and needs up to 9.54 GiB of page cache for `lm4`. All the live-server numbers in this document were taken in `ssd` mode; the engine step times were taken with the table in memory (PLE gather 0.25–0.45 ms per step). We did not run a side-by-side `ssd` versus `ram` throughput comparison on the live server, so we do not claim a speed difference either way.

---

## Memory

Measured with `/proc/<pid>/smaps_rollup` on the live server (`--max-seq 8192 --max-batch 8 --prefix-cache-mb 3072 --no-vision`). PSS (proportional set size) is the real footprint; RSS also counts the NPU weight mappings shared with the kernel driver.

| PLE mode | PSS idle | PSS after 6 requests | RSS after 6 requests |
|---|---:|---:|---:|
| `ssd`, 2 GiB cache | 17.2 GiB | 19.1 GiB | 31.7 GiB |
| `ssd`, cache off | 16.9 GiB | 18.8 GiB | 31.4 GiB |
| `ram` | 16.9 GiB | 18.9 GiB | 31.5 GiB |

Of the idle PSS, about 12.6 GiB is NPU-shared weight memory and 4 GiB is anonymous memory. In `ram` mode the PLE table is memory-mapped, so its pages only appear in the process once rows are touched, and up to 9.54 GiB of page cache is used on top of the figures above. The 2 GiB hot-row cache is allocated lazily, so it has barely filled after six short requests. The server was ready in about 5 s with the checkpoint already in the page cache; a cold start reads the weights from disk and takes longer.

---

## Serving options

`scripts/serve-qwen4-8102.sh` wraps `src/qwen4_server.py`. Set `MODEL_DIR` (and optionally `PORT`, `MAX_SEQ`, `MAX_BATCH`, `PLE_CACHE_MB`, `PREFIX_CACHE_MB`, `LM_MODE`); any extra arguments are passed through.

| Option | Default | Meaning |
|---|---:|---|
| `--max-seq` | 8192 | Context length per slot. KV and GDN state memory scale with this and with `--max-batch`. |
| `--max-batch` | 8 | Maximum concurrent slots. |
| `--prefix-cache-mb` | 3072 | RAM cap for the multi-turn / shared-prefix KV cache. |
| `--ple-storage`, `--ple-cache-mb`, `--ple-format` | see above | PLE table placement and format. |
| `--mtp-k` | 3 | Native MTP draft depth (1–7). |
| `--no-spec`, `--no-mspec`, `--no-mtp` | off | Disable speculative decoding, multi-slot speculation, or MTP drafting. |
| `--default-thinking`, `--reasoning-effort {xhigh,high,low,off}` | off | Turn on Qwen4 thinking mode by default. |
| `--no-vision`, `--preload-vision` | lazy | Control the vision encoder. |
| `--chunk-prefill-size` | 1024 | Layer-Outer macro-chunk prefill size while other streams are decoding (0 disables). |
| `--think-budget` | 0 | Max `<think>` tokens (`0` = auto capped half, `>0` = explicit cap with clean `</think>` close, `-1` = disabled). |
| `--photon-adapter` | off | Opt-in path to `photon_qwen4_adapter_v3.hfp` (`112 MiB`) for `~1.95×` faster long-context prefill (`PHOTON v3` Mode-A + `PHOTON-DSA`). |
| `--photon-min-len`, `--photon-dsa-budget` | 8192 / 2048 | Activation length and exact-1× island refresh budget for PHOTON v3 prefill. |
| `--dfly2-path` | off | Optional path to Zen 5 AVX-512 DFly2 `.hfd` drafter (`0 B` draft KV, replaces MTP-3). |

For a lean co-resident sidecar next to a large GPU model, lower `--max-seq`, `--max-batch`, `--prefix-cache-mb` and `--ple-cache-mb`. We have not re-measured memory for those profiles on this revision, so we do not quote figures for them.

CPU threading is set by the serve script (`OMP_NUM_THREADS=16`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `GOMP_SPINCOUNT=10000`); lowering the spin count gives a cooler, quieter machine when sharing it with a busy GPU model.

---

## Sampling

The model's `generation_config.json` recommends `temperature=1.0`, `top_p=0.95`, `top_k=20`. The chat endpoint defaults to `temperature=1.0` and `top_p=0.95`, and the benchmarks above use all three recommended values (`T=1.0` rows) or greedy decoding.

---

## Method and caveats

**Reproduce the decode table.** Start the server, note its PID, then run the client:

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-HTR-SO4 PORT=8199 bash scripts/serve-qwen4-8102.sh &
python3 bench/qwen4_server_bench.py       8199 $! results.json   # B=1,2,4 at greedy and T=1.0
python3 bench/qwen4_server_bench_extra.py 8199 $! extra.json     # per-prompt B=1 and B=3
```

Set `BENCH_TEMPS` (comma-separated, default `0.0,1.0`) to change the temperatures.

**Caveats.**

- One machine, one run per configuration, a single set of four prompts, 160-token outputs. Short prompts make time-to-first-token small; long prompts behave differently.
- Speculative acceptance, and therefore decode speed, depends on the text. Do not expect 90 tok/s on every request.
- The measured checkpoint (`v4cal-K5bb`, per-layer MoE files and `ple_lm4/`) uses the same format and calibration as the Hugging Face release (which now includes `ple_lm4/` and `photon_qwen4_adapter_v3.hfp`, and stores MoE weights in 4 shard files). The server code handles both MoE layouts; we only ran the measurements above on the per-layer layout.
- Quality evaluation (perplexity, benchmarks) has not been re-run on the current checkpoint and PLE format, so no quality figures are quoted here.
- Long-context decode (above 16K tokens) and prefix-cache hit behavior were not part of this measurement round.
