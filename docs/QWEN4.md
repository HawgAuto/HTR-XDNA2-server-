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

### Decode, engine step time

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

The published Hugging Face checkpoint ships the BF16 table only. Run the converter once to create `ple_lm4/` (about 30 s).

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
| `--chunk-prefill-size` | 512 | Prefill chunk size while other streams are decoding (0 disables). |

For a lean co-resident sidecar next to a large GPU model, lower `--max-seq`, `--max-batch`, `--prefix-cache-mb` and `--ple-cache-mb`. We have not re-measured memory for those profiles on this revision, so we do not quote figures for them.

CPU threading is set by the serve script (`OMP_NUM_THREADS=16`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `GOMP_SPINCOUNT=300000`); lowering the spin count gives a cooler, quieter machine when sharing it with a busy GPU model.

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
- The measured checkpoint (`v4cal-K5bb`, per-layer MoE files and `ple_lm4/`) reports the same format and calibration as the Hugging Face release, but the Hugging Face copy stores MoE weights in 4 shard files and has no `ple_lm4/` directory. The server code handles both MoE layouts; we only ran the measurements above on the per-layer layout.
- Quality evaluation (perplexity, benchmarks) has not been re-run on the current checkpoint and PLE format, so no quality figures are quoted here.
- Long-context decode (above 16K tokens) and prefix-cache hit behavior were not part of this measurement round.
