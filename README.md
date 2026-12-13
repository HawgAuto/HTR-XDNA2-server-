# HTR-XDNA2 Server

OpenAI-compatible LLM server that runs on the **XDNA2 NPU and Zen 5 CPU of AMD Strix Halo, with no GPU involved**. Models are quantized with the HTR `SO4` trellis codec, and the native engine reaches the NPU through the HRX / IREE XDNA runtime (no XRT).

Your Radeon 8060S iGPU stays free for other work. The server sets `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to empty before importing anything GPU-capable.

- **Quantizer / codec:** [`HawgAuto/HTR`](https://github.com/HawgAuto/HTR) (`SO4-3.00` and the `SO4-K5.0` dense variant)
- **Runtime:** [HRX / Loom](https://github.com/ROCm/hrx-system) (`libamdf` + IREE-derived runtime)

---

## Flagship: Qwen4-35B-A3B

A 35B-parameter, 3B-active hybrid MoE (40 layers of gated-delta-net + sparse attention, 256 experts, top-8) with native multi-token-prediction speculative decoding, served entirely on the NPU + CPU in about **17–19 GiB** of host memory.

| | Result |
|---|---|
| Decode, 1 stream | **68–90 tok/s** (71 mean over 4 prompts at greedy; 90 on a code prompt) |
| Decode, 4 concurrent streams | **127–132 tok/s** aggregate (about 32 tok/s per user) |
| Prefill | **1,450–1,770 tok/s** (1.2 s for 2K tokens, 11.3 s for 16K) |
| Host memory (PSS) | **17 GiB** idle, **19 GiB** after a few requests |
| GPU use | none |

Measured with the live OpenAI server, launched with the default `serve-qwen4-8102.sh` settings, at greedy and at the model's recommended sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`), 54 W sustained package power, one machine. Decode numbers move by roughly 5% between runs and by much more between prompts (speculative acceptance depends on the text). Full tables, method and caveats are in **[docs/QWEN4.md](docs/QWEN4.md)**.

### PLE table: SSD or RAM, your choice

Qwen4 uses a large per-layer-embedding (PLE) table. The 4-bit `lm4` format is **9.54 GiB** (versus 19.07 GiB for FP8 and 38.15 GiB for BF16) and matched the FP8 table token for token on a 3-prompt, 120-token greedy check.

| Flag | Values | Default | Meaning |
|---|---|---|---|
| `--ple-storage` | `ssd`, `ram` | `ssd` | `ssd` reads rows from NVMe on demand. `ram` maps the table read-only so lookups are served from memory with no SSD reads. |
| `--ple-cache-mb` | MiB, `0` = off | `2048` | Hot-row cache in front of the SSD path. Ignored with `--ple-storage ram`. |
| `--ple-format` | `auto`, `lm4`, `fp8g`, `bf16` | `auto` | `auto` picks `lm4` if the checkpoint has a `ple_lm4/` folder, then `fp8g`, then `bf16`. |

---

## Supported models

| Model | Type | Weights | Details |
|---|---|---|---|
| **Qwen4-35B-A3B** (`SO4-K5.0` dense + `SO4-K3.0` MoE) | Text, vision, tools, thinking; native MTP | ~16 GB active + PLE table | [docs/QWEN4.md](docs/QWEN4.md) |
| Inkling-2-Mini (`SO4-3.00`) | Text, reasoning, tools; 48-layer looped MoE | 10.6 GiB | [docs/OTHER_MODELS.md](docs/OTHER_MODELS.md) |
| LFM3-1.7B, LFM3-Omni-2B, d1-Omni-2B (`SO4-3.00`) | Text, vision/audio, Decisions API | 1.1–2.2 GB | [docs/OTHER_MODELS.md](docs/OTHER_MODELS.md) |

Pre-quantized checkpoints are on Hugging Face under [`hstolte`](https://huggingface.co/hstolte):
[`Qwen4-35B-A3B-HTR-SO4`](https://huggingface.co/hstolte/Qwen4-35B-A3B-HTR-SO4),
[`Inkling-2-Mini-HTR-SO4`](https://huggingface.co/hstolte/Inkling-2-Mini-HTR-SO4),
[`LFM3-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-Omni-2B-HTR-SO4),
[`LFM3-1.7B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-1.7B-HTR-SO4),
[`d1-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/d1-Omni-2B-HTR-SO4).

To bring up a model that is not listed, see [docs/ADDING_MODELS.md](docs/ADDING_MODELS.md).

---

## Quick start (Qwen4-35B-A3B)

**Requirements:** AMD Strix Halo (Ryzen AI Max, 32-tile XDNA2 NPU) with the Linux `amdxdna` driver (`/dev/accel/accel0`), `gcc` with AVX-512 and OpenMP, Python 3.10+, and an HRX/IREE XDNA runtime providing `libiree.so` plus its headers. NVMe storage is needed for `--ple-storage ssd`.

The compiled NPU kernels for the shipped models are bundled in `kernels/`, so `loom-compile` is not needed just to serve.

```bash
git clone https://github.com/HawgAuto/HTR-XDNA2-server-.git
cd HTR-XDNA2-server-

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Build the NPU hardware layer and the Qwen4 engine libraries
IREE_HEADERS_DIR=/path/to/iree/runtime/src LIBIREE_PATH=/path/to/libiree.so bash scripts/build_hal.sh
bash scripts/build_qwen4.sh

# Download the checkpoint
hf download hstolte/Qwen4-35B-A3B-HTR-SO4 --local-dir models/Qwen4-35B-A3B-HTR-SO4

# Optional: make the 4-bit PLE table (writes ple_lm4/ inside the model directory)
python3 scripts/q4_ple_lm4_convert.py models/Qwen4-35B-A3B-HTR-SO4

# Serve (port 8102)
MODEL_DIR="$PWD/models/Qwen4-35B-A3B-HTR-SO4" bash scripts/serve-qwen4-8102.sh
# Extra flags pass straight through, e.g. keep the PLE table in RAM:
#   MODEL_DIR=... bash scripts/serve-qwen4-8102.sh --ple-storage ram
```

```bash
curl -s http://localhost:8102/health | jq .
curl -s http://localhost:8102/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Explain what an NPU is in two sentences."}],
  "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 128
}' | jq -r '.choices[0].message.content'
```

Memory and context knobs (`--max-seq`, `--max-batch`, `--prefix-cache-mb`, thinking mode) are listed in [docs/QWEN4.md](docs/QWEN4.md#serving-options).

Other models start with their own launch commands; see [docs/OTHER_MODELS.md](docs/OTHER_MODELS.md).

---

## Repository layout

| Path | Contents |
|---|---|
| `src/qwen4_server.py`, `src/qwen4_runner.py` | Qwen4 OpenAI server and model runner |
| `src/qwen4_so4_engine.c`, `src/qwen4_ple_ssd.c` | Qwen4 native engine and PLE (SSD / RAM) library |
| `src/quantize_qwen4_so4.py`, `src/quantize_qwen4_mtp_so4.py` | Qwen4 quantizers |
| `src/inkling2_*`, `src/lfm3_so4_engine.c`, `src/engine_scheduler.py`, `src/omni_runtime.py`, `src/d1_decision_runtime.py` | Inkling-2 and LFM3 / d1 engines, scheduler, multimodal and Decisions API runtimes |
| `src/xdna_hal.c` | Native XDNA2 hardware layer |
| `kernels/` | Pre-compiled AIE2P `.xdna` kernels (`qwen4/`, `inkling2/`, `so4/`, `i8/`) and kernel generators (`generators/`) |
| `scripts/` | Build scripts, serve scripts, PLE converters, model download |
| `bench/` | Live-server benchmark client used for the numbers in the docs |
| `tests/` | End-to-end HTTP tests |
| `docs/` | `QWEN4.md`, `OTHER_MODELS.md`, `ADDING_MODELS.md`, [`REFERENCES.md`](docs/REFERENCES.md), Windows port notes |

## Tests

With a server running:

```bash
python3 tests/test_openai_e2e.py
python3 tests/test_decisions_e2e.py   # LFM3 / d1 Decisions API
```

## License and acknowledgments

- **Code:** [MIT](LICENSE).
- **Weights:** the Qwen4 and Inkling-2 checkpoints are quantized derivatives of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0). The LFM3 / d1 checkpoints derive from [LiquidAI](https://huggingface.co/LiquidAI) models (LFM Open License v1.0).
- Built on [`HawgAuto/HTR`](https://github.com/HawgAuto/HTR), the AMD `amdxdna` driver, and [HRX / Loom](https://github.com/ROCm/hrx-system). XRT-free does not mean driver-free: the `amdxdna` driver and an HRX/IREE runtime are still required.
- **Research & references:** see [`docs/REFERENCES.md`](docs/REFERENCES.md) for the papers and open-source systems incorporated into this engine (including `Halogen` `FP8G` PLE, `CIRU` `nobin0` radix Top-K, `ALDRISE` 4-bit Lloyd-Max PLE & `Dual-SAM`, `plasm` 2-bit LM screening, `Gated DeltaNet` / `TreeWY`, `QTIP`/`QuIP#`/`CurveTQ`, `SGLang` radix caching, and `ROCm/hrx-system` / `FastFlowLM`).
