# HTR-XDNA Server

### Blazing fast. Zero GPU. No XRT.

**Over 7,000 tok/s prefill. Up to 154.6 tok/s speculative decode. Your GPU stays free.**

Built for AMD Strix Halo: an independent serving engine powered by HTR quantization and the native HRX / IREE XDNA runtime. See the benchmark table below for model-specific results and workload conditions.

**Zero-GPU, OpenAI-compatible Multimodal & Decisions API inference server for AMD XDNA2 (Strix Halo) NPUs**, powered by the **HTR `SO4-3.00` (3.000 BPW)** trellis codec.

Run fast local text, vision, video, speech (in/out), tool calling, and zero-token Decisions API models **100% on the 32-core XDNA2 NPU + Zen 5 CPU** — **without touching the iGPU (`/dev/kfd`, `/dev/dri`, ROCm)** — so your Radeon 8060S stays 100% free for heavy vLLM / diffusion / graphics workloads.

- **Quantizer & Codec (`SO4-3.00`):** [`HawgAuto/HTR`](https://github.com/HawgAuto/HTR) (`htr/xdna_so4.py`, [`docs/XDNA_SO4.md`](https://github.com/HawgAuto/HTR/blob/main/docs/XDNA_SO4.md))
- **Pre-Quantized Checkpoints on Hugging Face:**
  - [`hstolte/Qwen4-35B-A3B-HTR-SO4`](https://huggingface.co/hstolte/Qwen4-35B-A3B-HTR-SO4) — 40L hybrid GDN + QSA sparse-attention 256xTop-8 MoE (`Qwen/Qwen4-35B-A3B`, `SO4-K5.0` backbone + `SO4-K3.0` routed MoE), Native MTP + NVMe-streamed 40.96 GB BF16 PLE (`16.04 GB` active / `16.25 GiB` live PSS, Apache-2.0)
  - [`hstolte/Inkling-2-Mini-HTR-SO4`](https://huggingface.co/hstolte/Inkling-2-Mini-HTR-SO4) — 48L looped 128xTop-8 sparse MoE (`thinkingmachines/Inkling-2-Mini`), Reasoning (`<think>`) + Tool Calling (`~10.6 GiB`, Apache-2.0)
  - [`hstolte/LFM3-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-Omni-2B-HTR-SO4) — Vision + Video + Audio In/Out (24 kHz WAV) + Tool Calling (`~2.15 GB`)
  - [`hstolte/LFM3-1.7B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-1.7B-HTR-SO4) — Reasoning (`<think>`) + Tool Calling (`~1.13 GB`)
  - [`hstolte/d1-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/d1-Omni-2B-HTR-SO4) — System One / Jev Decisions API (`/api/v1/decide`) with text, JSON, vision `box`, and native audio (`~1.72 GB`)

---

## Highlights

- **Fully independent of XRT:** No XRT libraries, SDK, or command-line tools in the serving path. The native C HAL uses the HRX / IREE XDNA runtime and `libamdf` to reach the Linux `amdxdna` driver. No GPU runtime required.

- **Blazing-fast inference on stock `Power Mode: Default`:** Over **`7,000 tok/s`** prefill (`M=1024`), **`65–72 tok/s`** single-sequence decode (`M=1`), **`73–155 tok/s`** lossless speculative decode (`M=8` n-gram + lookahead), and **`269.5 tok/s`** aggregate continuous batching (`B=8`).
- **3.000 BPW `SO4-3.00` Hardware-Native Codec:** `L=11` (`2,048`-state, `16 KiB`) `vldb.4x32` LUT + explicit sign separation + both-side RHT-128 + unified decode/prefill AIE2P weight slab (`weights_so4.bin`).
- **Paged INT8 KV Cache (`--kv-dtype int8`, default):** **`1.91x` smaller KV RAM** (`188.7 KiB/block` vs `360 KiB/block` BF16; `32,768` cached tokens in `~377 MiB`) with **`-0.0011` PPL delta** (`cos = 0.999632`) and `0.00e+00` prefix-share / batch parity.
- **Zero-Copy 16-Token Radix Prefix Caching:** Shares both paged KV blocks AND `639 KiB` hybrid ShortConv state snapshots across turns, including SHA-256-tagged multimodal vision/video/audio blocks.
- **Full Multimodal Omni Runtime (Zero GPU):** Standalone PyTorch CPU BF16 encoders/decoders (zero `trust_remote_code`) for images, videos (+ soundtrack), 16 kHz audio input, and 24 kHz WAV speech output (`modalities: ["text", "audio"]`).
- **Native Decisions API (`POST /api/v1/decide`):** Implements the [TypeSafe / Jev Decisions API](https://jevtypesafeai.com/decision-api) over `d1-Omni-2B` using native C bidirectional `"set"` full-attention (`so4_engine_d1_forward`, `output_tokens = 0`) for parallel `choice`, `score`, `noul`, `text` / `number` JSON-pointer extraction, `multiple`, `estimate`, vision `box` grounding, and native audio classification in **`~36 ms/decision`**.
- **Sub-Second & 1 ms Three-Way Hot-Swap:** Persistent shared XDNA2 context + cached AIE2P ELFs support both **Low-RAM Warm-Swap** (`--max-resident 1 --preload-all`, **`~235–315 ms`**, `4.47 GiB` RSS, single NPU weight slab + KV pool) and **Instant Resident Pool** (`--max-resident 3 --preload-all`, **`1.0–1.2 ms`**, `5.36 GiB` RSS, preserves Radix Prefix Caches across swaps).
- **Wave 74 Hybrid GDN + QSA Sparse MoE Engine (`Qwen4-35B-A3B`, 40L 256xTop-8 MoE + PLE + Native MTP):** Dual-LUT `SO4-K5.0` backbone + `SO4-K3.0` 256x routed MoE (100% backward-compatible with pure `SO4-3.00`), 1-thread `io_uring` `QD=256` NVMe-streamed 40.96 GB BF16 PLE + bounded `2 GiB` O(1) hot-row LRU cache (`libqwen4_ple_ssd.so`), 0-barrier hybrid NPU‖CPU decode & batched prefill (`sc_qkvz` CCD-local NT unpack, zero-`K_tile` sparse QSA, BF16 GDN Gram), Native MTP + stacked lossless N-gram speculation, and server RAG burst coalescing — `LOADED_PSS = 16.25 GiB` (`15.34 GiB` K3), **`1,875.7 tok/s`** `PF3584` / **`1,829.8 tok/s`** cold 3.86K RAG prefill, **`44.2 tok/s`** `B=1` base (`60.4 tok/s` K3), **`71.4 tok/s`** multi-turn chat (`89.6–92.2 tok/s` K3 MTP `K=3`), **`137.6 tok/s`** stacked N-gram+MTP code edit, **`141.4 tok/s`** `B=4`, **`171.9 tok/s`** `B=4` Multi-Slot MTP, and **`228.2 tok/s`** `B=8` (`0.000e+00` `B=4` symmetry).
- **Wave 6 Sparse MoE Engine (`Inkling-2-Mini`, 48L Looped 128xTop-8 MoE):** Zero-copy on-NPU `SO4-3.00` prefill MoE (`so4_pf256`/`so4_pf512` with `srs_shift=5`), column-blocked BF16 `MessageGate` + L1D-resident BF16 `BlockAttnRes`, 2MB-hugepage symmetric INT8 KV cache (`vpdpbusd`, `3.14 GiB` for 32K tokens), and **True Multi-Slot Batched Prefill** (`2.26x` faster `8x64` burst, **`722.0 tok/s`** cold prefill at `N=1,879`, **`52.3 tok/s`** lossless `Spec M=8`, **`59.2 tok/s`** `B=8` E2E, `cos = 0.996785`).

---

## Benchmarks (AMD Strix Halo, Stock `Power Mode: Default`, Zero GPU)

| Model | Weight Size | Prefill `M=1024` | Decode `M=1` | Lossless Spec `M=8` | WikiText-2 PPL (Post-1K) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`LFM3-1.7B` (`SO4-3.00`)** | `1.13 GB` | **`7,175 tok/s`** | **`67.0 tok/s`** | **`73.0 tok/s`** | **`10.9968`** | Thinking (`<think>`) + Tool Calling |
| **`LFM3-Omni-2B` (`SO4-3.00`)** | `2.15 GB` | **`7,037 tok/s`** | **`71.5 tok/s`** | **`154.6 tok/s`** | `14.13` | Vision + Video + Audio In/Out (24 kHz WAV) |
| **`d1-Omni-2B` (`SO4-3.00`)** | `1.72 GB` | **`7,062 tok/s`** | **`72.2 tok/s`** | — | — | `36.2 ms/decision`, Vision `box` IoU `0.87`, `output_tokens=0` |
| **`Qwen4-35B-A3B` (`SO4-K5bb-K3moe`, Wave 74)** | `16.04 GB` active (+`41 GB` NVMe PLE) | **`1,875.7 tok/s`** (`PF3584`) / **`1,829.8 tok/s`** (3.86K RAG) | **`44.2 tok/s`** (`60.4` K3) | **`71.4 tok/s`** (chat MTP) / **`137.6 tok/s`** (stacked) | **`WT2 6.921`** (`KL 0.0984`) | 40L GDN+QSA 256xTop-8 MoE, `16.25 GiB` PSS, `B=4 141.4` / `B=4 MTP 171.9` / `B=8 228.2 tok/s`, exact RAG |
| **`Inkling-2-Mini` (`SO4-3.00`, Wave 6)** | `10.6 GiB` | **`722.0 tok/s`** (`N=1,879` HTTP) | **`20.3–23.6 tok/s`** | **`52.3 tok/s`** | `cos = 0.9968` | 48L looped 128xTop-8 MoE, INT8 KV (`3.14 GiB`/32K), `B=8` `59.2 tok/s` E2E, `102.6 ms` warm repeat |

- **Continuous Batching (`B=8` concurrent streams, `LFM3-Omni-2B`):** `269.5 tok/s` aggregate decode throughput.
- **KV Cache Compression (`--kv-dtype int8` vs `bf16`):** `3.7199` vs `3.7211` PPL (`Δ = -0.0011`), `1.91x` less KV RAM.
- **Zero iGPU footprint:** Server enforces `ROCR_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""` before importing PyTorch.

---

## Quick Start

### 1. Prerequisites

- **Hardware:** AMD Ryzen AI Max / Strix Halo (32-core XDNA2 / AIE2P NPU) with the Linux `amdxdna` driver (`/dev/accel/accel0`).
- **Runtime dependency:** [`hrx-loom`](https://github.com/ROCm/hrx-system) / IREE XDNA runtime providing `libiree.so` and IREE runtime C headers (`iree/hal/api.h`) to build `libxdna_hal.so`.
  - Pre-compiled AIE2P `.xdna` ELF kernels for all shipped LFM3 and Inkling-2-Mini shapes are **already bundled** in `kernels/so4/`, `kernels/i8/`, and `kernels/inkling2/` — you do **not** need `loom-compile` just to serve!
- **System tools:** `gcc` (with AVX-512 + OpenMP), Python 3.10+, and `ffmpeg` (optional fallback for exotic audio/video containers).

### 2. Clone, Install, and Build `libxdna_hal.so`

```bash
git clone https://github.com/HawgAuto/HTR-xdna-server.git
cd HTR-xdna-server

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Point to your IREE headers & libiree.so (auto-detected if in .venv/bin or ./hrx-headers)
IREE_HEADERS_DIR=/path/to/iree/runtime/src \
LIBIREE_PATH=/path/to/libiree.so \
bash scripts/build_hal.sh

# Optional: build the native Qwen4-35B-A3B Wave 74 engine (libqwen4_ple_ssd.so + libqwen4_so4.so)
bash scripts/build_qwen4.sh

# Optional: build the native Inkling-2-Mini Wave 6 MoE engine (libinkling2_so4.so)
bash scripts/build_inkling2.sh
```

### 3. Download Pre-Quantized `HTR-SO4` Models

```bash
# Download all 3 LFM3 models (or pass: omni | 1.7b | d1 | inkling2)
bash scripts/download_models.sh all
bash scripts/download_models.sh inkling2
```

Or download individually via Hugging Face CLI:

```bash
hf download hstolte/Qwen4-35B-A3B-HTR-SO4  --local-dir models/Qwen4-35B-A3B-HTR-SO4
hf download hstolte/LFM3-Omni-2B-HTR-SO4   --local-dir models/LFM3-Omni-2B-HTR-SO4
hf download hstolte/LFM3-1.7B-HTR-SO4      --local-dir models/LFM3-1.7B-HTR-SO4
hf download hstolte/d1-Omni-2B-HTR-SO4     --local-dir models/d1-Omni-2B-HTR-SO4
hf download hstolte/Inkling-2-Mini-HTR-SO4 --local-dir models/Inkling-2-Mini-HTR-SO4
```

### 4. Start the Server

```bash
# LFM3 / d1 (Low-RAM fast warm-swap: ~235–315 ms, ~4.5 GiB RSS, single NPU slab):
python3 openai_server.py \
  --host 0.0.0.0 \
  --port 8098 \
  --model LFM3-Omni-2B \
  --kv-dtype int8 \
  --kv-blocks 2048 \
  --max-resident 1 \
  --preload-all

# Or instant 1 ms resident pool (~5.4 GiB RSS, keeps all 3 prefix caches hot):
# python3 openai_server.py --model LFM3-Omni-2B --kv-dtype int8 --max-resident 3 --preload-all

# Qwen4-35B-A3B Wave 74 (default lightweight co-resident subagent, ~16–21 GiB RAM, zero GPU):
MODEL_DIR="$PWD/models/Qwen4-35B-A3B-HTR-SO4" bash scripts/serve-qwen4-8102.sh

# Optional: Ultra-lean sidecar (~15–17 GiB) alongside a 90+ GiB GPU model:
# MAX_SEQ=16384 MAX_BATCH=2 PLE_CACHE_MB=1024 PREFIX_CACHE_MB=1024 \
#   MODEL_DIR="$PWD/models/Qwen4-35B-A3B-HTR-SO4" bash scripts/serve-qwen4-8102.sh --default-thinking --reasoning-effort high

# Optional: Heavy 128K long-context / Shared-RAG profile (~28–32 GiB):
# MAX_SEQ=131072 MAX_BATCH=4 PLE_CACHE_MB=2048 PREFIX_CACHE_MB=8192 \
#   MODEL_DIR="$PWD/models/Qwen4-35B-A3B-HTR-SO4" bash scripts/serve-qwen4-8102.sh --default-thinking --reasoning-effort high

# Inkling-2-Mini Wave 6 (48L looped 128xTop-8 MoE, INT8 KV, batched multi-slot prefill):
ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
python3 src/inkling2_server.py \
  --host 0.0.0.0 \
  --port 8101 \
  --model-dir models/Inkling-2-Mini-HTR-SO4 \
  --repo-root . \
  --max-seq 8192 \
  --kv-blocks 2048 \
  --max-batch 8
```

Check health:

```bash
curl -s http://localhost:8098/health | jq .
curl -s http://localhost:8102/health | jq .
```

### 5. Qwen4-35B-A3B Serving Profiles & Memory Levers

`Qwen4-35B-A3B-HTR-SO4` is built to sit as a **lightweight zero-GPU NPU subagent alongside a primary GPU model** on unified-memory AMD Strix Halo hosts. `scripts/serve-qwen4-8102.sh` ships with a compact default profile (`~16.25 GiB` loaded, `~19–21 GiB` warm, leaving **~100+ GiB** free for a GPU model on 128 GB Strix Halo), and scales smoothly with env vars:

| Profile | Launch Env / Flags | Live Host RAM (`PSS`) | Best For |
|---|---|---:|---|
| **Ultra-Lean Subagent** | `MAX_SEQ=16384 MAX_BATCH=2 PLE_CACHE_MB=1024 PREFIX_CACHE_MB=1024` | **`~15–17 GiB`** | Co-serving alongside a heavy 90–100 GiB GPU model (e.g., Q8_0 / large MoE) |
| **Balanced Default (`serve-qwen4-8102.sh`)** | `MAX_SEQ=8192 MAX_BATCH=8 PLE_CACHE_MB=2048 PREFIX_CACHE_MB=3072` | **`~16–21 GiB`** | Fast daily-driver subagent + concurrent tool/coding workers with 100+ GiB left for GPU |
| **32K Agent / Multi-Slot** | `MAX_SEQ=32768 MAX_BATCH=8 PLE_CACHE_MB=2048 PREFIX_CACHE_MB=4096` | **`~20–24 GiB`** | Parallel multi-turn tool-use / coding agents (`B=8` continuous batching) |
| **Heavy 128K Long-Context / RAG** | `MAX_SEQ=131072 MAX_BATCH=4 PLE_CACHE_MB=2048 PREFIX_CACHE_MB=8192` | **`~28–32 GiB`** | 100K+ document RAG & Shared-RAG burst coalescing (`4×128K` active slots) |

- **`MAX_SEQ` (`--max-seq`) / `MAX_BATCH` (`--max-batch`):** Control per-slot context length and max concurrent slots (KV/GDN slot memory scales with both).
- **`PREFIX_CACHE_MB` (`--prefix-cache-mb`):** Zero-copy multi-turn / Shared-RAG KV prefix cache RAM cap (`3072` MiB default; `1024` MiB for lean sidecar, `8192` MiB for 100K RAG).
- **`PLE_CACHE_MB` (`--ple-cache-mb`):** Hot-row RAM LRU cache fronting the `40.96 GB` NVMe-streamed BF16 PLE table (`2048` MiB default; `512`–`1024` MiB keeps footprint tight).
- **`--default-thinking --reasoning-effort high`:** Optional extra args for Qwen4 Thinking Mode (`<think>`) by default (`temperature=1.0`, `top_p=0.95`, `top_k=20`).
- **Built-in Zero-GPU Vision (`vision_bf16.safetensors`, `852 MiB`):** Auto-detected and lazy-loaded on CPU (`0 B` extra RAM for text-only serving!) with full interleaved 3D mRoPE (`[11, 11, 10]`) and SHA-256 image prefix caching (`--vision-max-pixels`, `--preload-vision`, `--no-vision`).
- **`OMP_NUM_THREADS` / `GOMP_SPINCOUNT`:** Tune CPU helper threads (`16` default) and OpenMP spin-wait (`300000` default; lower to `0` or pair with `boost=0` for cooler, quieter co-serving alongside an active GPU model).

---

## API Examples

### OpenAI Chat Completions (Text, Streaming, Tools & `<think>`)

```bash
curl -s http://localhost:8098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM3-1.7B",
    "messages": [{"role": "user", "content": "What is the weather in Austin?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
      }
    }],
    "max_tokens": 128
  }' | jq .
```

### Multimodal Chat (Vision + 24 kHz WAV Speech Output)

```bash
curl -s http://localhost:8098/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM3-Omni-2B",
    "modalities": ["text", "audio"],
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "Describe this image in one short sentence."}
      ]
    }],
    "max_tokens": 128
  }' | jq '{text: .choices[0].message.content, audio_bytes: (.choices[0].message.audio.data | length)}'
```

### Decisions API (`POST /api/v1/decide` — Auto Hot-Swaps to `d1-Omni-2B`)

Compatible with the [TypeSafe / Jev Decisions API](https://jevtypesafeai.com/decision-api) (`POST /api/v1/decide`, `/v1/decide`, `/v1/decisions`, and `/api/v1/decide/batch`). Supports `choice`, `score`, `noul` (boolean confidence), `text` / `number` JSON-pointer extraction, `multiple`, `estimate`, vision `box` localization (`assets`), and native audio (`media`) with **`output_tokens: 0`**:

```bash
curl -s http://localhost:8098/api/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "model": "jev-latest",
    "state": {
      "customer": "Ada Lovelace",
      "amount_due": 1450,
      "ticket": "Double-charged $1,450 on enterprise invoice — please refund urgently!"
    },
    "questions": {
      "department": {
        "type": "choice",
        "instructions": "Which department should handle this ticket?",
        "criteria": {"billing": "Payment/invoice refunds", "sales": "Purchasing", "technical": "Bugs/outages"}
      },
      "urgency": {
        "type": "score",
        "instructions": "Rate the customer urgency level.",
        "legend": ["Low", "Moderate", "Critical"]
      },
      "is_urgent": {"type": "noul", "instructions": "Does this ticket require immediate escalation?"},
      "customer":  {"type": "text", "instructions": "Extract the customer name"},
      "amount":    {"type": "number", "instructions": "Extract the disputed dollar amount"}
    }
  }' | jq .
```

---

## Supporting Other Models (Beyond LFM3)

Want to run **your own model** (another LFM hybrid, or a pure Transformer like **Qwen3**, **Llama-3**, **Mistral**, **Gemma-3**, or **SmolLM2**) on the XDNA2 NPU?

The `SO4-3.00` quantizer, AIE2P GEMM kernel generators, INT8 paged KV cache, and OpenAI server are designed to be straightforward to extend:

1. **Quantize on CPU with [`HawgAuto/HTR`](https://github.com/HawgAuto/HTR):**
   `htr-quantize-xdna` already understands both LFM (`operator_norm`, `feed_forward.w1/w2/w3`) and standard Hugging Face Transformer weights (`input_layernorm`, `mlp.gate_proj/up_proj/down_proj`, optional `q_norm`/`k_norm`), producing a self-contained checkpoint directory:
   ```bash
   htr-quantize-xdna \
     --model /path/to/YourModel \
     --out /path/to/YourModel-HTR-SO4 \
     --calib /path/to/wiki.train.raw \
     --export-unified
   ```
2. **Compile any new `(N, K)` kernel shapes:**
   If your model introduces `(N, K)` matrix shapes not already in `kernels/so4/` or `kernels/i8/` (must satisfy `N % 512 == 0, K % 256 == 0`), generate and compile them in ~1–2 minutes using the bundled generators in `kernels/generators/` (`gen_so4_decode_32t.py`, `gen_so4_prefill_m512_v2.py`, `gen_so4_prefill_m256.py`, `gen_i8_prefill_128.py`).
3. **Boot directly with `--model-dir`:**
   ```bash
   python3 openai_server.py --model-dir /path/to/YourModel-HTR-SO4 --kv-dtype int8
   ```

See **[`docs/ADDING_MODELS.md`](docs/ADDING_MODELS.md)** for the full step-by-step bring-up guide, manifest shape-check script, alignment padding tips, and the exact checklist for non-LFM architectures (no QK-norm, QKV bias, GeGLU, custom chat templates, and custom multimodal towers).

---

## Repository Layout

| Path | Description |
|---|---|
| `openai_server.py` | Top-level server launcher (`--host`, `--port`, `--model`, `--models-dir`, `--model-dir`, `--kv-dtype`) |
| `src/xdna_hal.c`, `src/lfm3_so4_engine.c`, `src/xdna_combined.c` | Native C XDNA2 HAL + SO4-3.00 engine (paged INT8/BF16 KV pool, continuous batching, `d1` bidirectional attention, AVX-512 attention & conv) |
| `src/engine_scheduler.py` | Continuous batching scheduler, zero-copy 16-token radix prefix cache, lossless `M=8` spec decode, 3-way hot-swap |
| `src/omni_runtime.py` | Standalone zero-GPU CPU BF16 vision, video, audio-in, and 24 kHz WAV speech-out runtime |
| `src/d1_decision_runtime.py` | Native System One / Jev Decisions API runtime (`choice`, `score`, `noul`, `text`, `number`, `multiple`, `estimate`, `box`) |
| `src/chat_protocol.py` | LFM3 prompt builder, multimodal placeholder expansion, streaming `<think>` & `<tool_call>` parser |
| `src/so4_runner.py` | Low-level NPU engine loader, benchmark & perplexity runner |
| `src/qwen4_so4_engine.c`, `src/qwen4_ple_ssd.c`, `src/qwen4_runner.py`, `src/qwen4_server.py` | Wave 74 Qwen4-35B-A3B hybrid GDN+QSA 256xTop-8 MoE engine (`SO4-K5bb-K3moe` & `SO4-3.00`), `io_uring` NVMe SSD PLE + 2 GiB LRU cache, Native MTP + stacked N-gram spec decode, OpenAI server |
| `src/quantize_qwen4_so4.py`, `src/quantize_qwen4_mtp_so4.py`, `scripts/build_qwen4.sh`, `scripts/serve-qwen4-8102.sh`, `kernels/qwen4/` | Qwen4-35B-A3B SO4-3.00 & Native MTP quantizers, build/serve scripts, and pre-compiled AIE2P `.xdna` kernels |
| `src/inkling2_so4_engine.c`, `src/inkling2_runner.py`, `src/inkling2_server.py` | Wave 6 Inkling-2-Mini engine (48L looped 128xTop-8 MoE, on-NPU SO4 MoE prefill, INT8 KV `vpdpbusd`, column-blocked MessageGate, BF16 BlockAttnRes, multi-slot batched prefill, OpenAI server) |
| `src/quantize_inkling2_so4.py`, `src/inkling2_pack.c`, `src/precompute_inkling2_wsum.c` | SO4-3.00 quantizer, unified slab packer, and VNNI row-sum precomputer for Inkling-2-Mini |
| `kernels/so4/`, `kernels/i8/`, `kernels/inkling2/` | Pre-compiled AIE2P `.xdna` ELF kernels for all shipped LFM3 and Inkling-2-Mini shapes |
| `kernels/generators/` | AIE2P kernel generators for compiling new `(N, K)` matrix shapes |
| `scripts/build_hal.sh`, `scripts/build_inkling2.sh`, `scripts/download_models.sh` | Build and model-download helper scripts |
| `tests/test_openai_e2e.py`, `tests/test_decisions_e2e.py` | End-to-end HTTP test suites (multimodal, prefix cache, `B=8` batching, tools, Decisions API, 3-way hot-swap) |
| `docs/ADDING_MODELS.md` | Step-by-step guide to quantizing and bootstrapping other (non-LFM) models |

---

## Running the End-to-End Tests

With the server running on `http://127.0.0.1:8098`:

```bash
python3 tests/test_openai_e2e.py
python3 tests/test_decisions_e2e.py
```

---

## Built with HRX / Loom

**[HRX / Loom (`ROCm/hrx-system`)](https://github.com/ROCm/hrx-system)** is part of the tooling used to create HTR-XDNA Server: Loom compiles the AIE2P kernels, while its IREE-derived shared runtime and native AMD `libamdf` device layer underpin the XRT-free execution path. The `iree/` API names and `libiree.so` build dependency reflect that runtime lineage.

The shipped kernel binaries mean **Loom compilation is not required just to serve the bundled shapes**. The compatible runtime library, headers for building the HAL, and Linux `amdxdna` driver are still required: **XRT-free does not mean driver-free or dependency-free.** See the [upstream project](https://github.com/ROCm/hrx-system) and [Loom documentation](https://rocm.github.io/hrx-system/loom/) for the compiler and runtime tooling.

## License & Acknowledgments

- **Code in this repository:** [MIT License](LICENSE).
- **Model weights:** Published LFM3/d1 `hstolte/*-HTR-SO4` checkpoints are quantized derivatives of [LiquidAI](https://huggingface.co/LiquidAI) LFM3 models (subject to **LFM Open License v1.0**); [`hstolte/Inkling-2-Mini-HTR-SO4`](https://huggingface.co/hstolte/Inkling-2-Mini-HTR-SO4) is a quantized derivative of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (**Apache License 2.0**); [`hstolte/Qwen4-35B-A3B-HTR-SO4`](https://huggingface.co/hstolte/Qwen4-35B-A3B-HTR-SO4) is a quantized derivative of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (**Apache License 2.0**).
- Built on **[`HawgAuto/HTR`](https://github.com/HawgAuto/HTR)** (`SO4-3.00` trellis codec), AMD `amdxdna`, and the **[HRX / Loom](https://github.com/ROCm/hrx-system)** compiler and IREE-derived runtime.
