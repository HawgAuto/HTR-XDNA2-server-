# Other models

These models ship with the server alongside Qwen4. Their numbers below were measured earlier than the Qwen4 numbers in [QWEN4.md](QWEN4.md) and have **not been re-run** for this revision. They are kept per model and are not comparable to Qwen4 figures (different sizes, different harness).

## Summary

| Model | Weights | Prefill (M=1024) | Decode (M=1) | Lossless speculative (M=8) | Notes |
|---|---:|---:|---:|---:|---|
| LFM3-1.7B (`SO4-3.00`) | 1.13 GB | 7,175 tok/s | 67.0 tok/s | 73.0 tok/s | Thinking (`<think>`) and tool calling. WikiText-2 PPL 10.9968 |
| LFM3-Omni-2B (`SO4-3.00`) | 2.15 GB | 7,037 tok/s | 71.5 tok/s | 154.6 tok/s | Vision, video, audio in, 24 kHz WAV speech out. WikiText-2 PPL 14.13 |
| d1-Omni-2B (`SO4-3.00`) | 1.72 GB | 7,062 tok/s | 72.2 tok/s | n/a | Decisions API, 36.2 ms per decision, vision `box` IoU 0.87, zero output tokens |
| Inkling-2-Mini (`SO4-3.00`) | 10.6 GiB | 722.0 tok/s (N=1,879, over HTTP) | 20.3–23.6 tok/s | 52.3 tok/s | 48-layer looped MoE (128 experts, top-8), INT8 KV 3.14 GiB per 32K tokens, B=8 gives 59.2 tok/s end to end, output cosine 0.9968 |

Measured on a Strix Halo machine at default power mode, zero GPU.

LFM3-Omni-2B with 8 concurrent streams reaches 269.5 tok/s aggregate decode.

## LFM3 / d1 features

- **Paged INT8 KV cache** (`--kv-dtype int8`, the default): 1.91x less KV memory than BF16 (188.7 KiB per block versus 360 KiB; 32,768 cached tokens in about 377 MiB). PPL 3.7199 versus 3.7211 for BF16 (delta -0.0011).
- **Radix prefix cache** with 16-token blocks. Shares KV blocks and 639 KiB hybrid ShortConv state snapshots across turns, including SHA-256-tagged vision, video and audio blocks.
- **Multimodal runtime** on CPU in BF16: images, video with soundtrack, 16 kHz audio input, 24 kHz WAV speech output (`"modalities": ["text", "audio"]`).
- **Decisions API** (`POST /api/v1/decide`) compatible with the [TypeSafe / Jev Decisions API](https://jevtypesafeai.com/decision-api), served by d1-Omni-2B.
- **Hot-swap between the three LFM3 models:** low-RAM warm swap (`--max-resident 1 --preload-all`) takes about 235–315 ms at 4.47 GiB RSS; the resident pool (`--max-resident 3 --preload-all`) swaps in 1.0–1.2 ms at 5.36 GiB RSS and keeps each model's prefix cache.

## Inkling-2-Mini features

On-NPU `SO4-3.00` MoE prefill, column-blocked BF16 `MessageGate`, L1D-resident BF16 `BlockAttnRes`, INT8 KV cache, and multi-slot batched prefill (an 8x64-token burst is 2.26x faster than serial).

## Download

```bash
bash scripts/download_models.sh all        # or: omni | 1.7b | d1 | inkling2

hf download hstolte/LFM3-Omni-2B-HTR-SO4   --local-dir models/LFM3-Omni-2B-HTR-SO4
hf download hstolte/LFM3-1.7B-HTR-SO4      --local-dir models/LFM3-1.7B-HTR-SO4
hf download hstolte/d1-Omni-2B-HTR-SO4     --local-dir models/d1-Omni-2B-HTR-SO4
hf download hstolte/Inkling-2-Mini-HTR-SO4 --local-dir models/Inkling-2-Mini-HTR-SO4
```

Build the engines you need after `scripts/build_hal.sh`:

```bash
bash scripts/build_inkling2.sh      # Inkling-2-Mini engine (libinkling2_so4.so)
```

## Run

LFM3 / d1 (low-RAM warm swap):

```bash
python3 openai_server.py --host 0.0.0.0 --port 8098 --model LFM3-Omni-2B \
  --kv-dtype int8 --kv-blocks 2048 --max-resident 1 --preload-all
# Instant resident pool (about 5.4 GiB RSS, keeps all three prefix caches hot):
#   python3 openai_server.py --model LFM3-Omni-2B --kv-dtype int8 --max-resident 3 --preload-all
```

Inkling-2-Mini:

```bash
ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
python3 src/inkling2_server.py --host 0.0.0.0 --port 8101 \
  --model-dir models/Inkling-2-Mini-HTR-SO4 --repo-root . \
  --max-seq 8192 --kv-blocks 2048 --max-batch 8
```

## API examples

Chat with tools (LFM3-1.7B):

```bash
curl -s http://localhost:8098/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "LFM3-1.7B",
  "messages": [{"role": "user", "content": "What is the weather in Austin?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "max_tokens": 128
}' | jq .
```

Image in, text and speech out (LFM3-Omni-2B):

```bash
curl -s http://localhost:8098/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "LFM3-Omni-2B",
  "modalities": ["text", "audio"],
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
    {"type": "text", "text": "Describe this image in one short sentence."}]}],
  "max_tokens": 128
}' | jq '{text: .choices[0].message.content, audio_bytes: (.choices[0].message.audio.data | length)}'
```

Decisions API (swaps to d1-Omni-2B automatically). It supports `choice`, `score`, `noul`, `text` / `number` extraction, `multiple`, `estimate`, vision `box`, and audio inputs, with `output_tokens: 0`:

```bash
curl -s http://localhost:8098/api/v1/decide -H "Content-Type: application/json" -d '{
  "model": "jev-latest",
  "state": {"customer": "Ada Lovelace", "amount_due": 1450,
            "ticket": "Double-charged $1,450 on enterprise invoice, please refund urgently!"},
  "questions": {
    "department": {"type": "choice", "instructions": "Which department should handle this ticket?",
                   "criteria": {"billing": "Payment/invoice refunds", "sales": "Purchasing", "technical": "Bugs/outages"}},
    "urgency": {"type": "score", "instructions": "Rate the customer urgency level.", "legend": ["Low", "Moderate", "Critical"]},
    "is_urgent": {"type": "noul", "instructions": "Does this ticket require immediate escalation?"},
    "customer": {"type": "text", "instructions": "Extract the customer name"},
    "amount": {"type": "number", "instructions": "Extract the disputed dollar amount"}}
}' | jq .
```

Health check: `curl -s http://localhost:8098/health | jq .`
