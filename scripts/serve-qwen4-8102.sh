#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROCR_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-10000}"
export OPENBLAS_NUM_THREADS=1
export PLE_GATHER_NOWAIT_MAX="${PLE_GATHER_NOWAIT_MAX:-256}"
export PLE_GATHER_SPIN_ITERS="${PLE_GATHER_SPIN_ITERS:-0}"
export PLE_GATHER_MAX_THREADS="${PLE_GATHER_MAX_THREADS:-16}"
export HTR_PLE_ROW_CACHE_BYTES="${HTR_PLE_ROW_CACHE_BYTES:-2147483648}"

exec python3 -u "$ROOT_DIR/src/qwen4_server.py" \
  --host 0.0.0.0 \
  --port "${PORT:-8102}" \
  --model-dir "${MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-HTR-SO4}" \
  --repo-root "$ROOT_DIR" \
  --max-seq "${MAX_SEQ:-8192}" \
  --max-batch "${MAX_BATCH:-8}" \
  --ple-cache-mb "${PLE_CACHE_MB:-2048}" \
  --prefix-cache-mb "${PREFIX_CACHE_MB:-3072}" \
  --lm-mode "${LM_MODE:-2}" \
  --kv-cache-dir "${KV_CACHE_DIR:-}" \
  --kv-cache-gb "${KV_CACHE_GB:-16.0}" \
  --photon-hops "${PHOTON_HOPS:-1}" \
  "$@"
