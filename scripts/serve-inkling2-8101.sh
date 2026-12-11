#!/usr/bin/env bash
set -euo pipefail

export ROCR_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
unset OMP_PROC_BIND OMP_PLACES GOMP_SPINCOUNT OMP_WAIT_POLICY || true
export OPENBLAS_NUM_THREADS="1"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export LD_LIBRARY_PATH="$REPO:${LD_LIBRARY_PATH:-}"

cd "$REPO"
exec /usr/bin/python3 -u "$REPO"/src/inkling2_server.py \
  --host 0.0.0.0 \
  --port 8101 \
  --model-dir "${MODEL_DIR:?set MODEL_DIR}" \
  --repo-root "$REPO" \
  --max-seq 8192 \
  --kv-blocks 2048 \
  --max-batch 8
