#!/usr/bin/env bash
set -euo pipefail

export ROCR_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
unset OMP_PROC_BIND OMP_PLACES GOMP_SPINCOUNT OMP_WAIT_POLICY || true
export OPENBLAS_NUM_THREADS="1"
export LD_LIBRARY_PATH="/path/to/htr-xdna-server:${LD_LIBRARY_PATH:-}"

cd /path/to/htr-xdna-server
exec /usr/bin/python3 -u /path/to/htr-xdna-server/src/inkling2_server.py \
  --host 0.0.0.0 \
  --port 8101 \
  --model-dir /path/to/xdna-engine/models/Inkling-2-Mini-HTR-SO4 \
  --repo-root /path/to/htr-xdna-server \
  --max-seq 8192 \
  --kv-blocks 2048 \
  --max-batch 8
