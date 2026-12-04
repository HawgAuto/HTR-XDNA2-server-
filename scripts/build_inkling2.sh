#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f "$ROOT_DIR/libxdna_hal.so" ]]; then
  echo "ERROR: libxdna_hal.so not found in $ROOT_DIR. Run scripts/build_hal.sh first." >&2
  exit 1
fi

echo "Building libinkling2_so4.so (Wave 6: on-NPU SO4 MoE, INT8 KV, BF16 BAR/MG, batched prefill)..."
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wno-unused-function \
  -o "$ROOT_DIR/libinkling2_so4.so" \
  "$ROOT_DIR/src/inkling2_so4_engine.c" \
  -L"$ROOT_DIR" -lxdna_hal -lm \
  -Wl,-rpath,'$ORIGIN'

echo "Building libinkling2_pack.so and libinkling2_wsum.so..."
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wno-unused-function \
  -o "$ROOT_DIR/libinkling2_pack.so" \
  "$ROOT_DIR/src/inkling2_pack.c" -lm
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wno-unused-function \
  -o "$ROOT_DIR/libinkling2_wsum.so" \
  "$ROOT_DIR/src/precompute_inkling2_wsum.c" -lm

echo "Built Inkling-2-Mini libraries:"
ls -lh "$ROOT_DIR"/libinkling2_*.so
