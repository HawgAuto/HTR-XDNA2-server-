#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f "$ROOT_DIR/libxdna_hal.so" ]]; then
  echo "ERROR: libxdna_hal.so not found in $ROOT_DIR. Run scripts/build_hal.sh first." >&2
  exit 1
fi

echo "Building libqwen4_ple_ssd.so (NVMe SSD-offloaded BF16 PLE + bounded O(1) hot-row LRU cache)..."
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Werror -Wno-unused-function \
  -o "$ROOT_DIR/libqwen4_ple_ssd.so.tmp" \
  "$ROOT_DIR/src/qwen4_ple_ssd.c" -lm -lpthread
mv -f "$ROOT_DIR/libqwen4_ple_ssd.so.tmp" "$ROOT_DIR/libqwen4_ple_ssd.so"

echo "Building libqwen4_so4.so (Qwen4-35B-A3B XDNA2 NPU + Zen 5 AVX-512 SO4-3.00 + Native MTP engine)..."
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Werror -Wno-unused-function \
  -o "$ROOT_DIR/libqwen4_so4.so.tmp" \
  "$ROOT_DIR/src/qwen4_so4_engine.c" \
  -L"$ROOT_DIR" -lxdna_hal -lqwen4_ple_ssd -lm \
  -Wl,-rpath,'$ORIGIN'
mv -f "$ROOT_DIR/libqwen4_so4.so.tmp" "$ROOT_DIR/libqwen4_so4.so"

echo "Built Qwen4-35B-A3B libraries:"
ls -lh "$ROOT_DIR/libqwen4_ple_ssd.so" "$ROOT_DIR/libqwen4_so4.so"
