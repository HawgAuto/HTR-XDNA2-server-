#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$ROOT_DIR/models}"
TARGET="${1:-all}"

mkdir -p "$MODELS_DIR"

dl() {
  local repo="$1"
  local dir="$2"
  echo "=== Downloading $repo -> $MODELS_DIR/$dir ==="
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$MODELS_DIR/$dir"
  else
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$repo', local_dir='$MODELS_DIR/$dir')"
  fi
}

case "$TARGET" in
  all)
    dl "hstolte/LFM3-Omni-2B-HTR-SO4" "LFM3-Omni-2B-HTR-SO4"
    dl "hstolte/LFM3-1.7B-HTR-SO4"    "LFM3-1.7B-HTR-SO4"
    dl "hstolte/d1-Omni-2B-HTR-SO4"   "d1-Omni-2B-HTR-SO4"
    ;;
  omni)     dl "hstolte/LFM3-Omni-2B-HTR-SO4"   "LFM3-Omni-2B-HTR-SO4" ;;
  1.7b)     dl "hstolte/LFM3-1.7B-HTR-SO4"      "LFM3-1.7B-HTR-SO4" ;;
  d1)       dl "hstolte/d1-Omni-2B-HTR-SO4"     "d1-Omni-2B-HTR-SO4" ;;
  inkling2) dl "hstolte/Inkling-2-Mini-HTR-SO4" "Inkling-2-Mini-HTR-SO4" ;;
  *)
    echo "Usage: $0 [all|omni|1.7b|d1|inkling2]" >&2
    exit 1
    ;;
esac

echo "Done! Launch with: python3 openai_server.py --models-dir \"$MODELS_DIR\""
