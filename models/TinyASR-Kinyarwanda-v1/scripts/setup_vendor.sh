#!/usr/bin/env bash
# Rebuild vendor/ (not in git): icefall and the TinyASR training code at the versions used, plus our patches.
# Run from anywhere; needs git, patch and the `hf` CLI (pip install huggingface_hub).
set -euo pipefail
cd "$(dirname "$0")/.."
ICEFALL_COMMIT=b7d623af542d6100cbe0e982bf69ca36dbc5fe83
TINYASR_REVISION=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
mkdir -p vendor

if [[ ! -d vendor/icefall ]]; then
  git clone https://github.com/k2-fsa/icefall.git vendor/icefall
  git -C vendor/icefall checkout "$ICEFALL_COMMIT"
  patch -p1 -d vendor/icefall < patches/icefall.patch
fi

if [[ ! -d vendor/tinyasr ]]; then
  hf download TelegramMessenger/TinyASR --revision "$TINYASR_REVISION" --local-dir vendor/tinyasr \
    --include "train/*" "checkpoints/float32/ro-sq/*" "models/ro-sq.tzf.gz" "models/silero_vad.onnx.gz" "LICENSE"
  patch -p1 -d vendor/tinyasr < patches/tinyasr.patch
fi

# k2 looks for libcudart.so; pip only ships libcudart.so.12 (see env.sh)
mkdir -p vendor/lib
ln -sfn ../../.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12 vendor/lib/libcudart.so
echo "vendor/ ready"
