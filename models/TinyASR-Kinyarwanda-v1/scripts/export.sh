#!/usr/bin/env bash
# export.sh CHECKPOINT.pt exports/NAME.tzf.gz   -> INT4 runtime model
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
V5_LANGS=ro,sq V5_OWN_PIECES=ro,sq $PY "$TRAIN/export_tzf_zapformer.py" "$1" vendor/tinyasr/checkpoints/float32/ro-sq/tokenizer "${2%.gz}" --int4 1 --int8 0
gzip -9 -n -f "${2%.gz}" && gzip -t "$2" && ls -la "$2"
