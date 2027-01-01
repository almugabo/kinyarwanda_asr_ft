#!/usr/bin/env bash
# Fine-tune ro-sq on Kinyarwanda. Labels use the "sq" slot, whose tokenizer splits Kinyarwanda least.
# Settings come from the environment: EXP, START, END, COOLDOWN, MAX_DUR, LR, SAVE_EVERY.
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
export V9_SPEED=${V9_SPEED:-0.9,1.1:0.5}
$PY "$TRAIN/run.py" --icefall-root "$ICEFALL_ROOT" --config "$TRAIN/recipes/zapformer_c6.json" \
  --exp-dir "exp/${EXP:-pilot}" --init "${INIT:-vendor/tinyasr/checkpoints/float32/ro-sq/model.safetensors}" \
  --tok-dir vendor/tinyasr/checkpoints/float32/ro-sq/tokenizer --mix "${MIX:-data/mix.json}" --dev data/cuts/valid.jsonl.gz \
  --langs ro,sq --gpus 0 --start-step "${START:-1000}" --end-step "${END:-7000}" --cooldown "${COOLDOWN:-1500}" \
  --lr-scale "${LR:-0.30}" --max-duration "${MAX_DUR:-300}" --save-every "${SAVE_EVERY:-500}" "$@"
