#!/usr/bin/env bash
# Step 4: Fast 2,000-step pilot of TinyASR Kinyarwanda v2 (native rw tokenizer, 1,056 vocab).
# Keeps ../09_kinyarwanda_asr_iteration_07_tinyasr strictly read-only.
set -euo pipefail
V2_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
V1_ROOT=$(cd -- "$V2_ROOT/../../09_kinyarwanda_asr_iteration_07_tinyasr" && pwd)

# Reuse v1's Python venv + CUDA paths (read-only)
export LD_LIBRARY_PATH=$(printf '%s:' "$V1_ROOT"/.venv/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}
export PY="$V1_ROOT/.venv/bin/python"
export PYTHON="$PY"
export TRAIN="$V1_ROOT/vendor/tinyasr/train"
export ICEFALL_ROOT="$V1_ROOT/vendor/icefall"
export CUDA_HOME="$V1_ROOT/.venv/lib/python3.12/site-packages/nvidia/cuda_nvcc"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$CUDA_HOME/nvvm/lib64:$V1_ROOT/vendor/lib:$LD_LIBRARY_PATH"

export V5_LANGS=rw
export V5_OWN_PIECES=rw
export V5_TOK_SIZE=1024
export V9_SPEED=${V9_SPEED:-0.9,1.1:0.5}
export V9_BUFFER=${V9_BUFFER:-20000}

NAME=${NAME:-pilot_v2}
START=${START:-1000}
END=${END:-3000}
COOLDOWN=${COOLDOWN:-500}
SAVE_EVERY=${SAVE_EVERY:-500}
LR=${LR:-0.30}
MAX_DUR=${MAX_DUR:-300}
INIT=${INIT:-$V2_ROOT/exp/init/v2_warmstart.pt}
EXP_DIR="$V2_ROOT/exp/$NAME"
OUT_TZF="$V2_ROOT/exports/${NAME}_int4.tzf.gz"

mkdir -p "$V2_ROOT/logs" "$V2_ROOT/exports" "$V2_ROOT/exp"

if [[ "${1:-}" == "--dry-run" ]]; then
  "$PY" "$TRAIN/run.py" --icefall-root "$ICEFALL_ROOT" --config "$TRAIN/recipes/zapformer_c6.json" \
    --exp-dir "$EXP_DIR" --init "$INIT" --tok-dir "$V2_ROOT/tokenizer" \
    --mix "$V2_ROOT/data/mix_full.json" --dev "$V2_ROOT/data/cuts/valid.jsonl.gz" \
    --langs rw --gpus 0 --start-step "$START" --end-step "$END" --cooldown "$COOLDOWN" \
    --lr-scale "$LR" --max-duration "$MAX_DUR" --save-every "$SAVE_EVERY" --dry-run
  exit 0
fi

echo "[$(date '+%F %T')] Starting $NAME ($START -> $END, lr=$LR, max_dur=$MAX_DUR)"
"$PY" "$TRAIN/run.py" --icefall-root "$ICEFALL_ROOT" --config "$TRAIN/recipes/zapformer_c6.json" \
  --exp-dir "$EXP_DIR" --init "$INIT" --tok-dir "$V2_ROOT/tokenizer" \
  --mix "$V2_ROOT/data/mix_full.json" --dev "$V2_ROOT/data/cuts/valid.jsonl.gz" \
  --langs rw --gpus 0 --start-step "$START" --end-step "$END" --cooldown "$COOLDOWN" \
  --lr-scale "$LR" --max-duration "$MAX_DUR" --save-every "$SAVE_EVERY" \
  --keep-last-k 1000 "$@"

echo "[$(date '+%F %T')] Averaging last 4 checkpoints..."
rm -f "$EXP_DIR/avg.pt"
"$PY" "$TRAIN/checkpoint.py" \
  $(for k in 3 2 1 0; do echo "$EXP_DIR/checkpoint-$((END - k * SAVE_EVERY)).pt"; done) \
  --output "$EXP_DIR/avg.pt" --step "$END"

echo "[$(date '+%F %T')] Exporting INT4 TZF7 -> $OUT_TZF"
rm -f "$OUT_TZF" "${OUT_TZF%.gz}"
V5_LANGS=rw V5_OWN_PIECES=rw V5_TOK_SIZE=1024 \
  "$PY" "$TRAIN/export_tzf_zapformer.py" "$EXP_DIR/avg.pt" "$V2_ROOT/tokenizer" "${OUT_TZF%.gz}" \
  --langs rw --tok-size 1024 --own-pieces rw --int4 1 --int8 0
gzip -9 -n -f "${OUT_TZF%.gz}" && gzip -t "$OUT_TZF"
ls -lh "$OUT_TZF"
echo "[$(date '+%F %T')] DONE $NAME"
