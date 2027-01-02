#!/usr/bin/env bash
# Resumable, extendable full training pipeline for TinyASR Kinyarwanda v2
# (native rw BPE 1,024 tokenizer, 1,056 vocab, warm-started from v1).
#
#   1-pass (default):
#     bash v2/scripts/run_full_v2.sh
#
#   Crash-safe resume (exact same command!):
#     bash v2/scripts/run_full_v2.sh
#
#   Extend from pre-cooldown checkpoint to 2 or 3 passes:
#     NAME=full_v2_2pass FROM=v2/exp/full_v2_1pass/checkpoint-16500.pt END=37000 \
#       bash v2/scripts/run_full_v2.sh
#
#   Optional HF Space sync for Trackio:
#     TRACKIO_SPACE=almugabo/tinyasr-rw-v2 bash v2/scripts/run_full_v2.sh
set -euo pipefail

V2_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
V1_ROOT=$(cd -- "$V2_ROOT/../../09_kinyarwanda_asr_iteration_07_tinyasr" && pwd)

# Reuse v1's venv + CUDA paths (strictly read-only)
export LD_LIBRARY_PATH=$(printf '%s:' "$V1_ROOT"/.venv/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}
export PY="$V1_ROOT/.venv/bin/python"
export PYTHON="$PY"
export RT_PY="$V1_ROOT/.venv-runtime/bin/python"
export TK_PY="$V2_ROOT/.venv-trackio/bin/python"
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

NAME=${NAME:-full_v2_1pass}
START_DEFAULT=${START_DEFAULT:-1000}
END=${END:-19000}
COOLDOWN=${COOLDOWN:-2500}
SAVE_EVERY=${SAVE_EVERY:-500}
QAT_STEPS=${QAT_STEPS:-1500}
LR=${LR:-0.30}
MAX_DUR=${MAX_DUR:-300}
QAT_LR=${QAT_LR:-0.105}
QAT_MAX_DUR=${QAT_MAX_DUR:-250}
FROM=${FROM:-}
INIT=${INIT:-$V2_ROOT/exp/init/v2_warmstart.pt}
MIX=${MIX:-$V2_ROOT/data/mix_full.json}
DEV=${DEV:-$V2_ROOT/data/cuts/valid.jsonl.gz}
TRACKIO_PROJECT=${TRACKIO_PROJECT:-tinyasr-kinyarwanda-v2}
TRACKIO_SPACE=${TRACKIO_SPACE:-}

EXP_DIR="$V2_ROOT/exp/$NAME"
QAT_DIR="$V2_ROOT/exp/${NAME}_qat"
OUT_TZF="$V2_ROOT/exports/${NAME}_int4.tzf.gz"
FLOAT_LOG="$V2_ROOT/logs/${NAME}_float.log"
QAT_LOG="$V2_ROOT/logs/${NAME}_qat.log"
TK_LOG="$V2_ROOT/logs/${NAME}_trackio.log"
STOP_FILE="$V2_ROOT/logs/${NAME}.trackio_stop"
EVAL_DIR="$V2_ROOT/results/${NAME}_int4"

mkdir -p "$V2_ROOT/logs" "$V2_ROOT/exports" "$V2_ROOT/exp" "$V2_ROOT/results"

# Lock to avoid accidental double launch
exec 9> "$V2_ROOT/logs/${NAME}.lock"
flock -n 9 || { echo "$NAME is already running!" >&2; exit 1; }

# Start Trackio watcher sidecar cleanly
rm -f "$STOP_FILE"
TK_ARGS=(
  --project "$TRACKIO_PROJECT" --name "$NAME"
  --float-log "$FLOAT_LOG" --qat-log "$QAT_LOG"
  --eval-dir "$EVAL_DIR"
  --start-step "$START_DEFAULT" --end-step "$END" --qat-steps "$QAT_STEPS"
  --stop-file "$STOP_FILE"
)
if [[ -n "$TRACKIO_SPACE" ]]; then
  TK_ARGS+=(--space-id "$TRACKIO_SPACE")
fi
"$TK_PY" "$V2_ROOT/scripts/trackio_watcher.py" "${TK_ARGS[@]}" >> "$TK_LOG" 2>&1 &
TK_PID=$!
cleanup() {
  touch "$STOP_FILE" 2>/dev/null || true
  wait "$TK_PID" 2>/dev/null || true
}
trap cleanup EXIT

last_good() {
  "$PY" - "$1" <<'PY'
import re, sys, zipfile
from pathlib import Path
d = Path(sys.argv[1])
if not d.exists():
    raise SystemExit(0)
files = sorted(d.glob("checkpoint-*.pt"), key=lambda p: -int(re.search(r"(\d+)\.pt", p.name)[1]))
for p in files:
    if zipfile.is_zipfile(p):
        print(re.search(r"(\d+)\.pt", p.name)[1])
        break
PY
}

# Seed extension directory if FROM is provided
if [[ -n "$FROM" && ! -d "$EXP_DIR" ]]; then
  mkdir -p "$EXP_DIR"
  cp -l "$FROM" "$EXP_DIR/"
fi

S=$(last_good "$EXP_DIR")
if [[ "$S" != "$END" ]]; then
  if [[ -z "$S" ]]; then
    echo "[$(date '+%F %T')] STEP 1/5 Float train $NAME from $INIT ($START_DEFAULT -> $END)"
    rm -rf "$EXP_DIR"
    "$PY" "$TRAIN/run.py" --icefall-root "$ICEFALL_ROOT" --config "$TRAIN/recipes/zapformer_c6.json" \
      --exp-dir "$EXP_DIR" --init "$INIT" --tok-dir "$V2_ROOT/tokenizer" \
      --mix "$MIX" --dev "$DEV" --langs rw --gpus 0 \
      --start-step "$START_DEFAULT" --end-step "$END" --cooldown "$COOLDOWN" \
      --lr-scale "$LR" --max-duration "$MAX_DUR" --save-every "$SAVE_EVERY" \
      --keep-last-k 1000 >> "$FLOAT_LOG" 2>&1
  else
    echo "[$(date '+%F %T')] STEP 1/5 RESUME float train $NAME from step $S -> $END"
    "$PY" "$TRAIN/run.py" --icefall-root "$ICEFALL_ROOT" --config "$TRAIN/recipes/zapformer_c6.json" \
      --exp-dir "$EXP_DIR" --init "$INIT" --tok-dir "$V2_ROOT/tokenizer" \
      --mix "$MIX" --dev "$DEV" --langs rw --gpus 0 \
      --start-step "$S" --end-step "$END" --cooldown "$COOLDOWN" \
      --lr-scale "$LR" --max-duration "$MAX_DUR" --save-every "$SAVE_EVERY" \
      --keep-last-k 1000 --resume >> "$FLOAT_LOG" 2>&1
  fi
else
  echo "[$(date '+%F %T')] STEP 1/5 Float training already at step $END (skipping)"
fi

[[ -f "$EXP_DIR/checkpoint-$END.pt" ]] || { echo "Missing $EXP_DIR/checkpoint-$END.pt!" >&2; exit 1; }

if [[ ! -f "$OUT_TZF" ]]; then
  echo "[$(date '+%F %T')] STEP 2/5 Checkpoint soup (last 4 checkpoints)"
  rm -f "$EXP_DIR/avg.pt"
  "$PY" "$TRAIN/checkpoint.py" \
    $(for k in 3 2 1 0; do echo "$EXP_DIR/checkpoint-$((END - k * SAVE_EVERY)).pt"; done) \
    --output "$EXP_DIR/avg.pt" --step "$END"

  QAT_END=$((END + QAT_STEPS))
  QS=$(last_good "$QAT_DIR")
  if [[ "$QS" != "$QAT_END" ]]; then
    echo "[$(date '+%F %T')] STEP 3/5 INT4-aware QAT ($END -> $QAT_END, lr=$QAT_LR, max_dur=$QAT_MAX_DUR)"
    rm -rf "$QAT_DIR"
    V5_FREEZE_DEC_JOIN=1 "$PY" "$TRAIN/run.py" --icefall-root "$ICEFALL_ROOT" \
      --config "$TRAIN/recipes/zapformer_c6.json" \
      --exp-dir "$QAT_DIR" --init "$EXP_DIR/avg.pt" --tok-dir "$V2_ROOT/tokenizer" \
      --mix "$MIX" --dev "$DEV" --langs rw --gpus 0 \
      --start-step "$END" --end-step "$QAT_END" --cooldown "$QAT_STEPS" \
      --lr-scale "$QAT_LR" --max-duration "$QAT_MAX_DUR" --save-every "$SAVE_EVERY" \
      --qat >> "$QAT_LOG" 2>&1
  fi

  echo "[$(date '+%F %T')] STEP 4/5 Export INT4 TZF7 -> $OUT_TZF"
  rm -f "$OUT_TZF" "${OUT_TZF%.gz}"
  V5_LANGS=rw V5_OWN_PIECES=rw V5_TOK_SIZE=1024 \
    "$PY" "$TRAIN/export_tzf_zapformer.py" "$QAT_DIR/checkpoint-$QAT_END.pt" "$V2_ROOT/tokenizer" "${OUT_TZF%.gz}" \
    --langs rw --tok-size 1024 --own-pieces rw --int4 1 --int8 0
  gzip -9 -n -f "${OUT_TZF%.gz}" && gzip -t "$OUT_TZF"
  ls -lh "$OUT_TZF"
fi

echo "[$(date '+%F %T')] STEP 5/5 Full evaluation (DU 1,342 + CV 2,000)"
"$RT_PY" "$V2_ROOT/scripts/evaluate_v2.py" --model "$OUT_TZF" --tag "${NAME}_int4" --lang rw --workers 10

echo "[$(date '+%F %T')] DONE $NAME!"
