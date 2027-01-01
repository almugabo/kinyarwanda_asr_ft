#!/usr/bin/env bash
# Full-data run: 18,000 steps = one pass, then average -> INT4-aware training -> export -> score.
#   nohup bash run_full.sh >> logs/run_full.log 2>&1 &
# Stopped by a crash, reboot or kill? Run the same command again: it continues from the last checkpoint
# (every 500 steps) with optimizer state and data position; finished steps are skipped.
#
# More passes later, continuing from before the learning-rate cooldown (step 16500), 18,000 steps per pass:
#   NAME=full_3pass FROM=exp/full/checkpoint-16500.pt END=55000 nohup bash run_full.sh >> logs/run_full_3pass.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")" && . ./env.sh
NAME=${NAME:-full}; END=${END:-19000}; COOLDOWN=${COOLDOWN:-2500}; SAVE_EVERY=${SAVE_EVERY:-500}
QAT_STEPS=${QAT_STEPS:-1500}; FROM=${FROM:-}; INIT=${INIT:-$PWD/exp/pilot/avg.pt}
export MIX=${MIX:-data/mix_full.json} V9_BUFFER=20000 END COOLDOWN SAVE_EVERY
D=exp/$NAME; Q=exp/${NAME}_qat; OUT=exports/rw_${NAME}_int4.tzf.gz
exec 9> "logs/$NAME.lock"; flock -n 9 || { echo "$NAME is already running"; exit 1; }

last_good() {  # highest checkpoint that is a complete file (a crash can cut one short)
  $PY - "$1" <<'PY'
import re, sys, zipfile
from pathlib import Path
files = sorted(Path(sys.argv[1]).glob("checkpoint-*.pt"), key=lambda p: -int(re.search(r"(\d+)\.pt", p.name)[1]))
for p in files:
    if zipfile.is_zipfile(p):
        print(re.search(r"(\d+)\.pt", p.name)[1])
        break
PY
}

if [[ -n "$FROM" && ! -d "$D" ]]; then mkdir -p "$D"; ln "$FROM" "$D/"; fi
S=$(last_good "$D")
if [[ "$S" != "$END" ]]; then
  if [[ -z "$S" ]]; then
    echo "STEP 1 train from $INIT $(date '+%F %T')"; rm -rf "$D"
    EXP=$NAME START=1000 INIT=$INIT bash scripts/train_pilot.sh --keep-last-k 1000 >> "logs/${NAME}_float.log" 2>&1
  else
    echo "STEP 1 resume at step $S $(date '+%F %T')"
    EXP=$NAME START=$S INIT=$INIT bash scripts/train_pilot.sh --keep-last-k 1000 --resume >> "logs/${NAME}_float.log" 2>&1
  fi
fi
[[ -f "$D/checkpoint-$END.pt" ]] || { echo "training ended without checkpoint-$END.pt"; exit 1; }

if [[ ! -f "$OUT" ]]; then
  echo "STEP 2 average $(date '+%F %T')"; rm -f "$D/avg.pt"
  $PY "$TRAIN/checkpoint.py" $(for k in 3 2 1 0; do echo "$D/checkpoint-$((END - k * SAVE_EVERY)).pt"; done) --output "$D/avg.pt" --step "$END"
  echo "STEP 3 INT4-aware training $(date '+%F %T')"; rm -rf "$Q"
  EXP=${NAME}_qat INIT=$PWD/$D/avg.pt START=$END END=$((END + QAT_STEPS)) COOLDOWN=$QAT_STEPS LR=0.105 MAX_DUR=250 \
    bash scripts/train_pilot.sh --qat >> "logs/${NAME}_qat.log" 2>&1
  echo "STEP 4 export $(date '+%F %T')"
  bash scripts/export.sh "$Q/checkpoint-$((END + QAT_STEPS)).pt" "$OUT"
fi
echo "STEP 5 score $(date '+%F %T')"
.venv-runtime/bin/python scripts/evaluate.py --model "$OUT" --tag "rw_${NAME}_int4"
echo "DONE $(date '+%F %T')"
