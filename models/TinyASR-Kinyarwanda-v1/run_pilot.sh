#!/usr/bin/env bash
# Full pilot: 6,000 float steps -> average of 4 checkpoints -> 1,500 INT4-aware steps -> export -> score.
# Log: logs/run_pilot.log.  exp/pilot and exp/pilot_qat must not exist yet (the trainer does not resume).
set -euo pipefail
cd "$(dirname "$0")" && . ./env.sh
echo "STEP 1 float fine-tune $(date +%T)"
EXP=pilot START=1000 END=7000 COOLDOWN=2000 bash scripts/train_pilot.sh > logs/pilot_float.log 2>&1
echo "STEP 2 average $(date +%T)"
$PY "$TRAIN/checkpoint.py" exp/pilot/checkpoint-{5500,6000,6500,7000}.pt --output exp/pilot/avg.pt --step 7000
echo "STEP 3 INT4-aware training $(date +%T)"
EXP=pilot_qat INIT=$PWD/exp/pilot/avg.pt START=7000 END=8500 COOLDOWN=1500 LR=0.105 MAX_DUR="${QAT_MAX_DUR:-250}" \
  bash scripts/train_pilot.sh --qat > logs/pilot_qat.log 2>&1
echo "STEP 4 export $(date +%T)"
bash scripts/export.sh exp/pilot_qat/checkpoint-8500.pt exports/rw_pilot_int4.tzf.gz
echo "STEP 5 score $(date +%T)"
.venv-runtime/bin/python scripts/evaluate.py --model exports/rw_pilot_int4.tzf.gz --tag rw_pilot_int4
echo "DONE $(date +%T)"
