#!/usr/bin/env bash
# Iteration 06: Full ASR fine-tune of gemma4-e2b-3b-kinyarwanda-cpt-v1 on
# kinyarwanda_asr_clean_v1, evaluate in BF16 and 4-bit, compare vs ft_v1.
#
#   cd models/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1
#   nohup bash run_full_ft.sh > logs/run_cpt_asr_v1.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
RUN="${RUN:-cpt_asr_v1}"
ARGS=()
if [[ -n "${NOISE_DIR:-}" ]]; then ARGS+=(--noise-dir "$NOISE_DIR"); fi
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
export PYTHONWARNINGS=ignore TORCH_LOGS=-all
mkdir -p logs

echo "=== STEP 1/3 training ($RUN)   $(date)"
if [[ -f "runs/$RUN/model/config.json" ]]; then
    echo "runs/$RUN/model exists, skipping training"
else
    "$PY" train_full_ft.py --run-name "$RUN" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
fi

echo "=== STEP 2/3 evaluation   $(date)"
if [[ ! -d "results/$RUN/cv_test" ]]; then
    "$PY" evaluate.py --model "runs/$RUN/model" --tag "$RUN"
fi
if [[ ! -d "results/${RUN}_4bit/cv_test" ]]; then
    "$PY" evaluate.py --model "runs/$RUN/model" --tag "${RUN}_4bit" --load-in-4bit
fi

echo "=== STEP 3/3 comparison   $(date)"
"$PY" compare.py
echo "=== DONE   $(date)"
