#!/usr/bin/env bash
# Iteration 05: full fine-tune of Gemma 4 E2B on kinyarwanda_asr_clean_v1, then evaluate it in bf16 and
# 4-bit and compare with the earlier models. Every step resumes or skips work already done.
#
#   cd models/gemma-4-E2B-kinyarwanda-asr
#   nohup bash run_full_ft.sh > logs/run_full_ft.log 2>&1 &
#   tail -n +1 -f logs/run_full_ft.log | stdbuf -oL tr "\r" "\n" | grep --line-buffered -E "STEP|'loss'|eval_|WER|Error"
#
# Options (environment variables): RUN=<name> (default ft_v1), NOISE_DIR=/path/to/musan,
# EXTRA="--lr 2e-5 ..." (more train_full_ft.py arguments), PY=<python of a venv with requirements.txt>
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
RUN="${RUN:-ft_v1}"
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
