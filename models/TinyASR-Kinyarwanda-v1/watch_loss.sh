#!/usr/bin/env bash
# Follow the training loss: ./watch_loss.sh [logs/pilot_float.log | logs/pilot_qat.log]   (Ctrl+C stops watching, not training)
cd "$(dirname "$0")"
tail -n +1 -F "${1:-logs/pilot_float.log}" 2>/dev/null | sed -unE \
  -e 's/^[0-9-]+ ([0-9:]+),.*batch ([0-9]+), loss\[.*tot_loss\[loss=([0-9.]+), simple_loss=[0-9.]+, pruned_loss=([0-9.]+).*/\1  step \2  train loss \3  (main part \4)/p' \
  -e 's/^[0-9-]+ ([0-9:]+),.*validation: loss=([0-9.]+), simple_loss=[0-9.]+, pruned_loss=([0-9.]+).*/\1  ---- VALIDATION loss \2  (main part \3)/p'
