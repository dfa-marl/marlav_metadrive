#!/usr/bin/env bash
# Train a list of runs, at most 3 at a time (memory). Each argument: REWARD:STD:SEED, e.g. R1:0.3:0
# Usage: week_2026-11-22/dw_rl/run_queue.sh R1:0.3:0 R2:0.3:0 ...
# (Each job goes in as $1 rather than through xargs -I: macOS xargs caps -I commands at 255 bytes.)
cd "$(dirname "$0")/../.."
PY=~/.venvs/metadrive-static-goal/bin/python
export PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local PY
MS=500000,1000000,1500000,2000000,2500000,3000000
export MS
printf '%s\n' "$@" | xargs -P 3 -n 1 bash -c '
  IFS=: read r s seed <<< "$1"
  sleep $((RANDOM % 20))
  $PY week_2026-11-22/dw_rl/train_dw.py --reward $r --std $s --seed $seed --timesteps 3000000 --milestones $MS \
    > week_2026-11-22/dw_rl/logs/train_${r}_std-${s}_s${seed}.log 2>&1
  echo "done ${r}_std-${s}_s${seed} exit=$?"
' _
echo "queue finished"
