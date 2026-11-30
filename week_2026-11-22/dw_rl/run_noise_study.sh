#!/usr/bin/env bash
# Phase 1: action-noise comparison on the dynamic-waypoint task (reward R0, seed 0, 3M steps each, run in parallel).
cd "$(dirname "$0")/../.."
PY=~/.venvs/metadrive-static-goal/bin/python
export PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local
MS=500000,1000000,1500000,2000000,2500000,3000000
for std in learned 0.1 0.3 0.5; do
  $PY week_2026-11-22/dw_rl/train_dw.py --reward R0 --std $std --seed 0 --timesteps 3000000 --milestones $MS \
    > week_2026-11-22/dw_rl/logs/train_R0_std-${std}_s0.log 2>&1 &
  sleep 20
done
wait
echo "noise study finished"
