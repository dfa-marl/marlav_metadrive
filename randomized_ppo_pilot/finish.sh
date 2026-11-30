#!/bin/bash
# After training: copy the final checkpoint, plot the curve, evaluate the randomized PPO on the same 50 randomized +
# 20 fixed episodes as the baselines, write the tables, and record the GIFs.
#   ./randomized_ppo_pilot/finish.sh [workers]
set -euo pipefail
cd "$(dirname "$0")"
PY=~/.venvs/metadrive-static-goal/bin/python
W=${1:-10}
CK=$(ls -d runs/randomized_ppo/*/checkpoint_* | sort | tail -1)
rm -rf checkpoint_final && cp -R "$CK" checkpoint_final && echo "$CK" > checkpoint_final/SOURCE.txt
echo "final checkpoint: $CK"
$PY plot_training.py
$PY evaluate.py run --groups rand_ppo_det,rand_ppo_sampled --workers "$W" > logs/eval_randomized.log 2>&1
$PY evaluate.py report 2>&1 | grep -v -E "INFO|WARN"
$PY evaluate.py media --groups rand_ppo_det > logs/media_randomized.log 2>&1 && grep saved logs/media_randomized.log
$PY evaluate.py compare > logs/media_compare.log 2>&1 && grep saved logs/media_compare.log
