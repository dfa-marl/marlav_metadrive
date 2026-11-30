#!/usr/bin/env bash
# Finish the reward study: wait for R4–R6, evaluate their remaining checkpoints on validation, select, test once.
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local
PY=~/.venvs/metadrive-static-goal/bin/python; E=week_2026-11-22/dw_rl/evaluate_dw.py; L=week_2026-11-22/dw_rl/logs
Q=/private/tmp/claude-501/-Users-hanjoo-Documents-UC-Berkeley-Capstone/c16571ef-caa4-4ac4-acb3-7a1d9beef641/tasks/bzsspa20p.output
until grep -q "done R4_" $Q && grep -q "done R5_" $Q; do sleep 30; done
$PY $E run --set validation --runs R4_std-learned_s0 --ks 2000,2500,3000 --workers 6 > $L/eval_val_R4_std-learned_s0_b.log 2>&1
$PY $E run --set validation --runs R5_std-learned_s0 --ks 1500,2000,2500,3000 --workers 6 > $L/eval_val_R5_std-learned_s0_b.log 2>&1
until grep -q "done R6_" $Q; do sleep 30; done
$PY $E run --set validation --runs R6_std-learned_s0 --ks 1500,2000,2500,3000 --workers 8 > $L/eval_val_R6_std-learned_s0_b.log 2>&1
RUNS=R0_std-learned_s0,R1_std-learned_s0,R2_std-learned_s0,R3_std-learned_s0,R4_std-learned_s0,R5_std-learned_s0,R6_std-learned_s0
$PY $E select --runs $RUNS --tag reward 2>&1 | grep -v INFO
$PY $E run --set test --groups-from week_2026-11-22/dw_rl/results/selection_reward.json --workers 8 > $L/eval_test_reward.log 2>&1
grep "^test" $L/eval_test_reward.log | sort
echo "reward study finished"
