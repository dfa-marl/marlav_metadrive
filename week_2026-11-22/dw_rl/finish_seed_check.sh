#!/usr/bin/env bash
# Seed check: evaluate R0/R5 seeds 1-2 on validation as they finish, select per run, test once.
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local
PY=~/.venvs/metadrive-static-goal/bin/python; E=week_2026-11-22/dw_rl/evaluate_dw.py; L=week_2026-11-22/dw_rl/logs
Q=/private/tmp/claude-501/-Users-hanjoo-Documents-UC-Berkeley-Capstone/c16571ef-caa4-4ac4-acb3-7a1d9beef641/tasks/bt1k87z1e.output
for r in R5_std-learned_s1 R0_std-learned_s1 R5_std-learned_s2 R0_std-learned_s2; do
  until grep -q "done $r" $Q; do sleep 30; done
  $PY $E run --set validation --runs $r --ks all --workers 6 > $L/eval_val_$r.log 2>&1
  grep "^validation" $L/eval_val_$r.log | sort -k4,4 -k3,3n
done
RUNS=R0_std-learned_s1,R0_std-learned_s2,R5_std-learned_s1,R5_std-learned_s2
$PY $E select --runs $RUNS --tag seeds 2>&1 | grep -v INFO
$PY $E run --set test --groups-from week_2026-11-22/dw_rl/results/selection_seeds.json --workers 8 > $L/eval_test_seeds.log 2>&1
grep "^test" $L/eval_test_seeds.log | sort
echo "seed check finished"
