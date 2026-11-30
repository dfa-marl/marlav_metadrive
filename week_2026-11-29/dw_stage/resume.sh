#!/usr/bin/env bash
# Continue a finished 1M run to TIMESTEPS (default 3M) from its 1M checkpoint (checkpoint_000050).
# Usage: week_2026-11-29/dw_stage/resume.sh STAGE METHOD NOISE SEED [TIMESTEPS] [TAG_OF_SOURCE]
cd "$(dirname "$0")/../.."
PY=~/.venvs/metadrive-static-goal/bin/python
export PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local
st=$1; m=$2; n=$3; seed=$4; ts=${5:-3000000}; src=${6:+_$6}
C=$(ls -d week_2026-11-29/dw_stage/runs/${st}_${m}_${n}${src}_s${seed}/PPO*/checkpoint_000050)
$PY week_2026-11-29/dw_stage/train_stage.py --stage $st --method $m --noise $n --seed $seed --tag ${6:+$6}cont \
  --timesteps $ts --milestones 1500000,2000000,2500000,3000000 --restore "$(pwd)/$C" \
  > week_2026-11-29/dw_stage/logs/train_${st}_${m}_${n}_${6:+$6}cont_s${seed}.log 2>&1
echo "done ${st}_${m}_${n}_${6:+$6}cont_s${seed} exit=$?"
