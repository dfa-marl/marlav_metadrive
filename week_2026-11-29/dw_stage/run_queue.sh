#!/usr/bin/env bash
# Train a list of runs, at most 3 at a time. Each argument: STAGE:METHOD:NOISE:SEED[:TIMESTEPS[:TAG[:ENV_EXTRA]]]
# e.g. week_2026-11-29/dw_stage/run_queue.sh S1:R0:learned:0 S1:H:cap0.5:0
cd "$(dirname "$0")/../.."
PY=~/.venvs/metadrive-static-goal/bin/python
export PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local PY
printf '%s\n' "$@" | xargs -P 3 -n 1 bash -c '
  IFS=: read st m n seed ts tag extra <<< "$1"
  ts=${ts:-1000000}
  ms=$(python3 -c "t=$ts; print(\",\".join(str(t*i//4) for i in range(1,5)))")
  name=${st}_${m}_${n}${tag:+_$tag}_s${seed}
  sleep $((RANDOM % 15))
  $PY week_2026-11-29/dw_stage/train_stage.py --stage $st --method $m --noise $n --seed $seed --timesteps $ts \
    --milestones $ms ${tag:+--tag $tag} ${extra:+--env-extra $extra} > week_2026-11-29/dw_stage/logs/train_${name}.log 2>&1
  echo "done ${name} exit=$?"
' _
echo "queue finished"
