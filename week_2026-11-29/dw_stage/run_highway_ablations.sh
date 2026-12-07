#!/usr/bin/env bash
# HighwayEnv-matched baseline + four one-factor ablations (HIGHWAY_BASELINE.md): train, evaluate, report.
# Usage: week_2026-11-29/dw_stage/run_highway_ablations.sh [SEEDS="0 1 2"] [PARALLEL=2]
# Runs that already finished are skipped, so the script can be started again after an interruption (an unfinished
# run directory must be removed by hand first; train_stage.py will not overwrite it).
cd "$(dirname "$0")"
export PY=~/.venvs/metadrive-static-goal/bin/python PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local PYTHONWARNINGS=ignore
export RAY_local_fs_capacity_threshold=0.99
SEEDS=${1:-"0 1 2"}
PARALLEL=${2:-2}
mkdir -p logs results

COMMON="--stage HW --noise cap0.5 --goal random --geometry shared --success shared --timesteps 1500000 --milestones 250000,500000,750000,1000000,1250000,1500000"
# arm -> the one thing it changes relative to the baseline
arm_args() {
  case $1 in
    base)      echo "--method HW --obs shared --ppo highway" ;;
    nonav)     echo "--method HW --obs shared_masked --ppo highway" ;;
    nativeobs) echo "--method HW --obs native_task --ppo highway" ;;
    mdreward)  echo "--method H --obs shared --ppo highway" ;;
    mdppo)     echo "--method HW --obs shared --ppo metadrive" ;;
  esac
}
export -f arm_args
export COMMON

train_one() {
  arm=${1%:*}; seed=${1#*:}
  done_mark=logs/hw_${arm}_s${seed}.done
  [ -f $done_mark ] && { echo "skip $arm s$seed (finished)"; return 0; }
  echo "start $arm s$seed $(date '+%H:%M:%S')"
  if $PY train_stage.py $COMMON $(arm_args $arm) --seed $seed --tag $arm > logs/hw_${arm}_s${seed}.log 2>&1 \
     && grep -q "TERMINATED" logs/hw_${arm}_s${seed}.log; then
    touch $done_mark; echo "done $arm s$seed $(date '+%H:%M:%S')"
  else
    echo "FAILED $arm s$seed (see logs/hw_${arm}_s${seed}.log)"
  fi
}
export -f train_one

[ -f results/HW_validation_random-gshared_episodes_spec.json ] || \
  $PY evaluate_stage.py build --stages HW --goal random --geometry shared > logs/hw_build.log 2>&1 || exit 1

jobs=""
for s in $SEEDS; do for a in base nonav nativeobs mdreward mdppo; do jobs="$jobs $a:$s"; done; done
echo $jobs | tr ' ' '\n' | grep . | xargs -P $PARALLEL -I{} bash -c 'train_one {}'

runs=""
for s in $SEEDS; do for a in base nonav nativeobs mdreward mdppo; do
  [ -f logs/hw_${a}_s${s}.done ] && runs="$runs,$(basename runs/HW_*_cap0.5_${a}_*_s${s})"
done; done
runs=${runs#,}
[ -z "$runs" ] && { echo "no finished runs"; exit 1; }
echo "evaluate: validation, every checkpoint, deterministic $(date '+%H:%M:%S')"
$PY evaluate_stage.py run --runs $runs --ks all --modes det --set validation --workers 5 --tag hw > logs/hw_eval_val.log 2>&1
echo "evaluate: test set, final checkpoint, deterministic and sampled $(date '+%H:%M:%S')"
$PY evaluate_stage.py run --runs $runs --ks 1500 --modes det,stoch --set test --workers 5 --tag hw > logs/hw_eval_test.log 2>&1
$PY highway_report.py | tee logs/hw_report.txt
echo "all done $(date '+%H:%M:%S')"
