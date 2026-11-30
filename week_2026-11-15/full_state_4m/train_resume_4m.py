"""Task 2: continue the existing full-state PPO run (one seed per call) from its 1M checkpoint to 4M env steps.

Everything is imported unchanged from the original experiment:
  * env       static_goal_traffic_full_state/full_state_env.py  (137-dim full state, map X, traffic 0.2 trigger,
              randomized west spawn, fixed east destination, unchanged MetaDrive reward, 300-step horizon;
              spawn_seed / traffic_seed = None in training, exactly as in the original run)
  * PPO       full_state_ppo_config() -> ppo_config() (torch, 4 workers, batch 4000, official PPO values, same seed)
  * training  MetaDrive's official train() with MilestoneCallbacks (checkpoint when a milestone is crossed)
  * resume    Tune's own restore=<checkpoint>: restores policy weights, Adam state, KL coefficient, global timestep
              and the iteration/timestep counters, so 'timesteps_total' continues from 1,000,000.

Outputs go to week_2026-11-15/full_state_4m/runs/full_state_ppo_4m_s<seed>/ (the old run folder is not touched).

    PY=~/.venvs/metadrive-static-goal/bin/python
    RAY_ADDRESS=local nohup $PY week_2026-11-15/full_state_4m/train_resume_4m.py --seed 2 > .../logs/train_s2.log 2>&1 &
    $PY week_2026-11-15/full_state_4m/train_resume_4m.py --seed 2 --timesteps 1008000 --exp-name smoke_resume_s2 --milestones 1004000
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import OLD_FS, RUNS, old_trial  # noqa: E402

sys.path.insert(0, OLD_FS)
from train_full_state import full_state_ppo_config  # noqa: E402  (also sets PYTHONPATH for the Ray workers)
from milestone_callbacks import MilestoneCallbacks  # noqa: E402
from metadrive.examples.train_generalization_experiment import train  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=4_000_000)
    parser.add_argument("--milestones", type=str, default="2000000,3000000,4000000")
    parser.add_argument("--restore", type=str, default=None, help="default: the seed's 1M checkpoint_000250")
    parser.add_argument("--exp-name", type=str, default=None)
    args = parser.parse_args()

    from ray.rllib.algorithms.ppo import PPO

    restore = args.restore or os.path.join(old_trial(args.seed), "checkpoint_000250")
    exp = args.exp_name or f"full_state_ppo_4m_s{args.seed}"
    print("restore from", restore, flush=True)
    os.environ["FULL_STATE_MILESTONES"] = args.milestones
    os.makedirs(RUNS, exist_ok=True)
    os.chdir(RUNS)
    train(
        PPO,
        full_state_ppo_config([args.seed]),
        stop={"timesteps_total": args.timesteps},
        exp_name=exp,
        checkpoint_freq=0,
        custom_callback=MilestoneCallbacks,
        restore=restore,
    )
