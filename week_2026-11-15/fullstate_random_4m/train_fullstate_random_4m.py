"""Full-state PPO on the RANDOMIZED REACH env (fullstate_random_env), trained fresh to 4M env steps.

Why fresh, not a resume: the only earlier run of this env (randomized_ppo_pilot/runs/randomized_ppo_fullstate,
2026-11-09) stopped after 1 PPO iteration (4,000 steps) and saved no checkpoint, so there is nothing to restore.

Everything is imported unchanged from the randomized pilot, with only the observation switched to full state:
  * env      randomized_ppo_pilot/fullstate_random_env.RandomizedFullStateEnv: random 3-block maps (S, C, X, T; map
             seeds 0-4999), random spawn + reachable destination (80-250 m), goal window +-2.5/5 m, Respawn traffic
             density 0-0.3, 300-step horizon, MetaDrive default reward; 137-dim full state made map-independent
  * PPO      train_randomized.randomized_ppo_config(obs="fullstate") -> static_goal ppo_config(): torch, seed 0,
             official PPO hyper-parameters, train batch 4000, 10 workers (same as the LiDAR pilot)
  * training MetaDrive's official train(); MilestoneCallbacks (DrivingCallbacks + checkpoint when a milestone is
             crossed)
Outputs: week_2026-11-15/fullstate_random_4m/runs/<exp>/ (no earlier folder is written to).

    PY=~/.venvs/metadrive-static-goal/bin/python
    PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local nohup $PY week_2026-11-15/fullstate_random_4m/train_fullstate_random_4m.py \
        > week_2026-11-15/fullstate_random_4m/logs/train.log 2>&1 &
    smoke: ... --timesteps 8000 --milestones 4000 --exp-name smoke
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
RUNS = os.path.join(HERE, "runs")
sys.path.insert(0, os.path.join(ROOT, "randomized_ppo_pilot"))
sys.path.insert(0, os.path.join(ROOT, "static_goal_traffic_full_state"))
from train_randomized import randomized_ppo_config  # noqa: E402  (also sets PYTHONPATH for the Ray workers)
from milestone_callbacks import MilestoneCallbacks  # noqa: E402
from metadrive.examples.train_generalization_experiment import train  # noqa: E402

MILESTONES = "250000,500000,750000,1000000,2000000,3000000,4000000"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=4_000_000)
    ap.add_argument("--milestones", type=str, default=MILESTONES)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--exp-name", type=str, default="fullstate_random_ppo_4m")
    a = ap.parse_args()

    from ray.rllib.algorithms.ppo import PPO

    config = randomized_ppo_config(a.workers, 4000, "fullstate")
    print("env:", config["env"], "seed:", config.get("seed"), "workers:", config["num_workers"],
          "batch:", config["train_batch_size"], flush=True)
    os.environ["FULL_STATE_MILESTONES"] = a.milestones
    os.makedirs(RUNS, exist_ok=True)
    os.chdir(RUNS)
    train(PPO, config, stop={"timesteps_total": a.timesteps}, exp_name=a.exp_name, checkpoint_freq=0,
          custom_callback=MilestoneCallbacks)
