"""Train PPO on the dynamic-waypoint task (full state, random maps).

PPO = MetaDrive's official example values (upstream/metadrive/examples/train_generalization_experiment.py):
lr 3e-4, lambda 0.95, sgd minibatch 256, 10 SGD iterations, rollout fragment 200, TRAIN BATCH 20000, 5 workers;
everything else RLlib 2.2 defaults; MetaDrive's official train(). Episode horizon stays 300 (set in the env).

Action noise (--std):
  learned   RLlib default = the official example as-is (state-dependent log-std, unbounded, entropy coeff 0)
  <number>  fixed Gaussian std (fixed_std_model.FixedStdFC); nothing else changes

    PY=~/.venvs/metadrive-static-goal/bin/python
    PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local $PY week_2026-11-22/dw_rl/train_dw.py --reward R0 --std 0.3 --seed 0
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
RUNS = os.path.join(HERE, "runs")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "static_goal"))
sys.path.insert(0, os.path.join(ROOT, "static_goal_traffic_full_state"))
from train_static_goal import ppo_config  # noqa: E402  (official PPO values; also sets PYTHONPATH for static_goal)
from dw_env import REWARDS, DynamicWaypointEnv  # noqa: E402  (puts the other modules on sys.path)
import fixed_std_model  # noqa: E402,F401  (registers "fixed_std_fc")
from milestone_callbacks import MilestoneCallbacks  # noqa: E402
from metadrive.envs.gym_wrapper import createGymWrapper  # noqa: E402
from metadrive.examples.train_generalization_experiment import train  # noqa: E402

# Ray workers must import the env, the model and every module they use
os.environ["PYTHONPATH"] = os.pathsep.join(
    [HERE] + [os.path.join(ROOT, p) for p in ("randomized_ppo_pilot", "expert_policy_baseline",
                                              "static_goal_traffic_full_state", "static_goal_traffic", "static_goal",
                                              os.path.join("week_2026-11-15", "dynamic_waypoint"))]
    + [os.environ.get("PYTHONPATH", "")])


def dw_ppo_config(reward="R0", std="learned", seed=0, workers=5, batch=20000):
    config = ppo_config(workers, batch)
    config.update(env=createGymWrapper(DynamicWaypointEnv), env_config=dict(reward_variant=reward), seed=seed)
    if std != "learned":
        config["model"] = {"custom_model": "fixed_std_fc", "custom_model_config": {"fixed_std": float(std)}}
    return config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", choices=list(REWARDS), default="R0")
    ap.add_argument("--std", default="learned")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--milestones", default="500000,1000000,1500000,2000000")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--exp-name", default=None)
    a = ap.parse_args()
    from ray.rllib.algorithms.ppo import PPO

    exp = a.exp_name or f"{a.reward}_std-{a.std}_s{a.seed}"
    config = dw_ppo_config(a.reward, a.std, a.seed, a.workers, a.batch)
    print("experiment", exp, "| reward", a.reward, REWARDS[a.reward], "| std", a.std, "| seed", a.seed,
          "| batch", config["train_batch_size"], "| workers", config["num_workers"], flush=True)
    os.environ["FULL_STATE_MILESTONES"] = a.milestones
    os.makedirs(RUNS, exist_ok=True)
    os.chdir(RUNS)
    train(PPO, config, stop={"timesteps_total": a.timesteps}, exp_name=exp, checkpoint_freq=0,
          custom_callback=MilestoneCallbacks)
