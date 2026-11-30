"""Train PPO on a stage of the simplified dynamic-waypoint task.

PPO = MetaDrive's official example values, unchanged (see week_2026-11-22/dw_rl/train_dw.py). Only the env (stage,
method) and the action-noise head change:
  --noise learned   RLlib default (state-dependent, uncapped log-std)
  --noise cap0.5    capped_std_model.CappedStdFC with max std 0.5

    PY=~/.venvs/metadrive-static-goal/bin/python
    PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local $PY week_2026-11-29/dw_stage/train_stage.py --stage S1 --method H --noise cap0.5
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
RUNS = os.path.join(HERE, "runs")
DW = os.path.join(ROOT, "week_2026-11-22", "dw_rl")
sys.path.insert(0, HERE)
sys.path.insert(0, DW)
sys.path.insert(0, os.path.join(ROOT, "static_goal"))
sys.path.insert(0, os.path.join(ROOT, "static_goal_traffic_full_state"))
from train_static_goal import ppo_config  # noqa: E402
from stage_env import StageEnv  # noqa: E402
import capped_std_model  # noqa: E402,F401
from milestone_callbacks import MilestoneCallbacks  # noqa: E402
from metadrive.envs.gym_wrapper import createGymWrapper  # noqa: E402
from metadrive.examples.train_generalization_experiment import train  # noqa: E402

os.environ["PYTHONPATH"] = os.pathsep.join(
    [HERE, DW] + [os.path.join(ROOT, p) for p in ("randomized_ppo_pilot", "expert_policy_baseline",
                                                  "static_goal_traffic_full_state", "static_goal_traffic", "static_goal",
                                                  os.path.join("week_2026-11-15", "dynamic_waypoint"))]
    + [os.environ.get("PYTHONPATH", "")])


def run_name(stage, method, noise, seed, tag=""):
    return f"{stage}_{method}_{noise}{('_' + tag) if tag else ''}_s{seed}"


def stage_ppo_config(stage, method, noise, seed, workers=5, batch=20000, env_extra=None):
    config = ppo_config(workers, batch)
    config.update(env=createGymWrapper(StageEnv), env_config=dict(stage=stage, method=method, **(env_extra or {})),
                  seed=seed)
    if noise.startswith("cap"):
        config["model"] = {"custom_model": "capped_std_fc", "custom_model_config": {"max_std": float(noise[3:])}}
    else:
        assert noise == "learned", noise
    return config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="S1")
    ap.add_argument("--method", default="H")
    ap.add_argument("--noise", default="cap0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--milestones", default="250000,500000,750000,1000000")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--env-extra", default="", help="extra env_config, e.g. other_lane_keep=0.4")
    ap.add_argument("--restore", default=None, help="checkpoint dir to continue from (Tune restore: weights, Adam, "
                                                     "KL coeff and step counters carry over)")
    a = ap.parse_args()
    from ray.rllib.algorithms.ppo import PPO

    exp = run_name(a.stage, a.method, a.noise, a.seed, a.tag)
    extra = {k: float(v) for k, v in (kv.split("=") for kv in a.env_extra.split(",") if kv)}
    config = stage_ppo_config(a.stage, a.method, a.noise, a.seed, a.workers, env_extra=extra)
    print("experiment", exp, "| restore", a.restore, "| env_config", config["env_config"], "| model", config.get("model"), flush=True)
    os.environ["FULL_STATE_MILESTONES"] = a.milestones
    os.makedirs(RUNS, exist_ok=True)
    os.chdir(RUNS)
    train(PPO, config, stop={"timesteps_total": a.timesteps}, exp_name=exp, checkpoint_freq=0,
          custom_callback=MilestoneCallbacks, **({"restore": a.restore} if a.restore else {}))
