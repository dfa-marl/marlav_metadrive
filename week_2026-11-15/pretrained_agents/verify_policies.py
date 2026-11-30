"""Task 1: verify which driving policies can actually be imported and which have weights on this machine.

A policy counts as an available pretrained agent only if (a) its class imports, (b) its weight file exists and
loads, and (c) it produces an action in a MetaDriveEnv. Writes results/policy_inventory.json.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/pretrained_agents/verify_policies.py
"""
import glob
import hashlib
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in ("randomized_ppo_pilot", "static_goal_traffic_full_state", "static_goal_traffic", "static_goal"):
    sys.path.append(os.path.join(ROOT, _p))
out = {}


def try_import(mod, name=None):
    try:
        m = importlib.import_module(mod)
        return dict(ok=True, obj=getattr(m, name) if name else m)
    except Exception as e:  # noqa: BLE001
        return dict(ok=False, error=f"{type(e).__name__}: {e}")


import metadrive  # noqa: E402

MD = os.path.dirname(metadrive.__file__)
out["metadrive"] = dict(version=importlib.import_module("metadrive.version").VERSION, path=MD)

# every weight-like file shipped inside the MetaDrive package (outside the 3D/texture assets)
weights = [p for ext in ("npz", "pt", "pth", "pkl", "ckpt", "onnx", "h5", "zip")
           for p in glob.glob(os.path.join(MD, "**", f"*.{ext}"), recursive=True) if "/assets/" not in p]
out["weight_files_in_metadrive_package"] = [os.path.relpath(p, MD) for p in weights]

# --- MetaDrive policies
policies = {
    "ExpertPolicy": ("metadrive.policy.expert_policy", "ExpertPolicy"),
    "IDMPolicy": ("metadrive.policy.idm_policy", "IDMPolicy"),
    "TrajectoryIDMPolicy": ("metadrive.policy.idm_policy", "TrajectoryIDMPolicy"),
    "LaneChangePolicy": ("metadrive.policy.lange_change_policy", "LaneChangePolicy"),
    "WaypointPolicy": ("metadrive.policy.waypoint_policy", "WaypointPolicy"),
    "ManualControlPolicy (T = expert takeover)": ("metadrive.policy.manual_control_policy", "ManualControlPolicy"),
    "AIProtectPolicy": ("metadrive.policy.AI_protect_policy", "AIProtectPolicy"),
    "ReplayEgoCarPolicy": ("metadrive.policy.replay_policy", "ReplayEgoCarPolicy"),
    "EnvInputPolicy": ("metadrive.policy.env_input_policy", "EnvInputPolicy"),
    "MultiGoalIntersectionEnv (docs: SAC expert)": ("metadrive.envs.multigoal_intersection", "MultiGoalIntersectionEnv"),
}
out["metadrive_policies_import"] = {k: try_import(*v)["ok"] for k, v in policies.items()}

ew = os.path.join(MD, "examples", "ppo_expert", "expert_weights.npz")
d = np.load(ew)
out["expert_weights"] = dict(path=os.path.relpath(ew, MD), exists=True, sha256=hashlib.sha256(open(ew, "rb").read()).hexdigest(),
                             arrays={k: list(d[k].shape) for k in d.files})

# --- external MetaDriverse / related projects named in the docs or the task (installed as Python packages?)
external = ["copo", "egpo", "haco", "pvp", "scenarionet", "metaurban", "aim", "cat", "trafficgen"]
out["external_packages_importable"] = {m: try_import(m)["ok"] for m in external}

# --- run each candidate for 20 steps in one MetaDriveEnv (no traffic), to prove it actually drives
from metadrive.envs.metadrive_env import MetaDriveEnv  # noqa: E402
from metadrive.policy.expert_policy import ExpertPolicy  # noqa: E402
from metadrive.policy.idm_policy import IDMPolicy  # noqa: E402

runs = {}
for name, cls in (("ExpertPolicy", ExpertPolicy), ("IDMPolicy", IDMPolicy)):
    env = MetaDriveEnv(dict(agent_policy=cls, map="SCXS", num_scenarios=1, start_seed=0, traffic_density=0.0, log_level=50))
    try:
        env.reset(seed=0)
        x0 = np.array(env.agent.position)
        for _ in range(20):
            _, _, term, trunc, info = env.step([0.0, -1.0])  # ignored: the agent_policy drives
        runs[name] = dict(policy_in_engine=type(env.engine.get_policy(env.agent.id)).__name__,
                          moved_m=round(float(np.linalg.norm(np.array(env.agent.position) - x0)), 2),
                          applied_action=[round(float(a), 3) for a in info["raw_action"]])
    finally:
        env.close()
out["drive_check_20_steps"] = runs

# --- our own checkpoints (for the "our result" column), only checked for existence + loadability
ours = {
    "static_goal (no traffic, LiDAR)": "static_goal/checkpoint_final",
    "static_goal_traffic (LiDAR, 1M)": "static_goal_traffic/checkpoint_final",
    "static_goal_traffic_full_state seed2 1M": "static_goal_traffic_full_state/runs/full_state_ppo/PPO_GymEnvWrapper_dcd07_00002_2_seed=2_2026-11-02_16-31-19/checkpoint_000250",
    "randomized_ppo_pilot (LiDAR, 4.3M)": "randomized_ppo_pilot/checkpoint_final",
}
from ray.rllib.policy.policy import Policy  # noqa: E402

res = {}
for k, rel in ours.items():
    p = os.path.join(ROOT, rel, "policies", "default_policy")
    try:
        pol = Policy.from_checkpoint(p)
        res[k] = dict(path=rel, loads=True, obs_dim=int(pol.observation_space.shape[0]), action_dim=int(pol.action_space.shape[0]))
    except Exception as e:  # noqa: BLE001
        res[k] = dict(path=rel, loads=False, error=str(e)[:200])
out["our_checkpoints"] = res

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "policy_inventory.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
