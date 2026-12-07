"""Train PPO on a stage of the simplified dynamic-waypoint task.

PPO = MetaDrive's official example values, unchanged (see week_2026-11-22/dw_rl/train_dw.py). Only the env (stage,
method) and the action-noise head change:
  --noise learned   RLlib default (state-dependent, uncapped log-std)
  --noise cap0.5    capped_std_model.CappedStdFC with max std 0.5
Opt-in tasks and observations (defaults = the historical task; see SHARED_TASKS.md):
  --goal, --geometry, --obs, --success, --target-lane   (stage_env's dw_* switches)
  --obs shared / shared_masked use shared_model.SharedEmbedFC (task embedding), with the same noise rule.
Every run writes runs/<experiment>/run_config.json; evaluate_stage.py rebuilds the env from it, and --restore
refuses a checkpoint whose task, observation or model differ.

    PY=~/.venvs/metadrive-static-goal/bin/python
    PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local $PY week_2026-11-29/dw_stage/train_stage.py --stage S1 --method H --noise cap0.5
"""
import argparse
import glob
import json
import os
import subprocess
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
from stage_env import (GOAL_CHOICES, H2_WINDOW_M, MODE_DEFAULTS, OBSERVATIONS, SHARED_SUCCESS, STAGES,  # noqa: E402
                       SUCCESS_PRESETS, TARGET_LANES, StageEnv, check_modes)
import capped_std_model  # noqa: E402,F401
import run_config  # noqa: E402
import shared_model  # noqa: E402,F401
import shared_observation  # noqa: E402
from dynamic_waypoint import GEOMETRIES  # noqa: E402
from goal_callbacks import GoalCallbacks  # noqa: E402
from milestone_callbacks import MilestoneCallbacks  # noqa: E402
from metadrive.envs.gym_wrapper import createGymWrapper  # noqa: E402
from metadrive.examples.train_generalization_experiment import train  # noqa: E402

os.environ["PYTHONPATH"] = os.pathsep.join(
    [HERE, DW] + [os.path.join(ROOT, p) for p in ("randomized_ppo_pilot", "expert_policy_baseline",
                                                  "static_goal_traffic_full_state", "static_goal_traffic", "static_goal",
                                                  os.path.join("week_2026-11-15", "dynamic_waypoint"))]
    + [os.environ.get("PYTHONPATH", "")])


OBS_SCHEMAS = dict(native="native157", native_task="native_task161", shared=shared_observation.SCHEMA_VERSION,
                   shared_masked=shared_observation.SCHEMA_VERSION)


def run_name(stage, method, noise, seed, tag="", modes=None):
    """Historical names for the historical task; opt-in modes add one token to the tag."""
    tag = "_".join(t for t in (tag, run_config.mode_tag(modes or {})) if t)
    return f"{stage}_{method}_{noise}{('_' + tag) if tag else ''}_s{seed}"


PPO_PRESETS = dict(
    metadrive=dict(workers=5, batch=20000, extra={}),  # the historical settings (static_goal ppo_config)
    # the SB3 settings of the HighwayEnv reference run ppo_maneuver69_notrack_side10_seed7_1p5m, as far as RLlib has
    # them: no KL penalty, no value clipping. Not reproduced: dropout 0.05, bootstrapping at time limits.
    highway=dict(workers=4, batch=1000, extra=dict(
        rollout_fragment_length=250, sgd_minibatch_size=250, num_sgd_iter=5, lr=1e-4, gamma=0.99, clip_param=0.2,
        entropy_coeff=0.01, vf_loss_coeff=0.5, vf_clip_param=1e9, grad_clip=0.5, kl_coeff=0.0, **{"lambda": 0.95})),
)


def stage_ppo_config(stage, method, noise, seed, workers=None, batch=None, env_extra=None, ppo="metadrive"):
    preset = PPO_PRESETS[ppo]
    config = ppo_config(workers or preset["workers"], batch or preset["batch"])
    config.update(preset["extra"])
    env_config = dict(stage=stage, method=method, **(env_extra or {}))
    modes = check_modes(env_config)
    config.update(env=createGymWrapper(StageEnv), env_config=env_config, seed=seed)
    max_std = None
    if noise.startswith("cap"):
        max_std = float(noise[3:])
    else:
        assert noise == "learned", noise
    if modes["dw_obs"].startswith("shared"):
        config["model"] = {"custom_model": "shared_embed_fc", "custom_model_config": {"max_std": max_std}}
    elif max_std is not None:
        config["model"] = {"custom_model": "capped_std_fc", "custom_model_config": {"max_std": max_std}}
    return config


def _git_state():
    try:
        run = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout
        return dict(commit=run("rev-parse", "HEAD").strip(), dirty=bool(run("status", "--porcelain").strip()))
    except (OSError, subprocess.CalledProcessError):
        return None


def sidecar_of(experiment, config, **run_args):
    """Everything needed to rebuild the env and the policy of a run (JSON-serialisable)."""
    env_config = dict(config["env_config"])
    modes = check_modes(env_config)
    stage = STAGES[env_config["stage"]]
    env = StageEnv.default_config()
    resolved = {k: env[k] for k in env.keys()}
    resolved.update({k: stage["map"] for k in ("map",) if k in stage})
    resolved.update(env_config, **modes)
    dt = resolved["physics_world_step_size"] * resolved["decision_repeat"]
    shared_success = modes["dw_success"] == "shared"
    task = dict(decision_dt_s=dt, horizon_steps=resolved["horizon"], deadline_s=resolved["horizon"] * dt,
                hold_required_ticks=int(round(SHARED_SUCCESS["hold_s"] / dt)) if shared_success else 20,
                grace_ticks=int(round(SHARED_SUCCESS["grace_s"] / dt)) if shared_success else 0,
                success_checks=3 if shared_success else 4, h2_window_m=H2_WINDOW_M, stage=stage)
    trainer = {k: v for k, v in config.items() if k not in ("env", "env_config", "model")}
    out = dict(version=run_config.SIDECAR_VERSION, experiment=experiment, obs_schema=OBS_SCHEMAS[modes["dw_obs"]],
               env_config=dict(env_config, **modes), model=config.get("model"), task=task, trainer=trainer,
               resolved_env=resolved, git=_git_state(), **run_args)
    return json.loads(json.dumps(out, default=str))


def prepare_run(runs_dir, experiment, sidecar, restore=None):
    """Create runs_dir/experiment and write its sidecar without overwriting anything. Opt-in modes refuse to start
    into an existing run directory; a restore goes into a new --tag (as resume.sh does), because the evaluator
    expects one trial per run."""
    run_dir = os.path.join(runs_dir, experiment)
    if restore:
        run_config.check_restore(restore, sidecar)
    if not run_config.is_legacy_modes(sidecar["env_config"]) and os.path.exists(run_dir) \
            and (not restore or glob.glob(os.path.join(run_dir, "PPO_*"))):
        raise ValueError(f"{run_dir} already exists; choose another --tag / --seed")
    old = run_config.read_sidecar(run_dir)
    if old is not None:
        diff = {k: (old.get(k), sidecar.get(k)) for k in ("env_config", "model", "obs_schema")
                if old.get(k) != sidecar.get(k)}
        if diff:
            raise ValueError(f"{run_dir} already holds a different run: {diff}")
        return run_dir
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, run_config.SIDECAR), "x") as f:
        json.dump(sidecar, f, indent=1)
    return run_dir


def parse_env_extra(text):
    extra = {k: float(v) for k, v in (kv.split("=") for kv in text.split(",") if kv)}
    bad = [k for k in extra if k.startswith("dw_")]
    if bad:
        raise ValueError(f"set {bad} with the typed options (--goal, --geometry, --obs, --success, --target-lane)")
    return extra


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="S1", choices=list(STAGES))
    ap.add_argument("--method", default="H")
    ap.add_argument("--noise", default="cap0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--milestones", default="250000,500000,750000,1000000")
    ap.add_argument("--ppo", choices=list(PPO_PRESETS), default="metadrive", help="PPO hyperparameter preset")
    ap.add_argument("--workers", type=int, default=None, help="default: from --ppo (metadrive 5, highway 4)")
    ap.add_argument("--batch", type=int, default=None, help="PPO train batch; default from --ppo")
    ap.add_argument("--tag", default="")
    ap.add_argument("--env-extra", default="", help="extra numeric env_config, e.g. other_lane_keep=0.4")
    ap.add_argument("--restore", default=None, help="checkpoint dir to continue from (Tune restore: weights, Adam, "
                                                     "KL coeff and step counters carry over)")
    ap.add_argument("--goal", choices=GOAL_CHOICES, default=MODE_DEFAULTS["dw_goal"])
    ap.add_argument("--geometry", choices=GEOMETRIES, default=MODE_DEFAULTS["dw_geometry"])
    ap.add_argument("--obs", choices=list(OBSERVATIONS), default=MODE_DEFAULTS["dw_obs"])
    ap.add_argument("--success", choices=SUCCESS_PRESETS, default=MODE_DEFAULTS["dw_success"])
    ap.add_argument("--target-lane", choices=TARGET_LANES, default=MODE_DEFAULTS["dw_target_lane"])
    ap.add_argument("--starts", choices=("behind", "any"), default="behind",
                    help="stage HW: ego starts 35 m behind the car, or also in any of its four slots (one goal either way)")
    ap.add_argument("--costs-after", type=int, default=0,
                    help="method HENRY: pay only success until this many steps, then add the costs (fresh optimizer)")
    return ap


def config_from_args(a):
    """(experiment name, PPO config). Raises ValueError on an invalid combination, before Ray starts."""
    modes = dict(dw_goal=a.goal, dw_geometry=a.geometry, dw_obs=a.obs, dw_success=a.success,
                 dw_target_lane=a.target_lane)
    extra = parse_env_extra(a.env_extra)
    if not run_config.is_legacy_modes(modes):  # historical runs keep their historical env_config
        extra.update(modes)
    if a.starts != "behind":
        if a.stage != "HW":
            raise ValueError("--starts any is only defined for stage HW")
        extra["hw_start"] = a.starts
    if a.costs_after:
        if a.method != "HENRY" or run_config.is_legacy_modes(modes) or a.restore:
            raise ValueError("--costs-after needs method HENRY, opt-in goal modes and no --restore")
        extra["henry_cost_after"] = a.costs_after
    config = stage_ppo_config(a.stage, a.method, a.noise, a.seed, a.workers, batch=a.batch, env_extra=extra, ppo=a.ppo)
    tag = a.tag if a.ppo == "metadrive" else "_".join(t for t in (a.tag, f"ppo{a.ppo}") if t)
    return run_name(a.stage, a.method, a.noise, a.seed, tag, modes), config


if __name__ == "__main__":
    ap = build_parser()
    a = ap.parse_args()
    try:
        exp, config = config_from_args(a)
        sidecar = sidecar_of(exp, config, seed=a.seed, timesteps=a.timesteps, milestones=a.milestones,
                             restore=a.restore)
        restore = os.path.abspath(a.restore) if a.restore else None
        prepare_run(RUNS, exp, sidecar, restore)
    except ValueError as e:
        ap.error(str(e))
    from ray.rllib.algorithms.ppo import PPO

    print("experiment", exp, "| restore", restore, "| env_config", config["env_config"], "| model", config.get("model"),
          "| decision dt", sidecar["task"]["decision_dt_s"], "s", flush=True)
    os.environ["FULL_STATE_MILESTONES"] = a.milestones
    os.chdir(RUNS)
    callbacks = MilestoneCallbacks if run_config.is_legacy_modes(config["env_config"]) else GoalCallbacks
    train(PPO, config, stop={"timesteps_total": a.timesteps}, exp_name=exp, checkpoint_freq=0,
          custom_callback=callbacks, **({"restore": restore} if restore else {}))
