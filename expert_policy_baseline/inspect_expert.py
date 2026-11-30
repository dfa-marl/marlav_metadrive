"""Inspect MetaDrive's built-in PPO expert from the installed source and confirm each claim by running it.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY inspect_expert.py            # prints a report, writes results/expert_inspection.json

Checks (README "Part 1" and "Who drives?"):
  1. ExpertPolicy import, backend (torch or numpy), weight file, layer shapes   -> architecture
  2. Observation the expert builds for itself (dimension and layout)           -> observation
  3. Action head: mean + state-dependent log_std, default sampling             -> action space, sampled vs mean
  4. numpy and torch backends give the same mean action
  5. The action passed to env.step() is ignored when agent_policy=ExpertPolicy  (control: EnvInputPolicy uses it)
  6. discrete_action=True does not discretise the expert
  7. ScenarioEnv (real-world maps, bundled nuScenes) is not supported
  8. No other learned expert ships with MetaDrive
"""
import glob
import hashlib
import inspect
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from configs import RESULTS, DeterministicExpertPolicy, ensure_ref_map, make_env_config  # noqa: E402

REPORT = {}


def section(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def obs_layout(num_lasers=240, num_others=4):
    names = ["side: dist to left road border (norm)", "side: dist to right road border (norm)",
             "ego: heading diff to reference lane", "ego: speed / max speed", "ego: current steering",
             "ego: last throttle/brake", "ego: last steering", "ego: yaw rate", "ego: lateral offset in lane"]
    for k in (1, 2):
        names += [f"navi ckpt{k}: forward distance (clip 50 m)",
                  f"navi ckpt{k}: right-hand distance (clip 50 m; flipped by obs_correction)",
                  f"navi ckpt{k}: bend radius", f"navi ckpt{k}: bend direction", f"navi ckpt{k}: bend angle"]
    for k in range(1, num_others + 1):
        names += [f"vehicle{k}: rel. x (fwd)", f"vehicle{k}: rel. y", f"vehicle{k}: rel. vx", f"vehicle{k}: rel. vy"]
    names += [f"lidar ray {i}" for i in range(num_lasers)]
    return names


def forward(weights, obs):
    """Re-implementation of the expert's forward pass, only used to read the log_std head (not used for driving)."""
    x = np.tanh(obs @ weights["default_policy/fc_1/kernel"] + weights["default_policy/fc_1/bias"])
    x = np.tanh(x @ weights["default_policy/fc_2/kernel"] + weights["default_policy/fc_2/bias"])
    x = x @ weights["default_policy/fc_out/kernel"] + weights["default_policy/fc_out/bias"]
    return x.reshape(-1)


def rollout(policy_cls, inputs, seed, max_steps=1000, extra=None):
    """Run one episode with a constant env.step() input; return positions, applied actions and the outcome."""
    import torch
    from metadrive.envs.metadrive_env import MetaDriveEnv
    cfg = make_env_config("ref", "sampled")
    cfg["agent_policy"] = policy_cls
    cfg.update(extra or {})
    env = MetaDriveEnv(cfg)
    try:
        env.reset(seed=seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        pos, act = [], []
        for _ in range(max_steps):
            _, _, tm, tc, info = env.step(inputs)
            pos.append(np.array(env.agent.position))
            act.append(np.array(info["raw_action"], dtype=float))
            if tm or tc:
                break
        outcome = "success" if info["arrive_dest"] else ("crash" if info["crash"] else
                                                          "out_of_road" if info["out_of_road"] else "timeout")
        return np.array(pos), np.array(act), outcome, type(env.engine.get_policy(env.agent.id)).__name__
    finally:
        env.close()


def main():
    import metadrive
    import metadrive.examples as mexamples
    from metadrive.version import VERSION

    # ------------------------------------------------------------------ 1
    section("1. Import, backend, weights, architecture")
    from metadrive.policy.expert_policy import ExpertPolicy  # noqa: F401  (the import being tested)
    import metadrive.examples.ppo_expert as ppo_expert_pkg
    from metadrive.examples.ppo_expert import numpy_expert
    upstream = os.path.dirname(os.path.dirname(metadrive.__file__))
    try:
        commit = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    weights_path = numpy_expert.ckpt_path
    weights = dict(np.load(weights_path))
    sha = hashlib.sha256(open(weights_path, "rb").read()).hexdigest()
    shapes = {k: list(v.shape) for k, v in weights.items()}
    n_params = int(sum(v.size for v in weights.values()))
    sig = inspect.signature(mexamples.expert)
    REPORT["import"] = dict(
        statement="from metadrive.policy.expert_policy import ExpertPolicy", ok=True,
        metadrive_version=VERSION, metadrive_commit=commit, metadrive_path=os.path.dirname(metadrive.__file__),
        expert_policy_source=inspect.getsource(ExpertPolicy),
        backend=mexamples.expert.__module__ + "." + mexamples.expert.__name__,
        backend_rule=inspect.getsource(ppo_expert_pkg).strip(),
    )
    REPORT["weights"] = dict(path=os.path.relpath(weights_path, upstream), bytes=os.path.getsize(weights_path),
                             sha256=sha, layers=shapes, n_params=n_params,
                             value_head_included=any("value" in k for k in weights))
    REPORT["architecture"] = dict(
        type="MLP (RLlib PPO 'default_policy' actor, value head removed)",
        layers=["Linear 275->256", "tanh", "Linear 256->256", "tanh", "Linear 256->4"],
        output="4 = [mean_steering, mean_throttle, log_std_steering, log_std_throttle] (state-dependent std)")
    print(json.dumps({k: REPORT["import"][k] for k in ("ok", "metadrive_version", "metadrive_commit", "backend")},
                     indent=1))
    print(REPORT["import"]["expert_policy_source"])
    print("weights:", REPORT["weights"]["path"], REPORT["weights"]["bytes"], "bytes, sha256", sha[:16], "...")
    for k, v in shapes.items():
        print(f"  {k:32s} {v}")
    print("parameters:", n_params)

    # ------------------------------------------------------------------ 2-4
    section("2-4. Observation, action head, numpy vs torch")
    import torch
    from metadrive.envs.metadrive_env import MetaDriveEnv
    from metadrive.examples.ppo_expert.torch_expert import torch_expert
    ensure_ref_map()
    env = MetaDriveEnv(make_env_config("ref", "deterministic"))
    try:
        env_obs, _ = env.reset(seed=10000)
        lidar_cfg = dict(env.agent.config["lidar"])
        mus, stds, max_backend_diff, max_mean_diff, vehicle_feat_nonzero = [], [], 0.0, 0.0, 0
        obs_dim = None
        for t in range(400):
            a_torch, obs = torch_expert(env.agent, deterministic=True, need_obs=True)
            a_numpy = numpy_expert.expert(env.agent, deterministic=True)
            obs = np.asarray(obs).reshape(-1)
            obs_dim = obs.shape[0]
            out = forward(weights, obs.astype(np.float32))
            mus.append(out[:2])
            stds.append(np.exp(out[2:]))
            max_mean_diff = max(max_mean_diff, float(np.abs(out[:2] - a_torch).max()))
            max_backend_diff = max(max_backend_diff, float(np.abs(a_numpy - a_torch).max()))
            vehicle_feat_nonzero += int(np.any(obs[19:35] != 0))
            _, _, tm, tc, info = env.step([0, 0])
            if tm or tc:
                break
        steps = t + 1
    finally:
        env.close()
    mus, stds = np.array(mus), np.array(stds)
    layout = obs_layout()
    REPORT["observation"] = dict(
        expert_obs_dim=obs_dim, env_default_obs_dim=int(env_obs.shape[0]),
        built_by="metadrive.obs.state_obs.LidarStateObservation with the expert's own vehicle_config override",
        expert_obs_override=dict(lidar=dict(num_lasers=240, distance=50, num_others=4, gaussian_noise=0.0,
                                            dropout_prob=0.0),
                                 side_detector=dict(num_lasers=0), lane_line_detector=dict(num_lasers=0),
                                 random_agent_model=False),
        env_vehicle_lidar_config_untouched=lidar_cfg,
        layout_groups={"ego state (incl. 2 road-border distances, lateral offset)": [0, 8],
                       "navigation (2 checkpoints x 5)": [9, 18],
                       "nearest 4 vehicles x (rel x, rel y, rel vx, rel vy)": [19, 34],
                       "lidar 240 rays, 50 m": [35, 274]},
        obs_correction="indices 10 and 15 are replaced by 1 - x (right-hand checkpoint distance; legacy "
                       "coordinate convention of the training run)",
        layout=layout, steps_with_any_vehicle_feature_nonzero=f"{vehicle_feat_nonzero}/{steps}")
    REPORT["action"] = dict(
        type="continuous, 2-D [steering, throttle/brake]; Gaussian policy (sample) or its mean",
        mean_range_observed=dict(min=mus.min(0).round(3).tolist(), max=mus.max(0).round(3).tolist()),
        std_observed=dict(mean=stds.mean(0).round(4).tolist(), min=stds.min(0).round(4).tolist(),
                          max=stds.max(0).round(4).tolist()),
        fraction_steps_mean_outside_unit_box=np.mean(np.abs(mus) > 1, axis=0).round(3).tolist(),
        clipping="the expert does not clip; BaseVehicle._preprocess_action clips to [-1, 1]",
        physical_mapping="steering * max_steering (40 deg for the default vehicle); throttle>0 -> engine force "
                         "* max_engine_force, throttle<0 -> brake force * max_brake_force",
        expert_signature=str(sig), deterministic_default=sig.parameters["deterministic"].default,
        expert_policy_act_calls="expert(self.control_object)  -> deterministic=False -> sampled",
        check_my_forward_matches_torch_expert_mean=max_mean_diff,
        numpy_vs_torch_backend_max_abs_diff=max_backend_diff)
    print(f"expert observation dim: {obs_dim} (env's own observation: {env_obs.shape[0]})")
    print("vehicle features non-zero in", REPORT["observation"]["steps_with_any_vehicle_feature_nonzero"],
          "steps")
    print("mean action range:", REPORT["action"]["mean_range_observed"])
    print("std (state-dependent):", REPORT["action"]["std_observed"])
    print("fraction of steps |mean| > 1 [steer, throttle]:", REPORT["action"]["fraction_steps_mean_outside_unit_box"])
    print("expert() signature:", sig, "-> ExpertPolicy samples by default")
    print(f"forward-pass check {max_mean_diff:.2e}; numpy vs torch backend {max_backend_diff:.2e}")

    # ------------------------------------------------------------------ 5
    section("5. Who drives? env.step() input vs agent_policy")
    from metadrive.policy.env_input_policy import EnvInputPolicy
    a, b = np.array([1.0, 1.0]), np.array([-1.0, -1.0])
    res = {}
    for name, cls in [("ExpertPolicy (official, sampled)", ExpertPolicy),
                      ("DeterministicExpertPolicy", DeterministicExpertPolicy),
                      ("EnvInputPolicy (MetaDrive default; control)", EnvInputPolicy)]:
        pa, aa, oa, pol = rollout(cls, a, seed=10003)
        pb, ab, ob, _ = rollout(cls, b, seed=10003)
        n = min(len(pa), len(pb))
        res[name] = dict(policy_in_engine=pol, input_A=a.tolist(), input_B=b.tolist(), steps=[len(pa), len(pb)],
                         outcome=[oa, ob], max_position_diff_m=round(float(np.abs(pa[:n] - pb[:n]).max()), 6),
                         applied_equals_input_A=bool(np.allclose(aa, a)))
        print(f"{name:45s} steps {len(pa)}/{len(pb)}  outcomes {oa}/{ob}  "
              f"max |pos_A - pos_B| = {res[name]['max_position_diff_m']:.6f} m  "
              f"applied action == input: {res[name]['applied_equals_input_A']}")
    REPORT["who_drives"] = res

    # ------------------------------------------------------------------ 6
    section("6. discrete_action=True with ExpertPolicy")
    _, acts, outcome, _ = rollout(ExpertPolicy, 0, seed=10003, max_steps=200, extra=dict(discrete_action=True))
    grid = np.linspace(-1, 1, 5)
    on_grid = np.mean(np.all(np.min(np.abs(acts[:, :, None] - grid[None, None, :]), axis=2) < 1e-6, axis=1))
    REPORT["discrete_action_flag"] = dict(
        applied_actions_on_5x5_grid_fraction=float(on_grid), example_actions=acts[:3].round(3).tolist(),
        explanation="discrete_action only changes EnvInputPolicy's input space; ExpertPolicy ignores it")
    print(f"fraction of applied actions on the 5x5 discrete grid: {on_grid:.3f}; e.g. {acts[:3].round(3).tolist()}")

    # ------------------------------------------------------------------ 7
    section("7. ScenarioEnv (real-world maps, bundled nuScenes) + ExpertPolicy")
    # Run twice: in a fresh process (the expert builds and checks its observation on first use), and in this
    # process, where the expert's module-level observation cache was already built for a MetaDriveEnv.
    probe = ("import json\nfrom metadrive.envs.scenario_env import ScenarioEnv\n"
             "from metadrive.policy.expert_policy import ExpertPolicy\n"
             "env = ScenarioEnv(dict(agent_policy=ExpertPolicy, num_scenarios=1, log_level=50))\n"
             "env.reset(seed=0)\nnav = env.agent.navigation\nr = dict(navigation=type(nav).__name__, "
             "navi_dim=nav.get_navigation_info_dim())\n"
             "try:\n    env.step([0, 0]); r['runs'] = True\n"
             "except Exception as e:\n    r.update(runs=False, error=type(e).__name__ + ': ' + str(e))\n"
             "env.close()\nprint('RESULT' + json.dumps(r))\n")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=600).stdout
    fresh = json.loads(next(line[6:] for line in out.splitlines() if line.startswith("RESULT")))
    from metadrive.envs.scenario_env import ScenarioEnv
    env = ScenarioEnv(dict(agent_policy=ExpertPolicy, num_scenarios=1, log_level=50))
    try:
        env.reset(seed=0)
        try:
            env.step([0, 0])
            cached = dict(runs=True)
        except Exception as e:
            cached = dict(runs=False, error=f"{type(e).__name__}: {e}")
    finally:
        env.close()
    REPORT["scenario_env"] = dict(
        fresh_process=fresh, after_a_MetaDriveEnv_in_same_process=cached,
        reason=f"ScenarioEnv uses {fresh['navigation']} with {fresh['navi_dim']} navigation features instead of "
               f"NodeNetworkNavigation's 10, so the expert observation is {9 + fresh['navi_dim'] + 16 + 240}-dim, "
               "not 275. On first use the expert's assert catches this; once its module-level observation is "
               "cached (first env in the process), the mismatch surfaces as a matmul shape error instead.")
    print(json.dumps(REPORT["scenario_env"], indent=1))

    # ------------------------------------------------------------------ 8
    section("8. Other learned experts shipped with MetaDrive?")
    pkg = os.path.dirname(metadrive.__file__)
    weight_files = [os.path.relpath(p, pkg) for ext in ("npz", "pt", "pth", "pkl", "ckpt", "onnx", "h5")
                    for p in glob.glob(os.path.join(pkg, "**", "*." + ext), recursive=True)
                    if "/assets/" not in p]
    import metadrive.policy as pol_pkg
    policies = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(os.path.dirname(pol_pkg.__file__),
                                                                               "*.py")) if "__" not in p)
    REPORT["other_experts"] = dict(
        weight_files_outside_assets=weight_files, policy_modules=policies,
        learned_policies=["expert_policy.ExpertPolicy (continuous PPO)"],
        note="IDMPolicy/TrajectoryIDMPolicy are rule-based traffic; LaneChangePolicy is a discrete *input* "
             "interface (PID controller), not a learned expert; the multigoal-intersection SAC expert mentioned "
             "in the docs is not shipped (no weights in the package)")
    print(json.dumps(REPORT["other_experts"], indent=1))

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "expert_inspection.json"), "w") as f:
        json.dump(REPORT, f, indent=1, default=str)
    print("\nwrote", os.path.join(RESULTS, "expert_inspection.json"))


if __name__ == "__main__":
    main()
