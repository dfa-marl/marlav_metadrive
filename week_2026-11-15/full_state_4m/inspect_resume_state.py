"""Task 2, step 1: verify what the existing 1M full-state checkpoints contain before resuming them.

Reads (never writes) static_goal_traffic_full_state/runs/full_state_ppo/*/checkpoint_000250 and records:
  * completed env steps / iterations (Tune + RLlib counters)
  * observation space, action space, PPO model and hyper-parameters (params.json vs ppo_config())
  * whether policy weights, Adam optimizer state, KL coefficient and global timestep are stored
  * env config (map, spawn, destination, traffic, horizon, reward coefficients)

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/full_state_4m/inspect_resume_state.py
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import OLD_FS, OLD_RUN, RESULTS, old_trial  # noqa: E402

sys.path.insert(0, OLD_FS)
from full_state_env import StaticGoalTrafficFullStateEnv  # noqa: E402
from train_static_goal import ppo_config  # noqa: E402  (static_goal/ is on sys.path via paths.py)


def describe(x, depth=0):
    if isinstance(x, dict):
        return {str(k): describe(v, depth + 1) for k, v in x.items()} if depth < 4 else f"dict({len(x)})"
    if isinstance(x, (list, tuple)):
        return f"{type(x).__name__}(len={len(x)})"
    if isinstance(x, np.ndarray):
        return f"ndarray{list(x.shape)}"
    if hasattr(x, "shape"):
        return f"{type(x).__name__}{list(x.shape)}"
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return type(x).__name__


def main():
    out = dict(checkpoints={})
    for seed in (0, 1, 2):
        trial = old_trial(seed)
        ck = os.path.join(trial, "checkpoint_000250")
        with open(os.path.join(trial, "params.json")) as f:
            params = json.load(f)
        with open(os.path.join(ck, "algorithm_state.pkl"), "rb") as f:
            algo = pickle.load(f)
        with open(os.path.join(ck, "policies", "default_policy", "policy_state.pkl"), "rb") as f:
            pol = pickle.load(f)
        # RLlib 2.2 checkpoint format 1.0: the algorithm state holds counters + config; each policy's weights,
        # optimizer, KL coefficient and timestep live in policies/<id>/policy_state.pkl
        wpol = pol
        opt = wpol.get("_optimizer_variables")
        rows = open(os.path.join(trial, "progress.csv")).read().splitlines()
        header = rows[0].split(",")
        last = dict(zip(header, rows[-1].split(",")))
        weights = wpol["weights"]
        out["checkpoints"][seed] = dict(
            path=ck,
            files=sorted(os.listdir(ck)),
            algorithm_state_keys=sorted(algo.keys()),
            counters=algo.get("counters"),
            progress_last_row=dict(training_iteration=int(last["training_iteration"]),
                                   timesteps_total=int(last["timesteps_total"]),
                                   episode_reward_mean=float(last["episode_reward_mean"]),
                                   success=float(last["success"]) if last.get("success") else None),
            policy_state_keys=sorted(wpol.keys()),
            weights={k: list(np.shape(v)) for k, v in weights.items()},
            n_params=int(sum(np.size(v) for v in weights.values())),
            optimizer_state_saved=opt is not None and len(opt) > 0,
            optimizer_state=describe(opt[0]) if opt else None,
            adam_step=(int(next(iter(opt[0]["state"].values()))["step"]) if opt and opt[0].get("state") else None),
            current_kl_coeff=wpol.get("current_kl_coeff"),
            global_timestep=wpol.get("global_timestep"),
            num_grad_updates=wpol.get("num_grad_updates"),
            log_std_output_bias=[float(v) for v in np.asarray(weights["_logits._model.0.bias"])[2:]],
            algorithm_config_matches_params_json={k: algo["config"].get(k) == params.get(k) for k in (
                "lr", "lambda", "train_batch_size", "sgd_minibatch_size", "num_sgd_iter", "seed")},
            observation_filter=str(algo["config"].get("observation_filter")),
            seed=params["seed"],
            ppo_hyperparameters={k: algo["config"].get(k) for k in (
                "lr", "lambda", "gamma", "clip_param", "vf_clip_param", "kl_coeff", "kl_target", "entropy_coeff",
                "vf_loss_coeff", "num_sgd_iter", "sgd_minibatch_size", "train_batch_size", "rollout_fragment_length",
                "num_workers", "framework", "use_gae", "grad_clip", "batch_mode", "normalize_actions", "clip_actions",
                "seed")},
            model={k: algo["config"]["model"].get(k) for k in ("fcnet_hiddens", "fcnet_activation", "free_log_std", "vf_share_layers")},
        )
    # hyper-parameters that the resumed run will use (same ppo_config() import as the original run)
    cfg = ppo_config(4, 4000)
    out["ppo_config_now"] = {k: v for k, v in cfg.items() if k != "env"}
    env = StaticGoalTrafficFullStateEnv(dict(spawn_seed=0, traffic_seed=0))
    try:
        obs, info = env.reset()
        c = env.config
        out["env"] = dict(
            class_name="StaticGoalTrafficFullStateEnv (static_goal_traffic_full_state/full_state_env.py)",
            observation_space=str(env.observation_space), observation_dim=int(obs.shape[0]),
            action_space=str(env.action_space),
            map=c["map"], num_scenarios=c["num_scenarios"], start_seed=c["start_seed"], horizon=c["horizon"],
            traffic_density=c["traffic_density"], traffic_mode=str(c["traffic_mode"]), random_traffic=c["random_traffic"],
            spawn_seed_training=None, traffic_seed_training=None,
            agent_config={k: str(v) for k, v in c["agent_configs"]["default_agent"].items()
                          if k in ("spawn_lane_index", "destination", "spawn_longitude")},
            num_traffic_vehicles=info["num_traffic_vehicles"],
            reward=dict(success_reward=c["success_reward"], out_of_road_penalty=c["out_of_road_penalty"],
                        crash_vehicle_penalty=c["crash_vehicle_penalty"], crash_object_penalty=c["crash_object_penalty"],
                        driving_reward=c["driving_reward"], speed_reward=c["speed_reward"],
                        use_lateral_reward=c["use_lateral_reward"]),
            decision_repeat=c["decision_repeat"], physics_world_step_size=c["physics_world_step_size"],
            discrete_action=c["discrete_action"],
        )
    finally:
        env.close()
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "resume_state_check.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    for s, d in out["checkpoints"].items():
        print(f"seed {s}: iter {d['progress_last_row']['training_iteration']} steps {d['progress_last_row']['timesteps_total']}"
              f"  counters {d['counters']}  optimizer saved {d['optimizer_state_saved']} adam step {d['adam_step']}"
              f"  kl_coeff {d['current_kl_coeff']}  global_timestep {d['global_timestep']}  config match "
              f"{d['algorithm_config_matches_params_json']}")
        print("   hyper", d["ppo_hyperparameters"], "\n   model", {k: d["model"].get(k) for k in (
            "fcnet_hiddens", "fcnet_activation", "free_log_std", "vf_share_layers")})
    print(json.dumps(out["env"], indent=1))


if __name__ == "__main__":
    main()
