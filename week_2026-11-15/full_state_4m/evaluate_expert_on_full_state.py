"""MetaDrive's bundled PPO ExpertPolicy on the full-state task's held-out TEST episodes (seeds 0, 1 x 50 = 100).

Same env, same episodes, same per-episode noise seed as evaluate_4m.py:
  * StaticGoalTrafficFullStateEnv (map X, fixed east destination, 6 IDM cars at density 0.2, 300-step horizon,
    MetaDrive default reward), one fresh env per episode with the spawn / traffic RNG streams replayed;
  * the expert drives through agent_policy (its own 275-dim observation; the env's 137-dim observation is ignored),
    exactly as in expert_policy_baseline/;
  * sampling noise: np.random.seed(seed * 1000 + episode) after reset (the expert samples with numpy).
Modes: "stoch" = official ExpertPolicy (Gaussian sample), "det" = DeterministicExpertPolicy (Gaussian mean).
Nothing is trained; no earlier folder is written to.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/full_state_4m/evaluate_expert_on_full_state.py --workers 2
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS  # noqa: E402  (also puts the old env modules on sys.path)

ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "expert_policy_baseline"))

TEST_SEEDS = (0, 1)
EPISODES_PER_SEED = 50
OUTCOMES = ("goal_reached", "crash_vehicle", "out_of_road", "crash_other", "timeout")


def run_episode(mode, seed, ep):
    from metadrive.policy.expert_policy import ExpertPolicy
    from configs import DeterministicExpertPolicy
    from evaluate_4m import episode_env
    from evaluate_traffic import episode_outcome
    env = episode_env(seed, ep)
    env.config.update(dict(agent_policy=DeterministicExpertPolicy if mode == "det" else ExpertPolicy))
    try:
        obs, info = env.reset()
        np.random.seed(seed * 1000 + ep)
        assert type(env.engine.get_policy(env.agent.id)).__name__ == (
            "DeterministicExpertPolicy" if mode == "det" else "ExpertPolicy")
        spawn = env.config["agent_configs"]["default_agent"]
        row = dict(seed=seed, episode=ep, traffic_seed=info["traffic_seed"],
                   spawn_lane=int(spawn["spawn_lane_index"][2]),
                   spawn_longitude=round(float(spawn["spawn_longitude"]), 3))
        total, n, xs = 0.0, 0, []
        while True:
            obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0]))  # ignored: agent_policy drives
            total += reward
            n += 1
            xs.append(float(env.agent.position[0]))
            if terminated or truncated:
                break
        row.update(episode_outcome(info), reward=float(total), steps=n, final_x=xs[-1],
                   final_y=float(env.agent.position[1]), route_completion=float(info.get("route_completion", np.nan)))
        return row
    finally:
        env.close()


def run_group(mode):
    t0 = time.time()
    rows = [run_episode(mode, s, ep) for s in TEST_SEEDS for ep in range(EPISODES_PER_SEED)]
    summ = dict(episodes=len(rows), **{k: int(sum(r[k] for r in rows)) for k in OUTCOMES})
    summ["mean_reward"] = float(np.mean([r["reward"] for r in rows]))
    ok = [r["steps"] * 0.1 for r in rows if r["goal_reached"]]
    summ["mean_time_to_goal_s"] = float(np.mean(ok)) if ok else None
    name = f"expert_{mode}"
    os.makedirs(os.path.join(RESULTS, "test"), exist_ok=True)
    with open(os.path.join(RESULTS, "test", f"{name}.json"), "w") as f:
        json.dump(dict(group=name, set="test", policy="MetaDrive ExpertPolicy (bundled weights)", mode=mode,
                       summary=summ, episodes=rows, wall_s=round(time.time() - t0, 1)), f, indent=1)
    print(f"{name:12s} success {summ['goal_reached']:3d} veh {summ['crash_vehicle']:3d} off {summ['out_of_road']:3d} "
          f"other {summ['crash_other']:3d} tout {summ['timeout']:3d} R {summ['mean_reward']:6.1f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="stoch,det")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="2 episodes of seed 0, printed only")
    a = ap.parse_args()
    if a.smoke:
        for m in a.modes.split(","):
            for ep in range(2):
                print(m, run_episode(m, 0, ep))
        sys.exit()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(run_group, a.modes.split(",")))
