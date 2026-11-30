"""Sanity checks of DynamicWaypointEnv before any training.

  * observation: shape 152, inside [-1, 1], no NaN; how often each extra feature is clipped
  * episode endings for a scripted controller (last week's WaypointPursuitController tracking the LIVE goal,
    driven through env.step) - a check that the success test is reachable, not a baseline the policy is held to
    and for uniformly random actions, on N random training episodes
  * goal-invalid rate and reasons, reward ranges, target spawn statistics

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-22/dw_rl/sanity_check.py --episodes 40
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dw_env import EXTRA_FEATURES, OUTCOMES, DynamicWaypointEnv, outcome  # noqa: E402
from dynamic_waypoint import WaypointPursuitController  # noqa: E402


class _Goal:  # the controller reads goal.goal (a Waypoint)
    def __init__(self, wp):
        self.goal = wp


def run(env, policy, episodes, rng):
    rows, extra_clip, obs_bad = [], np.zeros(len(EXTRA_FEATURES)), 0
    for ep in range(episodes):
        obs, info = env.reset()
        ctrl = WaypointPursuitController(v_max=15.0)
        total, rewards, n = 0.0, [], 0
        while True:
            if not (obs.shape == env.observation_space.shape and np.all(np.isfinite(obs))
                    and obs.min() >= -1 and obs.max() <= 1):
                obs_bad += 1
            raw_extra = env.goal_features(env.agent)
            extra_clip += np.abs(raw_extra) > 1
            if policy == "scripted":
                t = env.target()
                # reference controller only: it tracks the LIVE goal (the policy sees the held one)
                a, _ = ctrl.act(env.agent, _Goal(env.dw["live"]), t.speed if t is not None else 0.0)
            else:
                a = rng.uniform(-1, 1, size=2).astype(np.float32)
            obs, r, term, trunc, info = env.step(a)
            total += r
            rewards.append(r)
            n += 1
            if term or trunc:
                break
        rows.append(dict(policy=policy, outcome=outcome(info), steps=n, reward=round(total, 2),
                         min_step_reward=round(min(rewards), 3), max_step_reward=round(max(rewards), 3),
                         invalid_reason=info.get("goal_invalid_reason"), min_dist=info.get("wp_min_dist"),
                         in_region_ever=info.get("wp_in_region_ever"), overshoot=info.get("wp_overshoot_ticks"),
                         passed_target=info.get("wp_passed_target_ticks"), success_tick=info.get("wp_success_tick"),
                         density=env.spec["traffic_density"], blocks=env.spec["blocks"],
                         route_m=env.spec["route_length_m"], gap_m=env.spec["target"]["gap_m"],
                         target_kmh=env.spec["target"]["speed_kmh"],
                         lane_change=env.spec["target"]["change_at_tick"] is not None))
        print(policy, ep, rows[-1]["outcome"], n, rows[-1]["reward"], rows[-1]["invalid_reason"], flush=True)
    return rows, extra_clip, obs_bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "sanity_check.json"))
    a = ap.parse_args()
    env = DynamicWaypointEnv(dict(randomization_seed=7, start_seed=0, num_scenarios=5000))
    rng = np.random.default_rng(0)
    try:
        print("observation space", env.observation_space)
        summary = {}
        for policy in ("scripted", "random"):
            rows, clip, bad = run(env, policy, a.episodes, rng)
            c = collections.Counter(r["outcome"] for r in rows)
            summary[policy] = dict(
                outcomes={o: c.get(o, 0) for o in OUTCOMES}, mean_steps=float(np.mean([r["steps"] for r in rows])),
                invalid_reasons=dict(collections.Counter(r["invalid_reason"] for r in rows if r["invalid_reason"])),
                step_reward_range=[min(r["min_step_reward"] for r in rows), max(r["max_step_reward"] for r in rows)],
                obs_out_of_spec_steps=int(bad),
                extra_feature_clipped_steps={n: int(k) for (n, _), k in zip(EXTRA_FEATURES, clip) if k},
                rows=rows)
            print(policy, summary[policy]["outcomes"], summary[policy]["invalid_reasons"], flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(dict(observation_dim=int(env.observation_space.shape[0]), **summary), f, indent=1, default=str)
    finally:
        env.close()
