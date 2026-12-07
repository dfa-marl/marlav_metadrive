"""Sanity checks of the passing sequence before any training.

  * observation: shape (152 + 5 + 2), inside [-1, 1], no NaN, on every step (also on stage-switch steps)
  * a scripted controller (week_2026-11-15 WaypointPursuitController tracking the LIVE goal, faster top speed so it
    can pass) - a check that every stage is reachable, not a baseline - and uniformly random actions
  * per episode: stages completed, final outcome, reward on the stage-switch ticks

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-29/task_sequence/sanity_sequence.py --episodes 20
"""
import argparse
from collections import Counter
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from passing import make_passing_env  # noqa: E402
from relative_goal_env import outcome  # noqa: E402
from dynamic_waypoint import WaypointPursuitController  # noqa: E402


class _Goal:  # WaypointPursuitController reads goal.goal (a Waypoint)
    def __init__(self, wp):
        self.goal = wp


def run(env, policy, episodes, seed):
    rows = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        resamples = info["plan_resamples"]
        ctl = WaypointPursuitController(v_max=15.0)
        done, switch_rewards = False, []
        while not done:
            assert obs.shape == env.observation_space.shape and np.all(np.isfinite(obs)), obs.shape
            assert obs.min() >= -1.0 and obs.max() <= 1.0, (obs.min(), obs.max())
            if policy == "scripted":
                t = env.base.target()
                action, _ = ctl.act(env.base.agent, _Goal(env.base.dw["live"]), t.speed if t is not None else 0.0)
            else:
                action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            if info["task_completed"]:
                switch_rewards.append(round(r, 2))
            done = term or trunc
        end = ("sequence_success" if info["sequence_success"] else info.get("termination_reason")
               or ("target_lost(truncated)" if info.get("target_lost") else outcome(info)))
        rows.append(dict(stages=info["completed_tasks"], end=end, side=info["planned_side"],
                         ticks=int(env.base.episode_lengths[next(iter(env.base.agents))]), switch_rewards=switch_rewards,
                         plan_resamples=resamples, stage_ends=[h["tick"] for h in info["task_history"]],
                         invalid=info.get("goal_invalid_reason") or info.get("task_failure"),
                         target_speed=round(env.base.target().speed, 2) if env.base.target() else None))
        print(policy, ep, rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    env = make_passing_env(dict(num_scenarios=5000, start_seed=0, randomization_seed=a.seed), seed=a.seed)
    try:
        for policy in ("scripted", "random"):
            rows = run(env, policy, a.episodes, a.seed)
            print(f"\n{policy}: stages completed {dict(sorted(Counter(r['stages'] for r in rows).items()))}, "
                  f"endings {dict(Counter(r['end'] for r in rows))}\n")
    finally:
        env.close()
