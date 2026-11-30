"""Sanity check per stage before training: scripted controller (last week's WaypointPursuitController on the live
goal) and uniform-random actions; outcomes, rewards (R0 and H), observation range.

    PY=~/.venvs/metadrive-static-goal/bin/python
    PYTHONDONTWRITEBYTECODE=1 $PY week_2026-11-29/dw_stage/sanity.py --stages S1,S3 --episodes 30
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stage_env import OUTCOMES, StageEnv, outcome  # noqa: E402
from dynamic_waypoint import WaypointPursuitController  # noqa: E402


class _Goal:
    def __init__(self, wp):
        self.goal = wp


class OvertakeController(WaypointPursuitController):
    """Reference only (OT stage feasibility): the pursuit controller (speed law on the real goal), but while a slow
    blocker is between 25 m ahead and 8 m behind the ego (blocker-lane frame) it steers to an adjacent lane, using
    its own PID pair so the base PIDs are called once per tick as before."""

    STEER_MAX = 0.3

    def __init__(self, v_max=12.0):
        super().__init__(v_max)
        from metadrive.component.vehicle.PID_controller import PIDController as PID
        self.side_heading_pid, self.side_lateral_pid = PID(1.7, 0.01, 3.5), PID(0.3, .002, 0.05)

    def act(self, ego, goal, target_speed, blocker=None):
        from metadrive.utils.math import wrap_to_pi
        a, gap = super().act(ego, goal, target_speed)
        if blocker is None or blocker.lane is None or not goal.goal.valid:
            return a, gap
        e_long, _ = blocker.lane.local_coordinates(ego.position)
        b_long, _ = blocker.lane.local_coordinates(blocker.position)
        if -25.0 < e_long - b_long < 8.0:
            g = goal.goal.lane_index[2]
            lanes = ego.navigation.current_ref_lanes
            side = g - 1 if g - 1 >= 0 else g + 1
            lane = lanes[min(side, len(lanes) - 1)]
            long, lat = lane.local_coordinates(ego.position)
            steer = self.side_heading_pid.get_result(-wrap_to_pi(lane.heading_theta_at(long + 1) - ego.heading_theta))
            steer += self.side_lateral_pid.get_result(-lat)
            a = np.array([np.clip(steer, -1, 1), a[1]], dtype=np.float32)
        a[0] = np.clip(a[0], -self.STEER_MAX, self.STEER_MAX)  # gentle lane changes (abrupt ones left the road)
        return a, gap


def run(stage, method, policy, episodes, lane_check="body"):
    env = StageEnv(dict(stage=stage, method=method, randomization_seed=7, start_seed=0, num_scenarios=5000,
                        lane_check=lane_check))
    rng = np.random.default_rng(0)
    rows, bad = [], 0
    try:
        for ep in range(episodes):
            obs, info = env.reset()
            ctrl = OvertakeController(v_max=15.0)
            total, n, bonus = 0.0, 0, 0.0
            while True:
                bad += int(not (np.all(np.isfinite(obs)) and obs.min() >= -1 and obs.max() <= 1))
                if policy == "scripted":
                    t = env.target()
                    a, _ = ctrl.act(env.agent, _Goal(env.dw["live"]), t.speed if t is not None else 0.0, env.blocker())
                else:
                    a = rng.uniform(-1, 1, size=2).astype(np.float32)
                obs, r, term, trunc, info = env.step(a)
                total += r
                n += 1
                if term or trunc:
                    break
            t = env.spec["target"]
            rows.append(dict(outcome=outcome(info), steps=n, reward=round(total, 1), same_lane=t["lane"] == t["ego_lane"],
                             gap=t["gap_m"], kmh=t["speed_kmh"], min_dist=info.get("wp_min_dist"),
                             invalid=info.get("goal_invalid_reason"), passed_blocker=info.get("passed_blocker")))
    finally:
        env.close()
    c = collections.Counter(r["outcome"] for r in rows)
    return dict(outcomes={o: c.get(o, 0) for o in OUTCOMES},
                success_same_lane=f'{sum(r["outcome"] == "success" and r["same_lane"] for r in rows)}/{sum(r["same_lane"] for r in rows)}',
                success_other_lane=f'{sum(r["outcome"] == "success" and not r["same_lane"] for r in rows)}/{sum(not r["same_lane"] for r in rows)}',
                mean_reward=float(np.mean([r["reward"] for r in rows])), obs_out_of_range_steps=bad,
                invalid=dict(collections.Counter(r["invalid"] for r in rows if r["invalid"])), rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="S1,S3")
    ap.add_argument("--methods", default="R0,H")
    ap.add_argument("--policies", default="scripted,random")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "sanity.json"))
    a = ap.parse_args()
    out = {}
    for stage in a.stages.split(","):
        for method in a.methods.split(","):
            for policy in a.policies.split(","):
                s = run(stage, method, policy, a.episodes)
                out[f"{stage}/{method}/{policy}"] = s
                print(stage, method, policy, s["outcomes"], "same", s["success_same_lane"], "other",
                      s["success_other_lane"], "R", round(s["mean_reward"], 1), "bad obs", s["obs_out_of_range_steps"],
                      s["invalid"], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
