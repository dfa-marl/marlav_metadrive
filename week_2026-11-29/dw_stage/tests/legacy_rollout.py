"""Deterministic legacy-mode rollouts of StageEnv, used as a regression fingerprint.

    $PY week_2026-11-29/dw_stage/tests/legacy_rollout.py --write     # regenerate legacy_golden.json
legacy_golden.json was written from the code BEFORE the shared-task changes (commit aadaca0); do not regenerate it
to make a failing regression test pass.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from stage_env import StageEnv  # noqa: E402
from dynamic_waypoint import WaypointPursuitController  # noqa: E402

GOLDEN = os.path.join(HERE, "legacy_golden.json")
CASES = [("S1", "H", {}), ("S2", "H", {}), ("S3", "R0", {}), ("S4", "H2", {}), ("S5", "H3", {}),
         ("S6", "HS", {}), ("OT", "H", {}), ("S1", "H", {"lane_check": "centre"})]
EPISODES, STEPS = 2, 150


class _Goal:
    def __init__(self, wp):
        self.goal = wp


def rollout(stage, method, extra):
    env = StageEnv(dict(stage=stage, method=method, randomization_seed=11, start_seed=0, num_scenarios=5000, **extra))
    out = []
    try:
        for _ in range(EPISODES):
            obs, info = env.reset()
            ctrl = WaypointPursuitController(v_max=15.0)
            ep = dict(spec=env.spec, obs_dim=int(obs.shape[0]), obs0=[float(x) for x in obs], rewards=[],
                      obs_sum=[], hold=[], done=None)
            for k in range(STEPS):
                t = env.target()
                a, _ = ctrl.act(env.agent, _Goal(env.dw["live"]), t.speed if t is not None else 0.0)
                obs, r, term, trunc, info = env.step(a)
                ep["rewards"].append(float(r))
                ep["obs_sum"].append(float(np.sum(obs * np.linspace(0.5, 1.5, obs.shape[0]))))
                ep["hold"].append(int(info["hold_ticks"]))
                if term or trunc:
                    break
            ep["done"] = dict(steps=k + 1, success=bool(info["wp_success"]), invalid=info["goal_invalid_reason"],
                              crash=bool(info.get("crash_vehicle")), off=bool(info.get("out_of_road")))
            out.append(ep)
    finally:
        env.close()
    return out


def run_all():
    return {f"{s}/{m}/{','.join(f'{k}={v}' for k, v in e.items())}": rollout(s, m, e) for s, m, e in CASES}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=GOLDEN)
    a = ap.parse_args()
    res = run_all()
    if a.write:
        with open(a.out, "w") as f:
            json.dump(res, f)
    for k, eps in res.items():
        print(k, [(e["obs_dim"], e["done"], round(sum(e["rewards"]), 3)) for e in eps])
