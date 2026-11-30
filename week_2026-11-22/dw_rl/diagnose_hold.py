"""Why doesn't the car HOLD at the waypoint? Replays a run's selected checkpoint on the test episodes and, on every tick
the ego is NEAR the live goal (within 2.5 m + one lane width), records which of the hold conditions fail.

    $PY week_2026-11-22/dw_rl/diagnose_hold.py --runs R0_std-learned_s0,R5_std-learned_s0 --mode det
Writes results/hold_diagnosis_<mode>.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CONDS = ("along_lane_2.5m", "inside_lane", "heading_15deg", "speed_2ms")


def episode(task):
    run, k, mode, spec = task
    import torch
    from evaluate_dw import RESULTS, checkpoints, load_policy, make_env, policy_actor, reward_of
    from dw_env import HOLD_HEADING_RAD, HOLD_LONG_M, HOLD_SPEED_MS
    torch.manual_seed(spec["map_seed"])
    np.random.seed(spec["map_seed"])
    act = policy_actor(load_policy(checkpoints(run)[k]), explore=(mode == "stoch"))
    env = make_env("test", reward_variant=reward_of(run))
    near, fails, all_but = 0, dict.fromkeys(CONDS, 0), dict.fromkeys(CONDS, 0)
    longest = 0
    try:
        obs, info = env.reset_to_spec(spec)
        while True:
            obs, r, term, trunc, info = env.step(act(obs)[0])
            d, ego, t = env.dw, env.agent, env.target()
            if d["live"].valid and t is not None:
                dl, lat, dh, width = env._goal_frame(d["live"], ego)
                if d["dist"] <= HOLD_LONG_M + width:
                    near += 1
                    ok = dict(zip(CONDS, (abs(dl) <= HOLD_LONG_M, abs(lat) + getattr(ego, "WIDTH", 1.85) / 2 <= width / 2,
                                          abs(dh) <= HOLD_HEADING_RAD, abs(ego.speed - t.speed) <= HOLD_SPEED_MS)))
                    for c in CONDS:
                        fails[c] += not ok[c]
                        all_but[c] += (not ok[c]) and all(ok[o] for o in CONDS if o != c)
            longest = max(longest, d["hold"])
            if term or trunc:
                break
    finally:
        env.close()
    return run, dict(near=near, fails=fails, only_this_fails=all_but, longest_hold=longest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--mode", default="det")
    ap.add_argument("--tag", default="reward")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from evaluate_dw import RESULTS, load_specs
    sel = json.load(open(os.path.join(RESULTS, f"selection_{a.tag}.json")))
    specs = load_specs("test")
    tasks = [(r, sel["runs"][r]["best_k"], a.mode, s) for r in a.runs.split(",") for s in specs]
    out = {r: dict(episodes=0, near_ticks=0, fails=dict.fromkeys(CONDS, 0), only_this_fails=dict.fromkeys(CONDS, 0),
                   longest_hold_hist={}) for r in a.runs.split(",")}
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
        for run, e in pool.imap_unordered(episode, tasks):
            o = out[run]
            o["episodes"] += 1
            o["near_ticks"] += e["near"]
            for c in CONDS:
                o["fails"][c] += e["fails"][c]
                o["only_this_fails"][c] += e["only_this_fails"][c]
            o["longest_hold_hist"][e["longest_hold"]] = o["longest_hold_hist"].get(e["longest_hold"], 0) + 1
    for r, o in out.items():
        n = max(o["near_ticks"], 1)
        o["fail_share"] = {c: round(o["fails"][c] / n, 3) for c in CONDS}
        o["only_this_share"] = {c: round(o["only_this_fails"][c] / n, 3) for c in CONDS}
        print(r, "near ticks", o["near_ticks"], "fail share", o["fail_share"], "only-this", o["only_this_share"])
    with open(os.path.join(RESULTS, f"hold_diagnosis_{a.mode}.json"), "w") as f:
        json.dump(out, f, indent=1)
