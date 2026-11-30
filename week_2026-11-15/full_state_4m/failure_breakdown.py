"""Error types of the full-state PPO vs MetaDrive's ExpertPolicy on the same 100 held-out test episodes.

For every failed episode: outcome, where it ended (before / inside / after the 4-way intersection, from the final x
position and the intersection's lane extents on map X), the ego speed on the last step, and the time of failure.
Reads results/test/*.json (+ steps/*.npz for the PPO groups); writes results/test_failure_breakdown.{json,csv}.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/full_state_4m/failure_breakdown.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS  # noqa: E402

GROUPS = {
    "s2_1000k_stoch": "Full-state PPO, seed 2 at 1M, sampled (selected)",
    "s2_1000k_det": "Full-state PPO, seed 2 at 1M, deterministic",
    "s2_250k_det": "Full-state PPO, seed 2 at 250k, deterministic (best deterministic)",
    "s0_4000k_stoch": "Full-state PPO, seed 0 at 4M, sampled",
    "s1_4000k_stoch": "Full-state PPO, seed 1 at 4M, sampled",
    "s2_4000k_stoch": "Full-state PPO, seed 2 at 4M, sampled",
    "expert_stoch": "MetaDrive ExpertPolicy, sampled (official)",
    "expert_det": "MetaDrive ExpertPolicy, mean action",
}
OUTCOMES = ("crash_vehicle", "out_of_road", "crash_other", "timeout")


def intersection_x_range():
    from evaluate_4m import episode_env
    env = episode_env(0, 0)
    try:
        env.reset()
        xs = []
        block = [b for b in env.current_map.blocks if type(b).__name__ == "StdInterSection"][0]
        for start, ends in block.block_network.graph.items():
            for end, lanes in ends.items():
                for lane in lanes:
                    for s in np.linspace(0, lane.length, 20):
                        xs.append(lane.position(s, 0)[0])
        # the block network also holds the exit roads; the junction itself is where the turning lanes are
        inner = []
        for start, ends in block.block_network.graph.items():
            for end, lanes in ends.items():
                if any(type(l).__name__ == "CircularLane" for l in lanes):  # turning lanes = inside the junction
                    for lane in lanes:
                        for s in np.linspace(0, lane.length, 20):
                            inner.append(lane.position(s, 0)[0])
        return float(min(inner)), float(max(inner)), float(min(xs)), float(max(xs))
    finally:
        env.close()


def load_group(name):
    with open(os.path.join(RESULTS, "test", f"{name}.json")) as f:
        d = json.load(f)
    rows = d["episodes"]
    if not name.startswith("expert"):
        z = np.load(os.path.join(RESULTS, "test", "steps", f"{name}.npz"))
        st, idx = z["steps"], z["episode_index"]
        for i, r in enumerate(rows):
            last = st[idx == i][-1]
            r["final_x"], r["final_speed"] = float(last[9]), float(last[8])
    return rows


def outcome(r):
    if r["goal_reached"]:
        return "success"
    return next(k for k in OUTCOMES if r[k])


if __name__ == "__main__":
    x_in0, x_in1, x_blk0, x_blk1 = intersection_x_range()
    print(f"junction (turning lanes) x in [{x_in0:.1f}, {x_in1:.1f}] m; intersection block x in [{x_blk0:.1f}, {x_blk1:.1f}]")
    where = lambda x: "before junction" if x < x_in0 else ("inside junction" if x <= x_in1 else "after junction")
    out, flat = {}, []
    for name, label in GROUPS.items():
        path = os.path.join(RESULTS, "test", f"{name}.json")
        if not os.path.exists(path):
            print("missing", name)
            continue
        rows = load_group(name)
        g = dict(label=label, episodes=len(rows), outcomes={}, by_location={}, final_speed_ms={}, time_s={})
        for o in ("success",) + OUTCOMES:
            sel = [r for r in rows if outcome(r) == o]
            g["outcomes"][o] = len(sel)
            if o == "success" or not sel:
                if o == "success" and sel:
                    g["time_s"][o] = round(float(np.mean([r["steps"] * 0.1 for r in sel])), 1)
                continue
            locs = {}
            for r in sel:
                locs[where(r["final_x"])] = locs.get(where(r["final_x"]), 0) + 1
            g["by_location"][o] = locs
            if "final_speed" in sel[0]:
                g["final_speed_ms"][o] = round(float(np.median([r["final_speed"] for r in sel])), 1)
            g["time_s"][o] = round(float(np.median([r["steps"] * 0.1 for r in sel])), 1)
        out[name] = g
        for r in rows:
            flat.append(dict(group=name, seed=r["seed"], episode=r["episode"], outcome=outcome(r),
                             location="" if outcome(r) == "success" else where(r["final_x"]),
                             final_x=round(r["final_x"], 2), final_speed_ms=round(r.get("final_speed", np.nan), 1),
                             time_s=round(r["steps"] * 0.1, 1)))
        print(f"{name:15s} {g['outcomes']}  where {g['by_location']}  speed {g['final_speed_ms']}  t {g['time_s']}")
    meta = dict(junction_x=[x_in0, x_in1], intersection_block_x=[x_blk0, x_blk1],
                note="location from the final ego x; junction = extent of the intersection's turning lanes")
    with open(os.path.join(RESULTS, "test_failure_breakdown.json"), "w") as f:
        json.dump(dict(meta=meta, groups=out), f, indent=1)
    with open(os.path.join(RESULTS, "test_failure_breakdown.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
