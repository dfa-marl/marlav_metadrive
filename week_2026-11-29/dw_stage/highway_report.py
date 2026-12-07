"""Tables for HIGHWAY_BASELINE.md's runs from the evaluator's result files -> results/highway_report.md.

    $PY highway_report.py
"""
import collections
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
ARMS = dict(base="baseline", nonav="no navigation features", nativeobs="MetaDrive observation + goal flags",
            mdreward="MetaDrive reward H", mdppo="MetaDrive PPO settings")
GOALS = ("FRONT", "BACK", "LEFT", "RIGHT")
# HighwayEnv run ppo_maneuver69_notrack_side10_seed7_1p5m: success % on its 100 monitoring episodes (one seed)
REFERENCE = {250: 85, 500: 96, 750: 89, 1000: 95, 1250: 95, 1500: 96}
REFERENCE_FINAL = dict(success=96, collision=4, timeout=0, FRONT=78, BACK=100, LEFT=100, RIGHT=100)


def load(set_name, mode):
    """{arm: {k: [summary per seed]}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(os.path.join(RESULTS, set_name, "HW_*", f"*k_{mode}.json"))):
        run = os.path.basename(os.path.dirname(path))
        m = re.match(r"HW_HW?_cap0\.5_([a-z]+)_", run)
        if not m or m[1] not in ARMS:
            continue
        with open(path) as f:
            d = json.load(f)
        out[m[1]][d["k"]].append(d["summary"])
    return out


def cell(values):
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.0f}"
    return f"{np.mean(values):.0f} ({min(values):.0f}-{max(values):.0f})"


def main():
    lines = ["Success in % of 100 episodes; mean (min-max) over training seeds.", ""]
    val = load("validation", "det")
    ks = sorted({k for a in val.values() for k in a})
    lines += ["## Validation success by training steps (deterministic)", "",
              "| setup | seeds | " + " | ".join(f"{k}k" for k in ks) + " |", "|---|---|" + "---|" * len(ks),
              "| HighwayEnv reference (other simulator and episodes) | 1 | "
              + " | ".join(str(REFERENCE.get(k, "-")) for k in ks) + " |"]
    for arm, label in ARMS.items():
        if arm in val:
            seeds = max(len(v) for v in val[arm].values())
            lines.append(f"| {label} | {seeds} | "
                         + " | ".join(cell([s["success"] for s in val[arm].get(k, [])]) for k in ks) + " |")
    for mode, title in (("det", "deterministic"), ("stoch", "sampled actions")):
        test = load("test", mode)
        if not test:
            continue
        lines += ["", f"## Test set, 1.5M steps ({title})", "",
                  "| setup | success | vehicle crash | off road | timeout | other | " + " | ".join(GOALS) + " |",
                  "|---|" + "---|" * (5 + len(GOALS))]
        if mode == "det":
            r = REFERENCE_FINAL
            lines.append(f"| HighwayEnv reference | {r['success']} | {r['collision']} | - | {r['timeout']} | - | "
                         + " | ".join(str(r[g]) for g in GOALS) + " |")
        for arm, label in ARMS.items():
            rows = test.get(arm, {}).get(1500, [])
            if not rows:
                continue
            other = [s["goal_invalid"] + s["route_end"] + s["runtime_error"] for s in rows]
            per_goal = [cell([100.0 * s["per_goal"][g]["success"] / s["per_goal"][g]["episodes"] for s in rows])
                        for g in GOALS]
            lines.append("| " + " | ".join([label] + [cell([s[k] for s in rows]) for k in
                         ("success", "crash_vehicle", "off_road", "timeout")] + [cell(other)] + per_goal) + " |")
    text = "\n".join(lines) + "\n"
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "highway_report.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
