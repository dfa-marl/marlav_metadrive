"""Exact McNemar tests (paired, same 100 test episodes): every reward variant vs R0, for success and vehicle crash.

    $PY week_2026-11-22/dw_rl/stats_reward.py --tag reward      -> results/<tag>_mcnemar.csv
"""
import argparse
import csv
import json
import os

from scipy.stats import binomtest

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def outcomes(sel, run, mode):
    k = sel["runs"][run]["best_k"]
    with open(os.path.join(RESULTS, "test", run, f"{k}k_{mode}.json")) as f:
        return {e["map_seed"]: e["outcome"] for e in json.load(f)["episodes"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="reward")
    ap.add_argument("--base", default="R0_std-learned_s0")
    a = ap.parse_args()
    with open(os.path.join(RESULTS, f"selection_{a.tag}.json")) as f:
        sel = json.load(f)
    rows = []
    for mode in ("det", "stoch"):
        base = outcomes(sel, a.base, mode)
        for run in sel["runs"]:
            if run == a.base:
                continue
            o = outcomes(sel, run, mode)
            row = dict(mode=mode, run=run)
            for oc in ("success", "crash_vehicle"):
                b = sum(base[s] == oc and o[s] != oc for s in base)
                c = sum(base[s] != oc and o[s] == oc for s in base)
                row.update({f"{oc}_base": sum(v == oc for v in base.values()), f"{oc}_run": sum(v == oc for v in o.values()),
                            f"{oc}_base_only": b, f"{oc}_run_only": c,
                            f"{oc}_p": round(binomtest(b, b + c).pvalue, 4) if b + c else 1.0})
            rows.append(row)
            print(row)
    with open(os.path.join(RESULTS, f"{a.tag}_mcnemar.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
