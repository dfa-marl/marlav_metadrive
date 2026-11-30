"""Seed check: R0 vs R5, 3 seeds x 100 test episodes. Per-seed table + pooled exact McNemar (seed i of R0 paired with
seed i of R5 on the same episode). Writes results/seed_check.csv and prints the pooled tests.

    $PY week_2026-11-22/dw_rl/seed_stats.py
"""
import csv
import json
import os

from scipy.stats import binomtest

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEL = {}
for tag in ("reward", "seeds"):
    with open(os.path.join(RESULTS, f"selection_{tag}.json")) as f:
        SEL.update(json.load(f)["runs"])


def outcomes(run, mode):
    with open(os.path.join(RESULTS, "test", run, f"{SEL[run]['best_k']}k_{mode}.json")) as f:
        return {e["map_seed"]: e["outcome"] for e in json.load(f)["episodes"]}


rows = []
for r in ("R0", "R5"):
    for s in (0, 1, 2):
        run = f"{r}_std-learned_s{s}"
        det, st = outcomes(run, "det"), outcomes(run, "stoch")
        rows.append(dict(reward=r, seed=s, best_k=SEL[run]["best_k"], val_det_success=SEL[run]["det"]["success"],
                         test_det_success=sum(v == "success" for v in det.values()),
                         test_det_crash=sum(v == "crash_vehicle" for v in det.values()),
                         test_stoch_success=sum(v == "success" for v in st.values()),
                         test_stoch_crash=sum(v == "crash_vehicle" for v in st.values())))
with open(os.path.join(RESULTS, "seed_check.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for mode in ("det", "stoch"):
    for oc in ("success", "crash_vehicle"):
        b = c = na = nb = 0
        for s in (0, 1, 2):
            A, B = outcomes(f"R0_std-learned_s{s}", mode), outcomes(f"R5_std-learned_s{s}", mode)
            for m in A:
                a, bb = A[m] == oc, B[m] == oc
                na, nb, b, c = na + a, nb + bb, b + (a and not bb), c + (bb and not a)
        print(f"{mode:5s} {oc:13s} R0 {na:3d}/300  R5 {nb:3d}/300  R0-only {b}  R5-only {c}  p={binomtest(b, b + c).pvalue:.2g}")
