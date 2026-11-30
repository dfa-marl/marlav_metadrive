"""Exact McNemar tests on paired test episodes (same episode set, deterministic actions): success A vs B.

    $PY week_2026-11-29/dw_stage/stats.py   (pairs listed in results/summary_config.json under "pairs")
"""
import json
import os

from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def outcomes(run, k):
    d = json.load(open(os.path.join(R, "test", run, f"{k}k_det.json")))
    return {r["episode"]: r["outcome"] == "success" for r in d["episodes"]}


def mcnemar(a, b):
    eps = sorted(set(a) & set(b))
    only_a = sum(a[e] and not b[e] for e in eps)
    only_b = sum(b[e] and not a[e] for e in eps)
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return dict(n=len(eps), success_a=sum(a[e] for e in eps), success_b=sum(b[e] for e in eps), only_a=only_a,
                only_b=only_b, p=p)


if __name__ == "__main__":
    cfg = json.load(open(os.path.join(R, "summary_config.json")))
    out = []
    for name, (ra, ka), (rb, kb) in cfg["pairs"]:
        s = mcnemar(outcomes(ra, ka), outcomes(rb, kb))
        out.append(dict(name=name, a=[ra, ka], b=[rb, kb], **s))
        print(f"{name:45s} {s['success_a']:3d} vs {s['success_b']:3d}  (only A {s['only_a']}, only B {s['only_b']})  "
              f"p = {s['p']:.2g}")
    json.dump(out, open(os.path.join(R, "test_mcnemar.json"), "w"), indent=1)
