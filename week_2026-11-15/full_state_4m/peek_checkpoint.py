"""Print the structure of an RLlib 2.2 algorithm_state.pkl (debug helper for inspect_resume_state.py)."""
import pickle
import sys

import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402,F401  (puts the old experiment modules on sys.path for unpickling)

a =pickle.load(open(sys.argv[1], "rb"))
print("top keys", list(a.keys()))
print("counters", a.get("counters"))
pol = a if "weights" in a else None
if pol is None:
    w = a["worker"]
    w = pickle.loads(w) if isinstance(w, bytes) else w
    print("worker keys", list(w.keys()))
    for k, v in w.items():
        if isinstance(v, dict):
            print(" ", k, "->", {kk: str(vv)[:120] for kk, vv in v.items()})
    pol = w.get("state", w.get("policy_states", {})).get("default_policy")
if pol is not None:
    print("policy keys", list(pol.keys()))
    for k, v in pol.items():
        if k == "weights":
            print("  weights", {n: np.shape(x) for n, x in v.items()})
        elif k == "_optimizer_variables":
            print("  optimizer list len", len(v))
            s = v[0]["state"]
            first = next(iter(s))
            print("   param_groups", v[0]["param_groups"])
            print("   state[", first, "]", {kk: getattr(x, "shape", x) for kk, x in s[first].items()})
        else:
            print(" ", k, str(v)[:300])
