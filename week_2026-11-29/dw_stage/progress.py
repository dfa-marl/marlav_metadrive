"""Print training curves (every n-th iteration) for runs: steps, return, length, success/crash/off-road, entropy."""
import glob
import sys

import pandas as pd

C = {"t": "timesteps_total", "R": "episode_reward_mean", "len": "episode_len_mean",
     "succ": "custom_metrics/success_rate_mean", "crash": "custom_metrics/crash_rate_mean",
     "oor": "custom_metrics/out_of_road_rate_mean", "ent": "info/learner/default_policy/learner_stats/entropy",
     "vfev": "info/learner/default_policy/learner_stats/vf_explained_var"}
every = int(sys.argv[2]) if len(sys.argv) > 2 else 5
for run in sys.argv[1].split(","):
    f = glob.glob(f"runs/{run}/PPO*/progress.csv")
    if not f:
        print(run, "no progress yet")
        continue
    d = pd.read_csv(f[0])
    x = d[[v for v in C.values() if v in d]]
    x.columns = [k for k, v in C.items() if v in d]
    print(run)
    print(pd.concat([x.iloc[::every], x.iloc[-1:]]).drop_duplicates().round(3).to_string(index=False))
