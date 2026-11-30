"""Paths shared by the Task 2/3 scripts. Old experiment folders are only read, never written."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)  # metadrive/
OLD_FS = os.path.join(ROOT, "static_goal_traffic_full_state")
OLD_RUN = os.path.join(OLD_FS, "runs", "full_state_ppo")
RUNS = os.path.join(HERE, "runs")
RESULTS = os.path.join(HERE, "results")
MEDIA = os.path.join(HERE, "media")
LOGS = os.path.join(HERE, "logs")

for p in (OLD_FS, os.path.join(ROOT, "static_goal_traffic"), os.path.join(ROOT, "static_goal")):
    if p not in sys.path:
        sys.path.insert(0, p)


def old_trial(seed):
    for trial in glob.glob(os.path.join(OLD_RUN, "PPO_*")):
        with open(os.path.join(trial, "params.json")) as f:
            if json.load(f)["seed"] == seed:
                return trial
    raise FileNotFoundError(f"no 1M full-state trial for seed {seed}")
