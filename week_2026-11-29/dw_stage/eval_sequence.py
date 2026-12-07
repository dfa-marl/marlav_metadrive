"""Zero-training chain test: run single-goal HW policies on chains of six goals (sequence_env.py), deterministic.

    $PY eval_sequence.py [--episodes 200] [--workers 4]

Two chain regimes on matched episodes (same lanes, car speed and first goal):
  any       "any sensible chain": every later goal uniform over four, as HighwayEnv samples (episodes.json)
  forward   "forward-centric": no handoff where moving straight into the new goal's lane would hit the car
            (episodes_forward.json)
Each policy runs both regimes with the distance input from reset (HighwayEnv) and restarted at each goal switch.
Policies: mdppo (single goal, starts behind the car), anystart (same settings, starts anywhere: train_stage.py
--starts any), base (HighwayEnv PPO settings), mdhenry_scratch / mdhenry_first (mdppo with Henry's reward from the
start / success only for the first half).
Writes results/sequence/<arm>__<variant>[__forward].json (existing files are kept) and results/sequence/report.md.
"""
import argparse
import collections
import glob
import json
import math
import os
import sys
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "results", "sequence")
VARIANTS = dict(highwayenv=dict(count_input=True, rebase_origin=False),      # count shown, distance from reset
                count_only=dict(count_input=True, rebase_origin=True),        # count shown, from the handoff
                distance_only=dict(count_input=False, rebase_origin=False),   # count 0, from reset
                as_trained=dict(count_input=False, rebase_origin=True))       # count 0, from the handoff
ARMS = ("mdppo", "anystart", "base", "mdhenry_scratch", "mdhenry_first")
CHAIN_NAMES = dict(any="any sensible chain", forward="forward-centric")
# (policy, inputs, chain): highwayenv = distance from reset, count_only = distance restarted at each goal switch
RUNS_WANTED = ([(arm, v, chain) for arm in ARMS for v in ("highwayenv", "count_only") for chain in CHAIN_NAMES]
               + [("mdppo", v, "any") for v in ("distance_only", "as_trained")])
FORWARD_SEED = 29
LABELS = dict(mdppo="current (starts behind)", anystart="new (starts anywhere)", base="baseline PPO, starts behind",
              mdhenry_scratch="Henry reward, starts behind", mdhenry_first="Henry reward success first, starts behind")
GOALS = ("FRONT", "BACK", "LEFT", "RIGHT")
K, MAP_SEED, DRAW_SEED = 1500, 100000, 11


def env_config(**variant):
    from sequence_env import sequence_config
    return sequence_config(start_seed=MAP_SEED, num_scenarios=1, random_traffic=False, randomization_seed=DRAW_SEED,
                           **variant)


def build_episodes(n):
    path = os.path.join(OUT, "episodes.json")
    if os.path.exists(path):
        with open(path) as f:
            specs = json.load(f)
        assert len(specs) >= n, f"{path} has {len(specs)} episodes; delete it to build {n}"
        return specs[:n]
    from sequence_env import SequenceEnv
    env, specs = SequenceEnv(env_config()), []
    try:
        for i in range(n):
            env.reset()
            specs.append(dict(env.spec, episode=i))
    finally:
        env.close()
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        json.dump(specs, f)
    return specs


def forward_episodes(specs):
    """The same episodes with forward-centric chains instead: only goals 2-6 change."""
    import numpy as np
    from sequence_env import draw_goals
    rng = np.random.default_rng(FORWARD_SEED)
    out = [dict(s, goals=draw_goals(rng, s["goals"][0], len(s["goals"]), "forward")) for s in specs]
    with open(os.path.join(OUT, "episodes_forward.json"), "w") as f:
        json.dump(out, f)
    return out


def result_path(arm, variant, chain, mode="det"):
    return os.path.join(OUT, f"{arm}__{variant}{'' if chain == 'any' else '__' + chain}"
                             f"{'' if mode == 'det' else '__' + mode}.json")


def run_config(task):
    arm, variant, chain, mode, specs = task
    import torch
    torch.set_num_threads(1)
    import evaluate_stage as ev
    from sequence_env import SequenceEnv
    from stage_env import outcome
    runs = glob.glob(os.path.join(ev.RUNS, f"HW_*_cap0.5_{arm}_*_s0"))
    assert len(runs) == 1, (arm, runs)
    act = ev.policy_actor(ev.load_policy(ev.checkpoints(os.path.basename(runs[0]))[K]), explore=mode == "stoch")
    rows = []
    for spec in specs:
        torch.manual_seed(spec["episode"])  # sampled actions are repeatable per episode
        env = SequenceEnv(env_config(**VARIANTS[variant]))
        try:
            obs, info = env.reset_to_spec(spec)
            term = trunc = False
            while not (term or trunc):
                obs, _, term, trunc, info = env.step(act(obs)[0])
            success = bool(info["sequence_success"])
            rows.append(dict(episode=spec["episode"], goals=spec["goals"], completed=info["completed_tasks"],
                             history=info["task_history"], success=success,
                             end="success" if success else outcome(info), ticks=env.seq["ticks"]))
        finally:
            env.close()
    with open(result_path(arm, variant, chain, mode), "w") as f:
        json.dump(dict(run=os.path.basename(runs[0]), k=K, variant=VARIANTS[variant], episodes=rows), f)
    print("done", arm, variant, chain, mode, sum(r["success"] for r in rows), "/", len(rows), flush=True)


def pct(hits, n):
    if not n:
        return "-"
    p, z = hits / n, 1.96
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * p:.0f}% ({hits}/{n}; {100 * (mid - half):.0f}-{100 * (mid + half):.0f})"


def attempts(rows):
    """(position, goal, previous goal, succeeded, how it ended) for every goal that was started."""
    for r in rows:
        for i in range(min(r["completed"] + 1, len(r["goals"]))):
            ok = i < r["completed"]
            yield i, r["goals"][i], r["goals"][i - 1] if i else None, ok, None if ok else r["end"]


def handoff_class(prev, goal):
    from sequence_env import HARD_HANDOFFS
    if prev is None:
        return "first goal"
    return "same goal again" if prev == goal else "hard switch" if (prev, goal) in HARD_HANDOFFS else "easy switch"


CLASSES = ("first goal", "same goal again", "easy switch", "hard switch")


def load_rows(arm, variant, chain, mode="det"):
    with open(result_path(arm, variant, chain, mode)) as f:
        return json.load(f)["episodes"]


def whole_row(label, rows):
    n, ends = len(rows), collections.Counter(r["end"] for r in rows)
    return (f"| {label} | {pct(ends['success'], n)} | {sum(r['completed'] for r in rows) / n:.2f} | "
            f"{ends['crash_vehicle']} | {ends['off_road']} | {ends['timeout']} |")


HEAD = ["| policy, chains | all six | goals completed (mean of 6) | crash | off road | timeout |", "|---|---|---|---|---|---|"]


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---|" + "---|" * (len(head) - 1)] + ["| " + " | ".join(r) + " |" for r in rows]


def share(sel):
    return f"{100 * sum(x[3] for x in sel) / len(sel):.0f}% ({sum(x[3] for x in sel)}/{len(sel)})" if sel else "-"


def report():
    lines = ["Chains of six goals with single-goal policies (no training on chains). 200 episodes per cell. Tables use the",
             "average (deterministic) action unless they say sampled. Brackets: counts and the 95% Wilson interval. Generated by eval_sequence.py.",
             "Distance 'from reset' is HighwayEnv's input and the default; 'restarted' measures it from each goal switch.", ""]
    cols = [(chain, v) for chain in CHAIN_NAMES for v in ("highwayenv", "count_only")]
    head = ["policy"] + [f"{CHAIN_NAMES[c]}, {'from reset' if v == 'highwayenv' else 'restarted'}" for c, v in cols]
    lines += ["## All six goals completed", ""] + table(head, [
        [LABELS[arm]] + [pct(sum(r["success"] for r in rows), len(rows))
                         for rows in (load_rows(arm, v, c) for c, v in cols)] for arm in ARMS])
    lines += ["", "## All six goals completed, sampled actions (as in training)", ""] + table(head, [
        [LABELS[arm]] + [pct(sum(r["success"] for r in rows), len(rows))
                         for rows in (load_rows(arm, v, c, "stoch") for c, v in cols)] for arm in ARMS])
    lines += ["", "## Hard switches in any-sensible chains, average against sampled actions", ""] + table(
        ["policy, distance", "average action", "sampled actions"],
        [[f"{LABELS[arm]}, {label}"] + [share([x for x in attempts(load_rows(arm, v, "any", mode))
                                               if handoff_class(x[2], x[1]) == "hard switch"]) for mode in ("det", "stoch")]
         for arm in ARMS for v, label in (("highwayenv", "from reset"), ("count_only", "restarted"))])
    lines += ["", "## Success per attempted goal", ""] + table(head, [
        [LABELS[arm]] + [share(list(attempts(load_rows(arm, v, c)))) for c, v in cols] for arm in ARMS])
    lines += ["", "## Per attempted goal in any-sensible chains, by how it follows the previous one", ""] + table(
        ["policy, distance"] + list(CLASSES),
        [[f"{LABELS[arm]}, {label}"] + [share([x for x in attempts(load_rows(arm, v, "any"))
                                               if handoff_class(x[2], x[1]) == c]) for c in CLASSES]
         for arm in ARMS for v, label in (("highwayenv", "from reset"), ("count_only", "restarted"))])
    lines += ["", "## How failed episodes ended", ""] + table(
        ["policy, chains, distance", "crash", "off road", "timeout"],
        [[f"{LABELS[arm]}, {CHAIN_NAMES[c]}, {'from reset' if v == 'highwayenv' else 'restarted'}"]
         + [str(sum(r["end"] == e for r in load_rows(arm, v, c))) for e in ("crash_vehicle", "off_road", "timeout")]
         for arm in ARMS for c, v in cols])
    for v, label in (("highwayenv", "from reset"), ("count_only", "restarted")):
        lines += ["", f"## Handoffs in any-sensible chains, distance {label} (successes / attempts)", ""]
        rows = []
        for arm in ARMS:
            a = list(attempts(load_rows(arm, v, "any")))
            for prev in GOALS:
                cells = [[x for x in a if x[2] == prev and x[1] == g] for g in GOALS]
                rows.append([LABELS[arm], prev] + [f"{sum(x[3] for x in c)}/{len(c)}" for c in cells])
        lines += table(["policy", "previous \\ next"] + list(GOALS), rows)
    lines += ["", "## Goals drawn", ""] + table(["chains"] + list(GOALS), [
        [CHAIN_NAMES[c]] + [str(sum(r["goals"].count(g) for r in load_rows("mdppo", "highwayenv", c))) for g in GOALS]
        for c in CHAIN_NAMES])
    lines += ["", "## The count input, current policy, any-sensible chains", ""] + table(["inputs", "all six"], [
        [label, pct(sum(r["success"] for r in rows), len(rows))] for label, rows in (
            (label, load_rows("mdppo", v, "any")) for v, label in (
                ("highwayenv", "count shown, from reset"), ("distance_only", "count 0, from reset"),
                ("count_only", "count shown, restarted"), ("as_trained", "count 0, restarted")))])
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with get_context("spawn").Pool(1) as pool:  # a separate process: one MetaDrive engine per process
        specs = pool.apply(build_episodes, (a.episodes,))
        episodes = dict(any=specs, forward=pool.apply(forward_episodes, (specs,)))
    wanted = [(arm, v, c, "det") for arm, v, c in RUNS_WANTED]
    wanted += [(arm, v, c, "stoch") for arm in ARMS for v in ("highwayenv", "count_only") for c in CHAIN_NAMES]
    tasks = [(arm, v, c, mode, episodes[c]) for arm, v, c, mode in wanted
             if not os.path.exists(result_path(arm, v, c, mode))]
    if tasks:
        with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            pool.map(run_config, tasks)
    report()


if __name__ == "__main__":
    main()
