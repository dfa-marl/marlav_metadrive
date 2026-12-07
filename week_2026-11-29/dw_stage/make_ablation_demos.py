"""Demo GIFs of the HighwayEnv-baseline ablations (HIGHWAY_BASELINE.md): per setup, from its final (1.5M) checkpoint
on the TEST episodes with deterministic actions, 1 success + 3 failures (distinct goal / failure type first). A setup
with fewer than 3 failures gets more successes (one per goal first) up to 4 GIFs. Every GIF is a replay that is checked
against the outcome recorded by the evaluator.

    $PY make_ablation_demos.py [--out media/highway_ablations] [--arms base,nonav,...] [--seed 0]
"""
import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate_stage as ev  # noqa: E402
import evaluate_dw as old  # noqa: E402
import importlib.util  # noqa: E402

# by path: another make_gifs.py (week_2026-11-22/dw_rl) is earlier on sys.path once evaluate_stage is imported
_spec = importlib.util.spec_from_file_location("stage_make_gifs", os.path.join(HERE, "make_gifs.py"))
mg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mg)

LABELS = dict(base="baseline", nonav="no navigation features", nativeobs="MetaDrive observation",
              mdreward="MetaDrive reward H", mdppo="MetaDrive PPO settings")
GOALS = ("FRONT", "BACK", "LEFT", "RIGHT")
K, MODE, TOTAL, FAILURES = 1500, "det", 4, 3


def find_run(arm, seed):
    runs = glob.glob(os.path.join(ev.RUNS, f"HW_*_cap0.5_{arm}_*_s{seed}"))
    assert len(runs) == 1, (arm, runs)
    return os.path.basename(runs[0])


def choose(episodes):
    """[(label, episode record)]: 1 success + up to FAILURES failures; if there are fewer failures, more successes."""
    fails = [e for e in episodes if e["outcome"] != "success"]
    wins = [e for e in episodes if e["outcome"] == "success"]
    seen, spread, rest = set(), [], []
    for e in fails:  # distinct (goal, failure type) first, then the others, in episode order
        key = (e["goal_type"], e["outcome"])
        (rest if key in seen else spread).append(e)
        seen.add(key)
    plan = []
    if fails:  # the first success is of the goal that fails most often, so success and failure can be compared
        goal = collections.Counter(e["goal_type"] for e in fails).most_common(1)[0][0]
        first = min(wins, key=lambda e: (e["goal_type"] != goal, e["episode"]))
        plan.append(("success", first))
        plan += [(f"failure{i + 1}", e) for i, e in enumerate((spread + rest)[:FAILURES])]
    taken = collections.Counter(e["goal_type"] for _, e in plan)
    n = 1 if plan else 0
    pool = [e for e in wins if e["episode"] not in {x["episode"] for _, x in plan}]
    while len(plan) < TOTAL and pool:
        e = min(pool, key=lambda e: (taken[e["goal_type"]], GOALS.index(e["goal_type"]), e["episode"]))
        pool.remove(e)
        n += 1
        plan.append((f"success{n}" if n > 1 else "success", e))
        taken[e["goal_type"]] += 1
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="media/highway_ablations")
    ap.add_argument("--arms", default=",".join(LABELS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out_root = os.path.join(HERE, a.out)
    index = []
    for arm in a.arms.split(","):
        run = find_run(arm, a.seed)
        res = ev.load("test", run, K, MODE)
        specs = {s["episode"]: s for s in ev.load_specs(res["env_config"]["stage"], "test", res["env_config"])}
        plan = choose(res["episodes"])
        os.makedirs(os.path.join(out_root, arm), exist_ok=True)
        for label, e in plan:
            row, frames, polys = mg.record(run, K, specs[e["episode"]])
            ok = row["outcome"] == e["outcome"]
            spec = specs[e["episode"]]
            t = spec["target"]
            title = f"{LABELS[arm]} | ep {e['episode']} {e['goal_type']} | ego lane {t['ego_lane']}, car lane {t['lane']} -> " \
                    f"{row['outcome'].upper().replace('_', ' ')}"
            where = dict(FRONT="20 m ahead of", BACK="15 m behind", LEFT="in the lane left of", RIGHT="in the lane right of")
            note = f"blue = ego, orange = car, red box = goal ({where[e['goal_type']]} the car)"
            imgs = mg.add_legend(old.render_frames(frames, polys, title), note)
            sub = list(imgs[::2]) + ([imgs[-1]] if (len(imgs) - 1) % 2 else [])  # 2x speed, keep the final frame
            name = f"{arm}_{label}_ep{e['episode']:03d}_{e['goal_type']}_{row['outcome']}.gif"
            path = os.path.join(out_root, arm, name)
            old.save_gif(path, sub, fps=10)
            index.append(dict(arm=arm, file=os.path.relpath(path, out_root), episode=e["episode"], goal=e["goal_type"],
                              ego_lane=t["ego_lane"], car_lane=t["lane"], car_kmh=round(e["target_kmh"], 1),
                              outcome=row["outcome"], recorded_outcome=e["outcome"], replay_matches=ok,
                              seconds=round(row["steps"] / 10, 1)))
            print(arm, label, e["episode"], e["goal_type"], row["outcome"], "replay ok" if ok else "REPLAY DIFFERS",
                  os.path.getsize(path) // 1024, "KB", flush=True)
    with open(os.path.join(out_root, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()
