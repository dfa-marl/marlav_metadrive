"""Evaluation of stage runs: fixed episode sets per stage, deterministic (main) and sampled actions, selection on
validation only, test once. Protocol as week_2026-11-22/dw_rl/evaluate_dw.py (fresh env per episode, torch/numpy
seeded with the map seed). Each episode also records hold-check diagnostics on near-goal ticks.

Sets (training uses map seeds 0-4999): validation = map seeds 200000+, test = 100000+, one episode per map.

    PY=~/.venvs/metadrive-static-goal/bin/python; E=week_2026-11-29/dw_stage/evaluate_stage.py
    $PY $E build --stages S1,S3
    $PY $E run --set validation --runs S1_H_cap0.5_s0 --ks all
    $PY $E select --runs ... --tag wave1
    $PY $E run --set test --groups-from results/selection_wave1.json
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stage_env import OUTCOMES, StageEnv, outcome  # noqa: E402

RUNS = os.path.join(HERE, "runs")
RESULTS = os.path.join(HERE, "results")
SETS = {"validation": 200_000, "test": 100_000}
SET_SIZE = 100


def parse_run(run):
    """'S3_H_cap0.5[_tag]_s0' -> stage, method, noise, tag."""
    parts = run.split("_")
    stage, method, noise = parts[0], parts[1], parts[2]
    tag = "_".join(parts[3:-1])
    return stage, method, noise, tag


RUN_ENV_EXTRA = {}  # tag -> extra env_config used in training (filled in as new tags are introduced)


def env_config_of(run):
    stage, method, _, tag = parse_run(run)
    return dict(stage=stage, method=method, **RUN_ENV_EXTRA.get(tag, {}))


def make_env(set_name, **cfg):
    return StageEnv(dict(start_seed=SETS[set_name], num_scenarios=1000, random_traffic=False, **cfg))


def build(stage, set_name):
    from stage_env import STAGES
    dens = STAGES[stage].get("densities", (0.0,))
    specs, seed = [], SETS[set_name]
    while len(specs) < SET_SIZE:
        rng = np.random.default_rng(seed)
        env = make_env(set_name, stage=stage)
        try:
            for spec in env.propose_dw(rng, seed, dens[len(specs) % len(dens)]):
                env.reset_to_spec(spec)
                if env.episode_ok():
                    specs.append(dict(spec, episode=len(specs)))
                    break
        finally:
            env.close()
        seed += 1
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{stage}_{set_name}_episodes_spec.json"), "w") as f:
        json.dump(specs, f, indent=1)
    same = sum(s["target"]["lane"] == s["target"]["ego_lane"] for s in specs)
    print(stage, set_name, len(specs), "episodes, target in ego lane:", same, flush=True)


def load_specs(stage, set_name):
    with open(os.path.join(RESULTS, f"{stage}_{set_name}_episodes_spec.json")) as f:
        return json.load(f)


def trial(run):
    t = glob.glob(os.path.join(RUNS, run, "PPO_*"))
    assert len(t) == 1, (run, t)
    return t[0]


def checkpoints(run):
    import csv
    tr = trial(run)
    with open(os.path.join(tr, "progress.csv")) as f:
        steps = {int(r["training_iteration"]): int(r["timesteps_total"]) for r in csv.DictReader(f)}
    out = {}
    for c in sorted(glob.glob(os.path.join(tr, "checkpoint_*"))):
        ts = steps.get(int(c.rsplit("_", 1)[1]))
        if ts is not None:
            out[int(round(ts / 1000 / 250) * 250)] = c
    return out


def load_policy(ckpt):
    import capped_std_model  # noqa: F401
    import fixed_std_model  # noqa: F401
    from ray.rllib.policy.policy import Policy
    return Policy.from_checkpoint(os.path.join(ckpt, "policies", "default_policy"))


def policy_actor(policy, explore):
    def act(obs):
        a, _, extra = policy.compute_single_action(obs, explore=explore)
        d = np.asarray(extra["action_dist_inputs"], dtype=float)
        return np.clip(a, -1.0, 1.0).astype(np.float32), [d[0], d[1], np.exp(d[2]), np.exp(d[3])]
    return act


def run_episode(act, spec, set_name, env_cfg, frames=None, snapshot=None):
    import torch
    torch.manual_seed(spec["map_seed"])
    np.random.seed(spec["map_seed"])
    env = make_env(set_name, **env_cfg)
    near, fails, longest, lane_ever, std = 0, dict(along=0, lane=0, heading=0, speed=0), 0, False, []
    try:
        obs, info = env.reset_to_spec(spec)
        if frames is not None:
            frames.append(snapshot(env, None))
        total = 0.0
        while True:
            action, dist = act(obs)
            obs, r, term, trunc, info = env.step(action)
            total += r
            if dist is not None:
                std.append(dist[2:])
            ck = env._checks(env.agent)
            if ck is not None:
                lane_ever = lane_ever or ck["lane"]
                d = env.dw
                dl, lat, _, width = env._goal_frame(d["live"], env.agent)
                if abs(dl) <= 5.0 and abs(lat) <= width:
                    near += 1
                    for k, ok in ck.items():
                        fails[k] += int(not ok)
            longest = max(longest, env.dw["hold"])
            if frames is not None:
                frames.append(snapshot(env, info if (term or trunc) else None))
            if term or trunc:
                ego_p = np.asarray(env.agent.position)
                tg, bl = env.target(), env.blocker()
                from metadrive.component.vehicle.base_vehicle import BaseVehicle
                rest = [np.linalg.norm(np.asarray(v.position) - ego_p) for v in env.engine.get_objects().values()
                        if isinstance(v, BaseVehicle) and v is not env.agent and v is not tg and v is not bl]
                end_dist = dict(target=float(np.linalg.norm(np.asarray(tg.position) - ego_p)) if tg is not None else None,
                                blocker=float(np.linalg.norm(np.asarray(bl.position) - ego_p)) if bl is not None else None,
                                traffic=float(min(rest)) if rest else None)
                break
    finally:
        env.close()
    t = spec["target"]
    row = dict(episode=spec["episode"], map_seed=spec["map_seed"], gap_m=t["gap_m"], target_kmh=t["speed_kmh"],
               same_lane=t["lane"] == t["ego_lane"], target_lane_change=t["change_at_tick"] is not None,
               outcome=outcome(info), reward=round(float(total), 3), steps=int(info["wp_tick"]),
               success_tick=info["wp_success_tick"], min_dist=info["wp_min_dist"],
               in_region_ever=bool(info["wp_in_region_ever"]), goal_lane_ever=bool(lane_ever),
               overshoot_ticks=int(info["wp_overshoot_ticks"]), passed_target_ticks=int(info["wp_passed_target_ticks"]),
               longest_hold=int(longest), passed_blocker=info.get("passed_blocker"),
               crash_with=(min((k for k, v in end_dist.items() if v is not None), key=lambda k: end_dist[k])
                           if outcome(info) == "crash_vehicle" else None), near_ticks=near, near_fails=fails,
               median_std=[float(x) for x in np.median(np.asarray(std), axis=0)] if std else None)
    return row


def summarize(rows):
    out = dict(episodes=len(rows), **{o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES})
    for key, sel in (("same_lane", True), ("other_lane", False)):
        sub = [r for r in rows if r["same_lane"] == sel]
        out[f"success_{key}"] = f'{sum(r["outcome"] == "success" for r in sub)}/{len(sub)}'
    out["mean_reward"] = float(np.mean([r["reward"] for r in rows]))
    out["entered_region"] = sum(r["in_region_ever"] for r in rows)
    out["reached_goal_lane"] = sum(r["goal_lane_ever"] for r in rows)
    out["episodes_overshoot"] = sum(r["overshoot_ticks"] > 0 for r in rows)
    out["episodes_passed_target"] = sum(r["passed_target_ticks"] > 0 for r in rows)
    out["never_all_checks"] = sum(r["longest_hold"] == 0 for r in rows)
    out["crash_with"] = {k: sum(r.get("crash_with") == k for r in rows) for k in ("target", "blocker", "traffic")}
    if any(r.get("passed_blocker") is not None for r in rows):
        out["passed_blocker"] = sum(bool(r.get("passed_blocker")) for r in rows)
    near = sum(r["near_ticks"] for r in rows)
    out["near_ticks"] = near
    out["near_fail_share"] = {k: round(sum(r["near_fails"][k] for r in rows) / max(near, 1), 3)
                              for k in ("along", "lane", "heading", "speed")}
    stds = [r["median_std"] for r in rows if r["median_std"]]
    out["median_std_steer_throttle"] = [round(float(x), 3) for x in np.median(np.asarray(stds), axis=0)] if stds else None
    ok = [r for r in rows if r["outcome"] == "success"]
    out["mean_success_time_s"] = round(float(np.mean([r["success_tick"] * 0.1 for r in ok])), 2) if ok else None
    return out


def run_group(task):
    run, k, mode, set_name, env_over = task
    import torch
    torch.set_num_threads(1)
    policy = load_policy(checkpoints(run)[k])
    act = policy_actor(policy, explore=(mode == "stoch"))
    cfg = dict(env_config_of(run), **(env_over or {}))
    stage = cfg["stage"]
    t0 = time.time()
    rows = [run_episode(act, spec, set_name, cfg) for spec in load_specs(stage, set_name)]
    s = summarize(rows)
    suffix = "".join(f"_{a}-{b}" for a, b in sorted((env_over or {}).items()))
    out = os.path.join(RESULTS, set_name, run)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{k}k_{mode}{suffix}.json"), "w") as f:
        json.dump(dict(run=run, k=k, mode=mode, set=set_name, env_config=cfg, summary=s, episodes=rows,
                       wall_s=round(time.time() - t0, 1)), f, indent=1, default=str)
    print(f"{set_name:10s} {run:26s} {k:5d}k {mode:5s}{suffix} success {s['success']:3d} (same {s['success_same_lane']}, "
          f"other {s['success_other_lane']}) crash {s['crash_vehicle']:3d} off {s['off_road']:3d} inval "
          f"{s['goal_invalid']:3d} tout {s['timeout']:3d} region {s['entered_region']:3d} goal-lane "
          f"{s['reached_goal_lane']:3d} never-all {s['never_all_checks']:3d} fails {s['near_fail_share']} "
          f"std {s['median_std_steer_throttle']} crash-with {s['crash_with']} passed-blocker {s.get('passed_blocker')} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    return task


def load(set_name, run, k, mode, suffix=""):
    with open(os.path.join(RESULTS, set_name, run, f"{k}k_{mode}{suffix}.json")) as f:
        return json.load(f)


def rank_key(s):
    return (s["success"], -s["crash_vehicle"], s["mean_reward"])


def cmd_select(runs, tag):
    """runs: run names; 'A+B' = one training chain (A to 1M, B = A continued), checkpoints of both compete."""
    sel = {}
    for chain in runs:
        rows = {}
        for part in chain.split("+"):
            for k in checkpoints(part):
                p = os.path.join(RESULTS, "validation", part, f"{k}k_det.json")
                if os.path.exists(p):
                    rows[(part, k)] = load("validation", part, k, "det")["summary"]
        best = max(rows, key=lambda pk: rank_key(rows[pk]))
        sp = os.path.join(RESULTS, "validation", best[0], f"{best[1]}k_stoch.json")
        stoch = load("validation", best[0], best[1], "stoch")["summary"] if os.path.exists(sp) else None
        sel[chain] = dict(best_run=best[0], best_k=best[1], det=rows[best], stoch=stoch,
                          curve_det={k: rows[(p, k)]["success"] for p, k in sorted(rows, key=lambda pk: pk[1])})
    out = dict(rule="per training chain: checkpoint with the most DETERMINISTIC validation successes (then fewest "
                    "vehicle crashes, then mean reward)", runs=sel,
               test_groups=[[sel[c]["best_run"], sel[c]["best_k"], m] for c in runs for m in ("det", "stoch")])
    with open(os.path.join(RESULTS, f"selection_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    for c in runs:
        s, st = sel[c]["det"], sel[c]["stoch"]
        print(f"{c:44s} best {sel[c]['best_run']} {sel[c]['best_k']:5d}k det {s['success']:3d} stoch "
              f"{st['success'] if st else '-'} curve {sel[c]['curve_det']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "select"])
    ap.add_argument("--stages", default="S1,S3")
    ap.add_argument("--set", choices=list(SETS), default="validation")
    ap.add_argument("--runs", default="")
    ap.add_argument("--ks", default="all")
    ap.add_argument("--modes", default="det,stoch")
    ap.add_argument("--groups-from", default=None)
    ap.add_argument("--env-over", default="", help="e.g. lane_check=centre (reporting only)")
    ap.add_argument("--tag", default="wave1")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    over = dict(kv.split("=") for kv in a.env_over.split(",") if kv)
    if a.cmd == "build":
        for st in a.stages.split(","):
            for s in SETS:
                build(st, s)
    elif a.cmd == "select":
        cmd_select(a.runs.split(","), a.tag)
    else:
        if a.groups_from:
            with open(a.groups_from) as f:
                tasks = [(r, int(k), m, a.set, over) for r, k, m in json.load(f)["test_groups"]]
        else:
            tasks = []
            for run in a.runs.split(","):
                ks = sorted(checkpoints(run)) if a.ks == "all" else [int(x) for x in a.ks.split(",")]
                tasks += [(run, k, m, a.set, over) for k in ks for m in a.modes.split(",")]
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run_group, tasks))
