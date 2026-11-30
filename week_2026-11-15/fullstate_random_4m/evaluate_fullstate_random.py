"""Sampled vs deterministic evaluation of the randomized full-state PPO checkpoints (250k ... 4M).

Episode sets (held-out procedural maps; training used map seeds 0-4999):
  validation  map seeds 200000-200049, built here with the pilot's own test-set builder logic (density 0/0.1/0.2/0.3
              and goal window 2.5/5 m balanced, same spawn/destination sampler, same 10 m clearance rule)
              -> checkpoint + action-mode selection only
  test        the pilot's existing 50 test episodes (randomized_ppo_pilot/results/test_episodes_spec.json, map seeds
              100000-100049) -> run once on the pre-registered groups, so results are directly comparable with the
              pilot's randomized LiDAR PPO, MetaDrive expert and map-X full-state PPO on the same episodes.
Episode protocol = randomized_ppo_pilot/evaluate.py run_random_episode (fresh env per episode, reset_to_spec,
torch/np seeded with the map seed, same outcome rule), plus per-step Gaussian mean/std of the policy.
Protocol check: group "mapx_fs_det" replays the pilot's map-X full-state PPO (expected 2/50 on test).

    PY=~/.venvs/metadrive-static-goal/bin/python; F=week_2026-11-15/fullstate_random_4m
    $PY $F/evaluate_fullstate_random.py valset
    $PY $F/evaluate_fullstate_random.py run --set validation --groups all --workers 8
    $PY $F/evaluate_fullstate_random.py select
    $PY $F/evaluate_fullstate_random.py run --set test --groups selected --workers 8
    $PY $F/evaluate_fullstate_random.py report
"""
import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
PILOT = os.path.join(ROOT, "randomized_ppo_pilot")
for p in (os.path.join(ROOT, "static_goal"), os.path.join(ROOT, "static_goal_traffic_full_state"),
          os.path.join(ROOT, "static_goal_traffic"), os.path.join(ROOT, "expert_policy_baseline"), PILOT):
    sys.path.insert(0, p)
from randomized_env import DENSITIES, MIN_CLEARANCE_M, TOLERANCES_M, RandomizedGoalEnv  # noqa: E402
from evaluate import FIXED_FS_CKPT, TESTSET, _block, outcome, traffic_fingerprint  # noqa: E402

RUNS = os.path.join(HERE, "runs", "fullstate_random_ppo_4m")
RESULTS = os.path.join(HERE, "results")
VALSET = os.path.join(RESULTS, "validation_episodes_spec.json")
VAL_START_SEED, VAL_NUM_MAPS = 200_000, 50
TEST_START_SEED, TEST_NUM_MAPS = 100_000, 50
KS = (250, 500, 750, 1000, 2000, 3000, 4000)
OUTCOMES = ("success", "crash_vehicle", "off_road", "timeout")


# ------------------------------------------------------------------ episode sets
def build_valset():
    specs = []
    for i in range(VAL_NUM_MAPS):
        seed = VAL_START_SEED + i
        density, tol = DENSITIES[i % 4], TOLERANCES_M[(i // 4) % 2]
        rng = np.random.default_rng(seed)
        mk = lambda: RandomizedGoalEnv(dict(start_seed=VAL_START_SEED, num_scenarios=VAL_NUM_MAPS,  # noqa: E731
                                            random_traffic=False))
        probe = mk()
        try:
            proposals = []
            for spec in probe.propose(rng, seed, density, tol):
                proposals.append(spec)
                if len(proposals) == 20:
                    break
        finally:
            probe.close()
        for k, spec in enumerate(proposals):
            env = mk()
            try:
                env.reset_to_spec(spec)
                ok = env.clearance() >= MIN_CLEARANCE_M
                n_veh, _ = traffic_fingerprint(env)
            finally:
                env.close()
            if ok:
                specs.append(dict(spec, episode=i, spawn_resamples=k, n_traffic_vehicles=n_veh))
                break
        else:
            raise RuntimeError(f"no valid spawn for validation map {seed}")
        print(i, specs[-1]["blocks"], specs[-1]["route_length_m"], density, tol, n_veh, flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(VALSET, "w") as f:
        json.dump(specs, f, indent=1)


def load_specs(set_name):
    with open(VALSET if set_name == "validation" else TESTSET) as f:
        return json.load(f)


# ------------------------------------------------------------------ checkpoints and groups
def trial():
    t = glob.glob(os.path.join(RUNS, "PPO_*"))
    assert len(t) == 1, t
    return t[0]


def find_checkpoint(k):
    with open(os.path.join(trial(), "progress.csv")) as f:
        steps = {int(r["training_iteration"]): int(r["timesteps_total"]) for r in csv.DictReader(f)}
    for ckpt in sorted(glob.glob(os.path.join(trial(), "checkpoint_*"))):
        ts = steps.get(int(ckpt.rsplit("_", 1)[1]))
        if ts is not None and k * 1000 <= ts < k * 1000 + 4000:
            return ckpt, ts
    raise FileNotFoundError(f"checkpoint {k}k")


def all_groups():
    return [f"{k}k_{m}" for k in KS for m in ("det", "stoch")]


def group_policy(name):
    if name.startswith("mapx_fs"):
        return FIXED_FS_CKPT, None, name.endswith("_stoch")
    k, mode = name.split("_")
    ckpt, ts = find_checkpoint(int(k[:-1]))
    return ckpt, ts, mode == "stoch"


# ------------------------------------------------------------------ one episode
def run_episode(policy, explore, spec, start_seed):
    import torch
    from fullstate_random_env import RandomizedFullStateEnv
    torch.manual_seed(spec["map_seed"])
    np.random.seed(spec["map_seed"])
    env = RandomizedFullStateEnv(dict(start_seed=start_seed, num_scenarios=50, random_traffic=False))
    try:
        obs, _ = env.reset_to_spec(spec)
        fp = traffic_fingerprint(env)
        total, steps = 0.0, []
        while True:
            a, _, extra = policy.compute_single_action(obs, explore=explore)
            d = np.asarray(extra["action_dist_inputs"], dtype=float)
            action = np.clip(a, -1.0, 1.0)
            obs, reward, terminated, truncated, info = env.step(action)
            assert info["policy"] == "EnvInputPolicy" and np.allclose(info["raw_action"], action, atol=1e-6)
            total += reward
            steps.append([d[0], d[1], np.exp(d[2]), np.exp(d[3]), action[0], action[1], float(env.agent.speed)])
            if terminated or truncated:
                break
    finally:
        env.close()
    st = np.array(steps)
    row = dict(episode=spec["episode"], map_seed=spec["map_seed"], blocks=spec["blocks"],
               route_blocks="".join(sorted(set(_block(x) for x in spec["route"][1:-1]))),
               traffic_density=spec["traffic_density"], tolerance_m=spec["tolerance_m"],
               route_length_m=spec["route_length_m"], n_traffic_vehicles=fp[0], traffic_fingerprint=fp[1],
               outcome=outcome(info), route_completion=round(float(info["route_completion"]), 4),
               reward=round(float(total), 3), steps=len(st))
    return row, st.astype(np.float32)


def summarize(rows, st):
    n = len(rows)
    out = dict(episodes=n, **{o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES})
    out["mean_reward"] = float(np.mean([r["reward"] for r in rows]))
    out["mean_route_completion"] = float(np.mean([r["route_completion"] for r in rows]))
    out["mean_action_std"] = float(st[:, 2:4].mean())
    out["median_std_steer"] = float(np.median(st[:, 2]))
    out["median_std_throttle"] = float(np.median(st[:, 3]))
    out["share_throttle_std_over_1"] = float(np.mean(st[:, 3] > 1))
    out["share_gauss_throttle_over_1"] = float(np.mean(st[:, 1] > 1))
    out["share_applied_brake"] = float(np.mean(st[:, 5] < 0))
    out["share_steer_at_bound"] = float(np.mean(np.abs(st[:, 4]) >= 0.999))
    return out


def run_group(task):
    name, set_name = task
    import torch
    torch.set_num_threads(1)
    from ray.rllib.policy.policy import Policy
    ckpt, ts, explore = group_policy(name)
    policy = Policy.from_checkpoint(os.path.join(ckpt, "policies", "default_policy"))
    start = VAL_START_SEED if set_name == "validation" else TEST_START_SEED
    t0, rows, sts = time.time(), [], []
    for spec in load_specs(set_name):
        r, st = run_episode(policy, explore, spec, start)
        rows.append(r)
        sts.append(st)
    allst = np.concatenate(sts)
    s = summarize(rows, allst)
    out = os.path.join(RESULTS, set_name)
    os.makedirs(os.path.join(out, "steps"), exist_ok=True)
    with open(os.path.join(out, f"{name}.json"), "w") as f:
        json.dump(dict(group=name, set=set_name, checkpoint=ckpt, checkpoint_timesteps=ts, explore=explore,
                       summary=s, episodes=rows, wall_s=round(time.time() - t0, 1)), f, indent=1)
    np.savez_compressed(os.path.join(out, "steps", f"{name}.npz"), steps=allst,
                        episode_index=np.concatenate([np.full(len(x), i) for i, x in enumerate(sts)]))
    print(f"{set_name:10s} {name:14s} ({ts}) success {s['success']:2d} veh {s['crash_vehicle']:2d} "
          f"off {s['off_road']:2d} tout {s['timeout']:2d} R {s['mean_reward']:6.1f} "
          f"med-std {s['median_std_steer']:.2f}/{s['median_std_throttle']:.2f} "
          f"thr-std>1 {s['share_throttle_std_over_1']:.0%} [{time.time() - t0:.0f}s]", flush=True)
    return name


def load(set_name, name):
    with open(os.path.join(RESULTS, set_name, f"{name}.json")) as f:
        return json.load(f)


def rank_key(s):
    return (s["success"], -s["crash_vehicle"], s["mean_reward"])


def cmd_select():
    rows = {g: load("validation", g)["summary"] for g in all_groups()
            if os.path.exists(os.path.join(RESULTS, "validation", f"{g}.json"))}
    best = max(rows, key=lambda g: rank_key(rows[g]))
    best_det = max((g for g in rows if g.endswith("_det")), key=lambda g: rank_key(rows[g]))
    other = best.replace("_stoch", "_det") if best.endswith("_stoch") else best.replace("_det", "_stoch")
    test_groups = sorted({best, other, best_det, best_det.replace("_det", "_stoch"), "4000k_det", "4000k_stoch"})
    sel = dict(rule="validation only (map seeds 200000-200049): most successes, then fewest vehicle collisions, "
                    "then mean reward", overall=best, best_deterministic=best_det, test_groups=test_groups,
               validation={g: {o: rows[g][o] for o in OUTCOMES} for g in rows})
    with open(os.path.join(RESULTS, "selection.json"), "w") as f:
        json.dump(sel, f, indent=1)
    print(json.dumps(sel, indent=1))


def mcnemar(a, b):
    x = sum(p and not q for p, q in zip(a, b))
    y = sum(q and not p for p, q in zip(a, b))
    n = x + y
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return x, y, p


def pilot_test_rows():
    out = {}
    with open(os.path.join(PILOT, "results", "episodes_random.csv")) as f:
        for r in csv.DictReader(f):
            out.setdefault(r["group"], []).append(r)
    return {g: sorted(v, key=lambda r: int(r["episode"])) for g, v in out.items()}


def cmd_report():
    lines = ["# Randomized full-state PPO: results tables (generated)\n", "## Validation (50 held-out maps, seeds 200000-200049)\n",
             "| Checkpoint | Action mode | Success | Vehicle collision | Off-road | Timeout | Mean reward | Mean action std | "
             "Median std steer / throttle | Steps with throttle std > 1 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    table = []
    for g in all_groups():
        p = os.path.join(RESULTS, "validation", f"{g}.json")
        if not os.path.exists(p):
            continue
        d = load("validation", g)
        s = d["summary"]
        k, mode = g.split("_")
        table.append(dict(set="validation", group=g, k=int(k[:-1]), steps=d["checkpoint_timesteps"],
                          mode="sampled" if mode == "stoch" else "deterministic", **{o: s[o] for o in OUTCOMES},
                          mean_reward=round(s["mean_reward"], 1), mean_action_std=s["mean_action_std"],
                          median_std_steer=round(s["median_std_steer"], 3),
                          median_std_throttle=round(s["median_std_throttle"], 3),
                          share_throttle_std_over_1=round(s["share_throttle_std_over_1"], 3),
                          share_gauss_throttle_over_1=round(s["share_gauss_throttle_over_1"], 3)))
        lines.append(f"| {k} | {table[-1]['mode']} | {s['success']} | {s['crash_vehicle']} | {s['off_road']} | "
                     f"{s['timeout']} | {s['mean_reward']:.1f} | {s['mean_action_std']:.3g} | "
                     f"{s['median_std_steer']:.2f} / {s['median_std_throttle']:.2f} | {s['share_throttle_std_over_1']:.0%} |")
    with open(os.path.join(RESULTS, "checkpoint_mode_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    pilot = pilot_test_rows()
    lines += ["\n## Held-out test (pilot's 50 maps, seeds 100000-100049)\n",
              "| Policy | Success | Vehicle collision | Off-road | Timeout |", "|---|---:|---:|---:|---:|"]
    succ = {}
    for g in sorted(glob.glob(os.path.join(RESULTS, "test", "*.json"))):
        name = os.path.basename(g)[:-5]
        d = load("test", name)
        s = d["summary"]
        succ[name] = [r["outcome"] == "success" for r in sorted(d["episodes"], key=lambda r: r["episode"])]
        lines.append(f"| Randomized full-state PPO {name} | {s['success']} | {s['crash_vehicle']} | {s['off_road']} | {s['timeout']} |")
    for g, rows in pilot.items():
        c = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
        succ["pilot_" + g] = [r["outcome"] == "success" for r in rows]
        lines.append(f"| Pilot: {g} | {c['success']} | {c['crash_vehicle']} | {c['off_road']} | {c['timeout']} |")
    lines += ["\n## Paired McNemar tests on test success\n", "| A | B | only A / only B | p |", "|---|---|---|---|"]
    with open(os.path.join(RESULTS, "selection.json")) as f:
        sel = json.load(f)
    a = sel["overall"]
    for b in ("pilot_rand_ppo_sampled", "pilot_rand_ppo_det", "pilot_expert", "pilot_fixed_fs_sampled"):
        if a in succ and b in succ:
            x, y, p = mcnemar(succ[a], succ[b])
            lines.append(f"| {a} | {b} | {x} / {y} | {p:.3g} |")
    with open(os.path.join(RESULTS, "tables.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["valset", "run", "select", "report"])
    ap.add_argument("--set", choices=["validation", "test"], default="validation")
    ap.add_argument("--groups", default="all")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "valset":
        build_valset()
    elif a.cmd == "select":
        cmd_select()
    elif a.cmd == "report":
        cmd_report()
    else:
        if a.groups == "all":
            groups = all_groups()
        elif a.groups == "selected":
            with open(os.path.join(RESULTS, "selection.json")) as f:
                groups = json.load(f)["test_groups"]
        else:
            groups = a.groups.split(",")
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run_group, [(g, a.set) for g in groups]))
