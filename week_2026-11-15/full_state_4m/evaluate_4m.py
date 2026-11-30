"""Task 3: sampled vs deterministic evaluation of every full-state checkpoint (250k ... 4M), selection, test.

Episode sets: identical to static_goal_traffic_full_state/evaluate_full_state.py
  validation  spawn/traffic seeds 100, 101 (50 episodes each = 100)   -> checkpoint + mode selection only
  test        spawn/traffic seeds 0, 1     (100 episodes)              -> run once on the pre-registered groups

Differences from the earlier evaluation script (all in the evaluation only, nothing in training):
  * one fresh env per episode. Episode k of seed s replays the spawn / traffic RNG streams up to k, so it is the same
    start and the same traffic seed as episode k of the earlier protocol, but it no longer depends on the physics
    state left over by earlier episodes in the same env (see memory note: replays diverge in a reused env).
  * every step also records the policy's Gaussian mean and std (action_dist_inputs), so action uncertainty can be
    compared across checkpoints.
Sampling noise is seeded per episode exactly as before (torch.manual_seed(seed * 1000 + episode)); a deterministic
group uses the same episodes and simply takes the Gaussian mean.

Group names: s<seed>_<k>k_<det|stoch>, k in 250, 500, 750, 1000 (old run), 2000, 3000, 4000 (resumed run).

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/full_state_4m/evaluate_4m.py run --set validation --groups all --workers 12
    $PY week_2026-11-15/full_state_4m/evaluate_4m.py select
    $PY week_2026-11-15/full_state_4m/evaluate_4m.py test --workers 6
    $PY week_2026-11-15/full_state_4m/evaluate_4m.py report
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
sys.path.insert(0, HERE)
from paths import OLD_RUN, RESULTS, RUNS  # noqa: E402

SETS = {"validation": (100, 101), "test": (0, 1)}
EPISODES_PER_SEED = 50
SEEDS = (0, 1, 2)
OLD_K = (250, 500, 750, 1000)
NEW_K = (2000, 3000, 4000)
MODES = ("det", "stoch")
OUTCOMES = ("goal_reached", "crash_vehicle", "out_of_road", "crash_other", "timeout")


# ------------------------------------------------------------------ checkpoints
def trial_steps(trial):
    with open(os.path.join(trial, "progress.csv")) as f:
        return {int(r["training_iteration"]): int(r["timesteps_total"]) for r in csv.DictReader(f)}


def find_checkpoint(seed, k):
    if k in OLD_K:
        trials = glob.glob(os.path.join(OLD_RUN, "PPO_*"))
    else:
        trials = glob.glob(os.path.join(RUNS, f"full_state_ppo_4m_s{seed}", "PPO_*"))
    for trial in trials:
        with open(os.path.join(trial, "params.json")) as f:
            if json.load(f)["seed"] != seed:
                continue
        steps = trial_steps(trial)
        for ckpt in sorted(glob.glob(os.path.join(trial, "checkpoint_*"))):
            ts = steps.get(int(ckpt.rsplit("_", 1)[1]))
            if ts is not None and k * 1000 <= ts < k * 1000 + 4000:  # first iteration at/after the milestone
                return ckpt, ts
    raise FileNotFoundError(f"seed {seed} checkpoint {k}k")


def parse_group(name):
    s, k, mode = name.split("_")
    return dict(seed=int(s[1:]), k=int(k[:-1]), explore=mode == "stoch", mode=mode)


def all_groups(ks=OLD_K + NEW_K):
    return [f"s{s}_{k}k_{m}" for s in SEEDS for k in ks for m in MODES]


# ------------------------------------------------------------------ one episode in a fresh env
def episode_env(seed, ep):
    from full_state_env import StaticGoalTrafficFullStateEnv
    from static_goal_env import SPAWN_LANES, SPAWN_LONGITUDE
    env = StaticGoalTrafficFullStateEnv(dict(extra_lidar_obs=False))
    # replay the RNG streams of the earlier protocol (env.seed_spawns(seed); env.seed_traffic(seed); k resets)
    spawn_rng, traffic_rng = np.random.default_rng(seed), np.random.default_rng(seed)
    for _ in range(ep):
        traffic_rng.integers(0, 2**31 - 1)  # StaticGoalTrafficEnv.reset draws the traffic seed first
        spawn_rng.choice(SPAWN_LANES)  # then StaticGoalIntersectionEnv.reset draws lane and longitude
        spawn_rng.uniform(*SPAWN_LONGITUDE)
    env._spawn_rng, env._traffic_rng = spawn_rng, traffic_rng
    return env


def run_episode(policy, explore, seed, ep):
    import torch
    env = episode_env(seed, ep)
    try:
        obs, info = env.reset()
        torch.manual_seed(seed * 1000 + ep)
        spawn = env.config["agent_configs"]["default_agent"]
        row = dict(seed=seed, episode=ep, traffic_seed=info["traffic_seed"], spawn_lane=int(spawn["spawn_lane_index"][2]),
                   spawn_longitude=round(float(spawn["spawn_longitude"]), 3), num_traffic_vehicles=info["num_traffic_vehicles"])
        total, steps = 0.0, []
        while True:
            a, _, extra = policy.compute_single_action(obs, explore=explore)
            d = np.asarray(extra["action_dist_inputs"], dtype=float)
            action = np.clip(a, -1.0, 1.0)
            speed = float(env.agent.speed)
            obs, reward, terminated, truncated, info = env.step(action)
            assert info["policy"] == "EnvInputPolicy" and np.allclose(info["raw_action"], action, atol=1e-6)
            total += reward
            # per step: Gaussian mean (2), Gaussian std (2), applied action (2), raw sample (2), speed, x
            steps.append([d[0], d[1], np.exp(d[2]), np.exp(d[3]), action[0], action[1], a[0], a[1], speed,
                          float(env.agent.position[0])])
            if terminated or truncated:
                break
        from evaluate_traffic import episode_outcome
        out = episode_outcome(info)
        st = np.array(steps)
        row.update(out, reward=float(total), steps=len(st),
                   mean_std_steer=float(st[:, 2].mean()), mean_std_throttle=float(st[:, 3].mean()),
                   mean_gauss_throttle=float(st[:, 1].mean()), mean_gauss_steer=float(st[:, 0].mean()),
                   share_throttle_std_over_1=float(np.mean(st[:, 3] > 1)),
                   share_gauss_throttle_over_1=float(np.mean(st[:, 1] > 1)),
                   share_brake_applied=float(np.mean(st[:, 5] < 0)),
                   share_slow=float(np.mean(st[:, 8] < 3)))
        return row, st.astype(np.float32)
    finally:
        env.close()


def summarize(rows, st):
    out = dict(episodes=len(rows), **{k: int(sum(r[k] for r in rows)) for k in OUTCOMES})
    out["success_rate"] = out["goal_reached"] / len(rows)
    out["mean_reward"] = float(np.mean([r["reward"] for r in rows]))
    out["mean_steps"] = float(np.mean([r["steps"] for r in rows]))
    # step-weighted action statistics over all visited states
    out["mean_std_steer"] = float(st[:, 2].mean())
    out["mean_std_throttle"] = float(st[:, 3].mean())
    out["mean_action_std"] = float(st[:, 2:4].mean())
    out["median_std_throttle"] = float(np.median(st[:, 3]))
    out["share_throttle_std_over_1"] = float(np.mean(st[:, 3] > 1))
    slow = st[:, 8] < 3
    out["share_throttle_std_over_1_when_slow"] = float(np.mean(st[slow, 3] > 1)) if slow.any() else None
    out["mean_gauss_throttle"] = float(st[:, 1].mean())
    out["share_gauss_throttle_over_1"] = float(np.mean(st[:, 1] > 1))
    out["share_gauss_throttle_below_0"] = float(np.mean(st[:, 1] < 0))
    out["share_brake_applied"] = float(np.mean(st[:, 5] < 0))
    out["share_raw_sample_clipped_throttle"] = float(np.mean(np.abs(st[:, 7]) > 1))
    out["mean_abs_gauss_steer"] = float(np.abs(st[:, 0]).mean())
    return out


def run_group(task):
    name, set_name = task
    import torch
    torch.set_num_threads(1)
    from ray.rllib.policy.policy import Policy
    g = parse_group(name)
    ckpt, ts = find_checkpoint(g["seed"], g["k"])
    policy = Policy.from_checkpoint(os.path.join(ckpt, "policies", "default_policy"))
    t0 = time.time()
    rows, sts = [], []
    for seed in SETS[set_name]:
        for ep in range(EPISODES_PER_SEED):
            r, st = run_episode(policy, g["explore"], seed, ep)
            rows.append(r)
            sts.append(st)
    allst = np.concatenate(sts)
    s = summarize(rows, allst)
    out_dir = os.path.join(RESULTS, set_name)
    os.makedirs(os.path.join(out_dir, "steps"), exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(dict(group=name, set=set_name, checkpoint=ckpt, checkpoint_timesteps=ts, **g, summary=s,
                       episodes=rows, wall_s=round(time.time() - t0, 1)), f, indent=1)
    np.savez_compressed(os.path.join(out_dir, "steps", f"{name}.npz"), steps=allst,
                        episode_index=np.concatenate([np.full(len(x), i) for i, x in enumerate(sts)]))
    print(f"{set_name:10s} {name:16s} ({ts:>7d} steps) success {s['goal_reached']:3d} veh {s['crash_vehicle']:3d} "
          f"off {s['out_of_road']:3d} tout {s['timeout']:3d} R {s['mean_reward']:6.1f} std {s['mean_action_std']:.3f} "
          f"thr-std {s['mean_std_throttle']:.3f} [{time.time() - t0:.0f}s]", flush=True)
    return name


def cmd_run(set_name, groups, workers):
    todo = [(g, set_name) for g in groups]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(run_group, todo):
            pass


def load(set_name, name):
    with open(os.path.join(RESULTS, set_name, f"{name}.json")) as f:
        return json.load(f)


def rank_key(s):
    """Same rule as the earlier experiment: most successes, then fewest vehicle collisions, then reward."""
    return (s["goal_reached"], -s["crash_vehicle"], s["mean_reward"])


def cmd_select():
    val = {n: load("validation", n)["summary"] for n in all_groups()}
    best = max(val, key=lambda n: rank_key(val[n]))
    best_det = max([n for n in val if n.endswith("_det")], key=lambda n: rank_key(val[n]))
    best_new = max([n for n in val if parse_group(n)["k"] in NEW_K], key=lambda n: rank_key(val[n]))
    sel = dict(
        rule="validation only (seeds 100, 101): most successes, then fewest vehicle collisions, then mean reward",
        overall=best,
        overall_other_mode=best.replace("_stoch", "_X").replace("_det", "_stoch").replace("_X", "_det"),
        best_deterministic=best_det,
        best_deterministic_other_mode=best_det.replace("_det", "_stoch"),
        best_trained_beyond_1M=best_new,
        previous_selection_1M="s2_1000k_stoch",  # selected last time on the same validation seeds (old protocol)
        per_seed={s: max([n for n in val if n.startswith(f"s{s}_")], key=lambda n: rank_key(val[n])) for s in SEEDS},
        per_seed_beyond_1M={s: max([n for n in val if n.startswith(f"s{s}_") and parse_group(n)["k"] in NEW_K],
                                   key=lambda n: rank_key(val[n])) for s in SEEDS},
    )
    with open(os.path.join(RESULTS, "selection.json"), "w") as f:
        json.dump(sel, f, indent=1)
    print(json.dumps(sel, indent=1))
    return sel


def test_groups(sel):
    groups = []
    for key in ("overall", "overall_other_mode", "best_deterministic", "best_deterministic_other_mode",
                "best_trained_beyond_1M", "previous_selection_1M"):
        if sel[key] not in groups:
            groups.append(sel[key])
    prev_det = sel["previous_selection_1M"].replace("_stoch", "_det")
    if prev_det not in groups:
        groups.append(prev_det)
    return groups


def mcnemar(a, b):
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return dict(only_a=only_a, only_b=only_b, p=round(p, 4))


def cmd_report():
    fields = ["set", "group", "seed", "k", "mode", "checkpoint_timesteps", "episodes", *OUTCOMES, "success_rate",
              "mean_reward", "mean_steps", "mean_action_std", "mean_std_steer", "mean_std_throttle",
              "median_std_throttle", "share_throttle_std_over_1", "share_throttle_std_over_1_when_slow",
              "mean_gauss_throttle", "share_gauss_throttle_over_1", "share_gauss_throttle_below_0",
              "share_brake_applied", "share_raw_sample_clipped_throttle", "mean_abs_gauss_steer"]
    rows = []
    for set_name in SETS:
        for path in sorted(glob.glob(os.path.join(RESULTS, set_name, "*.json"))):
            d = json.load(open(path))
            rows.append(dict(set=set_name, group=d["group"], seed=d["seed"], k=d["k"], mode=d["mode"],
                             checkpoint_timesteps=d["checkpoint_timesteps"], **d["summary"]))
    rows.sort(key=lambda r: (r["set"], r["seed"], r["k"], r["mode"]))
    with open(os.path.join(RESULTS, "checkpoint_mode_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    sel = json.load(open(os.path.join(RESULTS, "selection.json")))
    tg = [g for g in test_groups(sel) if os.path.exists(os.path.join(RESULTS, "test", f"{g}.json"))]
    test = {g: load("test", g)["episodes"] for g in tg}
    pairs = []
    for a, b in [(sel["overall"], sel["overall_other_mode"]), (sel["overall"], sel["previous_selection_1M"]),
                 (sel["best_deterministic"], sel["previous_selection_1M"].replace("_stoch", "_det")),
                 (sel["best_deterministic"], sel["best_deterministic_other_mode"]),
                 (sel["best_trained_beyond_1M"], sel["previous_selection_1M"])]:
        if a in test and b in test and a != b:
            pairs.append(dict(a=a, b=b, success=mcnemar([r["goal_reached"] for r in test[a]], [r["goal_reached"] for r in test[b]]),
                              vehicle_collision=mcnemar([r["crash_vehicle"] for r in test[a]], [r["crash_vehicle"] for r in test[b]])))
    # validation: paired det-vs-stoch per checkpoint (same 100 episodes)
    val_pairs = {}
    for s in SEEDS:
        for k in OLD_K + NEW_K:
            a, b = f"s{s}_{k}k_det", f"s{s}_{k}k_stoch"
            if all(os.path.exists(os.path.join(RESULTS, "validation", f"{x}.json")) for x in (a, b)):
                ea, eb = load("validation", a)["episodes"], load("validation", b)["episodes"]
                val_pairs[f"s{s}_{k}k"] = mcnemar([r["goal_reached"] for r in ea], [r["goal_reached"] for r in eb])
    summary = dict(selection=sel, test={g: load("test", g)["summary"] for g in tg}, paired_tests_test_set=pairs,
                   validation_det_vs_stoch=val_pairs,
                   validation={r["group"]: {k: r[k] for k in fields if k in r} for r in rows if r["set"] == "validation"})
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(dict(test={g: {k: v for k, v in s.items() if k in OUTCOMES or k in ("mean_reward", "mean_action_std")}
                                for g, s in summary["test"].items()}, paired=pairs), indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "select", "test", "report", "groups"])
    parser.add_argument("--set", choices=list(SETS), default="validation")
    parser.add_argument("--groups", type=str, default="all")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.command == "groups":
        print(",".join(all_groups()))
    elif args.command == "run":
        if args.groups == "all":
            groups = all_groups()
        elif args.groups in ("old", "new"):
            groups = all_groups(OLD_K if args.groups == "old" else NEW_K)
        else:
            groups = args.groups.split(",")
        cmd_run(args.set, groups, args.workers)
    elif args.command == "select":
        cmd_select()
    elif args.command == "test":
        cmd_run("test", test_groups(json.load(open(os.path.join(RESULTS, "selection.json")))), args.workers)
    elif args.command == "report":
        cmd_report()
