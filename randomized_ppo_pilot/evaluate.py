"""Quick evaluation for the randomized-PPO pilot.

    python randomized_ppo_pilot/evaluate.py testset      # build the 50 held-out randomized episodes (once)
    python randomized_ppo_pilot/evaluate.py run          # all policies on the test set + the fixed task
    python randomized_ppo_pilot/evaluate.py report       # tables -> results/summary.json, results/comparison.md
    python randomized_ppo_pilot/evaluate.py media        # success / failure GIFs of the randomized PPO

Policies (same episodes for all):
  fixed_ppo_*    static_goal_traffic/checkpoint_final (1M steps, map X, trigger traffic 0.2), not retrained
  rand_ppo_*     randomized_ppo_pilot/checkpoint_final (this pilot)
  *_det / *_sampled   mean action / sampled action (torch seeded per episode)
  expert         MetaDrive's official ExpertPolicy (sampled, as shipped); reference only, never used for training

Randomized test set: 50 episodes on held-out procedural maps (seeds 100000-100049, training used 0-4999). Density
and tolerance are balanced (density = [0, .1, .2, .3][i % 4], tolerance = [2.5, 5][(i // 4) % 2]); spawn and
destination are sampled from np.random.default_rng(map seed) with the same sampler as training. Every episode runs
in a fresh env (bit-exact replay; see expert_policy_baseline README) with random_traffic=False, so traffic is a
function of the map seed and density only and identical for every policy (checked via a traffic fingerprint).

Fixed task: static_goal_traffic's env and protocol unchanged (map X, trigger traffic 0.2, 5 m arrival window),
spawn and traffic seed 0, first 20 episodes, one env per group as in the original evaluation.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "expert_policy_baseline"), os.path.join(ROOT, "static_goal_traffic"),
          os.path.join(ROOT, "static_goal_traffic_full_state"),
          os.path.join(ROOT, "static_goal")):
    sys.path.insert(0, p)
from randomized_env import (DENSITIES, MIN_CLEARANCE_M, TEST_NUM_MAPS, TEST_START_SEED, TOLERANCES_M,  # noqa: E402
                            RandomizedGoalEnv)

RESULTS = os.path.join(HERE, "results")
MEDIA = os.path.join(HERE, "media")
TESTSET = os.path.join(RESULTS, "test_episodes_spec.json")
FIXED_CKPT = os.path.join(ROOT, "static_goal_traffic", "checkpoint_final")
RAND_CKPT = os.path.join(HERE, "checkpoint_final")
# full-state: the checkpoint selected in static_goal_traffic_full_state (seed 2, 1M steps; selected with sampled actions)
FIXED_FS_CKPT = glob.glob(os.path.join(ROOT, "static_goal_traffic_full_state", "runs", "full_state_ppo",
                                       "*seed=2*", "checkpoint_000250"))[0]
RAND_FS_CKPT = os.path.join(HERE, "checkpoint_final_fullstate")
FULLSTATE_GROUPS = ("fixed_fs_det", "fixed_fs_sampled", "rand_fs_det", "rand_fs_sampled")
GROUPS = {
    "fixed_ppo_det": ("ppo", FIXED_CKPT, False),
    "fixed_ppo_sampled": ("ppo", FIXED_CKPT, True),
    "rand_ppo_det": ("ppo", RAND_CKPT, False),
    "rand_ppo_sampled": ("ppo", RAND_CKPT, True),
    "expert": ("expert", None, None),
    "fixed_fs_det": ("ppo", FIXED_FS_CKPT, False),
    "fixed_fs_sampled": ("ppo", FIXED_FS_CKPT, True),
    "rand_fs_det": ("ppo", RAND_FS_CKPT, False),
    "rand_fs_sampled": ("ppo", RAND_FS_CKPT, True),
}
FIXED_EPISODES, FIXED_SEED = 20, 0
DUMMY = np.array([0.0, -1.0], dtype=np.float32)  # ignored when the expert drives


# ---------------------------------------------------------------- helpers
def outcome(info):
    if info["arrive_dest"]:
        return "success"
    if info["crash_vehicle"]:
        return "crash_vehicle"
    if info["out_of_road"] or info["crash_sidewalk"] or info["crash_building"] or info["crash_object"]:
        return "off_road"
    return "timeout"


def make_actor(group):
    kind, ckpt, explore = GROUPS[group]
    if kind == "expert":
        return None
    from ray.rllib.policy.policy import Policy
    policy = Policy.from_checkpoint(os.path.join(ckpt, "policies", "default_policy"))
    return lambda obs: np.clip(policy.compute_single_action(obs, explore=explore)[0], -1.0, 1.0)


def env_config(group, **extra):
    cfg = dict(extra)
    if GROUPS[group][0] == "expert":
        from metadrive.policy.expert_policy import ExpertPolicy
        cfg["agent_policy"] = ExpertPolicy
    return cfg


def drive(env, act, frame_cb=None):
    """Run to termination. PPO actions must be the applied actions (no other controller in the loop)."""
    obs = env._last_obs
    total, n = 0.0, 0
    while True:
        action = DUMMY if act is None else act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if act is not None:
            assert info["policy"] == "EnvInputPolicy" and np.allclose(info["raw_action"], action, atol=1e-6)
        total += reward
        n += 1
        if frame_cb:
            frame_cb(env, n, info if (terminated or truncated) else None)
        if terminated or truncated:
            return info, total, n


def traffic_fingerprint(env):
    from evaluate_expert import other_vehicles
    pos = sorted((round(float(v.position[0]), 2), round(float(v.position[1]), 2)) for v in other_vehicles(env))
    return len(pos), round(float(sum(x + 2 * y for x, y in pos)), 2)


# ---------------------------------------------------------------- held-out test set
def build_testset():
    specs = []
    for i in range(TEST_NUM_MAPS):
        seed = TEST_START_SEED + i
        density, tol = DENSITIES[i % 4], TOLERANCES_M[(i // 4) % 2]
        rng = np.random.default_rng(seed)
        probe = RandomizedGoalEnv(dict(start_seed=TEST_START_SEED, num_scenarios=TEST_NUM_MAPS, random_traffic=False))
        try:
            proposals = []
            for spec in probe.propose(rng, seed, density, tol):
                proposals.append(spec)
                if len(proposals) == 20:
                    break
        finally:
            probe.close()
        for k, spec in enumerate(proposals):
            env = RandomizedGoalEnv(dict(start_seed=TEST_START_SEED, num_scenarios=TEST_NUM_MAPS, random_traffic=False))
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
            raise RuntimeError(f"no valid spawn for test map {seed}")
        print(i, specs[-1]["blocks"], specs[-1]["route_length_m"], density, tol, n_veh, flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(TESTSET, "w") as f:
        json.dump(specs, f, indent=1)


def run_random_episode(group, act, spec, frame_cb=None):
    import torch
    torch.manual_seed(spec["map_seed"])  # sampled actions: same noise stream per episode for every run
    np.random.seed(spec["map_seed"])
    if group in FULLSTATE_GROUPS:
        from fullstate_random_env import RandomizedFullStateEnv as EnvCls
    else:
        EnvCls = RandomizedGoalEnv
    env = EnvCls(env_config(group, start_seed=TEST_START_SEED, num_scenarios=TEST_NUM_MAPS,
                                       random_traffic=False))
    try:
        env._last_obs, _ = env.reset_to_spec(spec)
        fp = traffic_fingerprint(env)
        if frame_cb:
            frame_cb(env, 0, None)
        info, total, n = drive(env, act, frame_cb)
    finally:
        env.close()
    return dict(set="random", group=group, episode=spec["episode"], map_seed=spec["map_seed"], blocks=spec["blocks"],
                route_blocks="".join(sorted(set(_block(x) for x in spec["route"][1:-1]))),
                traffic_density=spec["traffic_density"], tolerance_m=spec["tolerance_m"],
                route_length_m=spec["route_length_m"], n_traffic_vehicles=fp[0], traffic_fingerprint=fp[1],
                outcome=outcome(info), route_completion=round(float(info["route_completion"]), 4),
                reward=round(float(total), 3), steps=n)


def _block(node):
    import re
    node = str(node).lstrip("-")
    if node.startswith(">"):
        return "I"
    m = re.match(r"^\d+(\D)", node)
    return m.group(1) if m else "?"


def run_fixed(group, act):
    """static_goal_traffic protocol: one env, spawn + traffic sequences seeded with FIXED_SEED, torch seeded once."""
    import torch
    from traffic_env import StaticGoalTrafficEnv
    torch.manual_seed(FIXED_SEED)
    np.random.seed(FIXED_SEED)
    if group in FULLSTATE_GROUPS:  # the original full-state env and observation, unchanged
        from full_state_env import StaticGoalTrafficFullStateEnv as StaticGoalTrafficEnv  # noqa: F811
    env = StaticGoalTrafficEnv(env_config(group, spawn_seed=FIXED_SEED, traffic_seed=FIXED_SEED))
    rows = []
    try:
        for ep in range(FIXED_EPISODES):
            env._last_obs, info0 = env.reset()
            info, total, n = drive(env, act)
            assert bool(info["goal_reached"]) == bool(info["arrive_dest"])
            rows.append(dict(set="fixed", group=group, episode=ep, traffic_seed=info0["traffic_seed"],
                             n_traffic_vehicles=info0["num_traffic_vehicles"], outcome=outcome(info),
                             route_completion=round(float(info["route_completion"]), 4), reward=round(float(total), 3),
                             steps=n))
    finally:
        env.close()
    return rows


def task(args):
    group, which, specs = args
    act = make_actor(group)
    if which == "fixed":
        return run_fixed(group, act)
    return [run_random_episode(group, act, s) for s in specs]


def run_all(workers, groups=None):
    """Evaluate the given groups (default: all) and write results/raw/<group>.json; then merge all raw files."""
    groups = groups or list(GROUPS)
    with open(TESTSET) as f:
        specs = json.load(f)
    tasks = [(g, "fixed", None) for g in groups]
    tasks += [(g, "random", specs[k::5]) for g in groups for k in range(5)]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        new = [r for chunk in pool.imap_unordered(task, tasks) for r in chunk]
    raw = os.path.join(RESULTS, "raw")
    os.makedirs(raw, exist_ok=True)
    for g in groups:
        with open(os.path.join(raw, f"{g}.json"), "w") as f:
            json.dump([r for r in new if r["group"] == g], f, indent=1)
    rows = []
    for g in GROUPS:
        p = os.path.join(raw, f"{g}.json")
        if os.path.exists(p):
            with open(p) as f:
                rows += json.load(f)
    rows.sort(key=lambda r: (r["set"], r["group"], r["episode"]))
    with open(os.path.join(RESULTS, "episodes.json"), "w") as f:
        json.dump(rows, f, indent=1)
    import csv
    for which in ("random", "fixed"):
        sub = [r for r in rows if r["set"] == which]
        with open(os.path.join(RESULTS, f"episodes_{which}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sub[0].keys()))
            w.writeheader()
            w.writerows(sub)
    print("episodes:", len(rows))


# ---------------------------------------------------------------- report
OUTS = ("success", "crash_vehicle", "off_road", "timeout")
LABEL = {"fixed_ppo_det": "Fixed PPO, deterministic", "fixed_ppo_sampled": "Fixed PPO, sampled",
         "rand_ppo_det": "Randomized PPO, deterministic", "rand_ppo_sampled": "Randomized PPO, sampled",
         "expert": "MetaDrive ExpertPolicy (reference)",
         "fixed_fs_det": "Fixed full-state PPO, deterministic", "fixed_fs_sampled": "Fixed full-state PPO, sampled",
         "rand_fs_det": "Randomized full-state PPO, deterministic",
         "rand_fs_sampled": "Randomized full-state PPO, sampled"}


def mcnemar(a, b):
    """Exact two-sided McNemar on paired success flags."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)
    return dict(only_a=only_a, only_b=only_b, p=round(p, 4))


def summarize(rows):
    return dict(episodes=len(rows), **{k: sum(r["outcome"] == k for r in rows) for k in OUTS},
                mean_route_completion=round(float(np.mean([r["route_completion"] for r in rows])), 3),
                mean_reward=round(float(np.mean([r["reward"] for r in rows])), 1))


def report():
    with open(os.path.join(RESULTS, "episodes.json")) as f:
        rows = json.load(f)
    out = dict(note="One training seed, 50 + 20 evaluation episodes: a pilot, not a statistical result.", sets={})
    md = []
    present = [g for g in GROUPS if any(r["group"] == g for r in rows)]
    for which, n in (("random", TEST_NUM_MAPS), ("fixed", FIXED_EPISODES)):
        title = (f"Held-out randomized test episodes (n={n})" if which == "random"
                 else f"Original fixed task: map X, trigger traffic 0.2, 5 m window (n={n})")
        md += [f"### {title}", "", "| Policy | Success | Vehicle collision | Off-road | Timeout | Mean route completion |",
               "|---|---|---|---|---|---|"]
        out["sets"][which] = {}
        for g in present:
            sub = sorted([r for r in rows if r["set"] == which and r["group"] == g], key=lambda r: r["episode"])
            s = summarize(sub)
            out["sets"][which][g] = s
            md.append(f"| {LABEL[g]} | {s['success']}/{n} | {s['crash_vehicle']} | {s['off_road']} | {s['timeout']} | "
                      f"{s['mean_route_completion']:.2f} |")
        md.append("")
        paired = {}
        flags = {g: [r["outcome"] == "success" for r in sorted([r for r in rows if r["set"] == which and r["group"] == g],
                                                                key=lambda r: r["episode"])] for g in present}
        for a, b in (("rand_ppo_det", "fixed_ppo_det"), ("rand_ppo_sampled", "fixed_ppo_sampled"),
                     ("rand_fs_det", "fixed_fs_det"), ("rand_fs_sampled", "fixed_fs_sampled"),
                     ("rand_ppo_det", "expert"), ("rand_ppo_sampled", "expert")):
            if a in flags and b in flags:
                paired[f"{a}_vs_{b}"] = mcnemar(flags[a], flags[b])
        out["sets"][which]["paired_success"] = paired
        if which == "random":
            # traffic must be identical for all policies in each episode
            fps = {}
            for r in rows:
                if r["set"] == "random":
                    fps.setdefault(r["episode"], set()).add((r["n_traffic_vehicles"], r["traffic_fingerprint"]))
            out["sets"][which]["traffic_identical_across_policies"] = all(len(v) == 1 for v in fps.values())
            # failures by condition
            by = {}
            for g in present:
                sub = [r for r in rows if r["set"] == "random" and r["group"] == g]
                d = {}
                for key, fn in (("traffic_density", lambda r: r["traffic_density"]),
                                ("tolerance_m", lambda r: r["tolerance_m"]),
                                ("route_has_intersection", lambda r: "X" in r["route_blocks"] or "T" in r["route_blocks"]),
                                ("route_length", lambda r: "80-150 m" if r["route_length_m"] < 150 else "150-250 m")):
                    cell = {}
                    for r in sub:
                        c = cell.setdefault(str(fn(r)), dict(n=0, success=0, crash_vehicle=0, off_road=0, timeout=0))
                        c["n"] += 1
                        c[r["outcome"]] += 1
                    d[key] = dict(sorted(cell.items()))
                by[g] = d
            out["sets"][which]["by_condition"] = by
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(RESULTS, "comparison.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(json.dumps({k: v["paired_success"] for k, v in out["sets"].items()}, indent=1))
    print("traffic identical:", out["sets"]["random"]["traffic_identical_across_policies"])


# ---------------------------------------------------------------- media
def arrival_region(nav, tol):
    fl, w = nav.final_lane, nav.final_lane.width
    n = len(nav.final_road.get_lanes(nav.map.road_network))
    L = fl.length
    return [fl.position(s, t) for s, t in [(L - tol, w / 2), (L + tol, w / 2), (L + tol, (0.5 - n) * w),
                                            (L - tol, (0.5 - n) * w)]]


def record(group, spec, out_path, every=2, size=560, fps=20):
    import cv2
    import imageio.v2 as imageio
    frames = []
    act = make_actor(group)

    def frame_cb(env, step, final_info):
        if final_info is None and step % every != 0:
            return
        nav = env.agent.navigation
        text = {"policy": LABEL[group], "map": f"seed {spec['map_seed']} ({spec['blocks']})",
                "traffic": f"density {spec['traffic_density']}", "goal window": f"+-{spec['tolerance_m']} m",
                "step": f"{step} (t={step * 0.1:.1f}s)", "speed": f"{env.agent.speed_km_h:.0f} km/h",
                "status": outcome(final_info).upper() if final_info is not None else "driving"}
        img = env.render(mode="topdown", window=False, screen_size=(size, size), film_size=(size, size),
                         center_on_map=True, scaling=None, draw_target_vehicle_trajectory=True, text=text)
        img = np.ascontiguousarray(img.copy())
        canvas = env.engine.top_down_renderer._frame_canvas
        pts = np.array([canvas.pos2pix(*p) for p in arrival_region(nav, spec["tolerance_m"])], dtype=np.int32)
        cv2.polylines(img, [pts], True, (0, 150, 0), 2)
        frames.append(img)
        if final_info is not None:
            frames.extend([img] * int(1.5 * fps))

    row = run_random_episode(group, act, spec, frame_cb=frame_cb)
    if out_path is None:
        return row, frames
    os.makedirs(MEDIA, exist_ok=True)
    imageio.mimsave(out_path, frames, duration=1000 / fps, loop=0)
    print(f"saved {out_path}: episode {spec['episode']} -> {row['outcome']} ({row['steps']} steps)")
    return row


COMPARE_GROUPS = ("fixed_ppo_det", "rand_ppo_det", "expert")


def compare(episode=None, fps=20):
    """media/side_by_side.gif: fixed PPO | randomized PPO | expert on the same test episode (same map, spawn,
    destination and traffic). Default episode: one where the randomized PPO succeeds and the fixed PPO fails,
    with traffic; else any where they differ; else the first episode with traffic."""
    import imageio.v2 as imageio
    with open(TESTSET) as f:
        specs = {s["episode"]: s for s in json.load(f)}
    with open(os.path.join(RESULTS, "episodes.json")) as f:
        rows = [r for r in json.load(f) if r["set"] == "random"]
    out = {(r["group"], r["episode"]): r["outcome"] for r in rows}
    if episode is None:
        eps = sorted(specs)
        pref = [e for e in eps if specs[e]["traffic_density"] > 0 and out.get(("rand_ppo_det", e)) == "success"
                and out.get(("fixed_ppo_det", e)) != "success" and out.get(("expert", e)) == "success"]
        pref += [e for e in eps if specs[e]["traffic_density"] > 0 and out.get(("rand_ppo_det", e)) == "success"
                 and out.get(("fixed_ppo_det", e)) != "success"]
        pref += [e for e in eps if out.get(("rand_ppo_det", e)) != out.get(("fixed_ppo_det", e))]
        pref += [e for e in eps if specs[e]["traffic_density"] > 0]
        episode = pref[0]
    panels, outcomes = [], {}
    for g in COMPARE_GROUPS:
        row, frames = record(g, specs[episode], None, fps=fps)
        assert (g, episode) not in out or out[(g, episode)] == row["outcome"], (g, episode, row["outcome"])
        panels.append(frames)
        outcomes[g] = row["outcome"]
    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]  # finished policies hold their last frame
    sep = np.full((panels[0][0].shape[0], 6, panels[0][0].shape[2]), 255, dtype=np.uint8)
    frames = [np.concatenate([x for f in fs for x in (f, sep)][:-1], axis=1) for fs in zip(*panels)]
    path = os.path.join(MEDIA, "side_by_side.gif")
    imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
    print(f"saved {path}: episode {episode} {outcomes}")
    index_path = os.path.join(MEDIA, "media_index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    index["side_by_side.gif"] = dict(episode=episode, panels=list(COMPARE_GROUPS), outcomes=outcomes,
                                     map_seed=specs[episode]["map_seed"], blocks=specs[episode]["blocks"],
                                     traffic_density=specs[episode]["traffic_density"],
                                     tolerance_m=specs[episode]["tolerance_m"])
    with open(index_path, "w") as f:
        json.dump(index, f, indent=1)


MEDIA_PREFIX = {"rand_fs_det": "randomized_fullstate", "rand_fs_sampled": "randomized_fullstate_sampled",
                "fixed_fs_det": "fixed_fullstate", "fixed_fs_sampled": "fixed_fullstate_sampled",
                "rand_ppo_det": "randomized_ppo", "rand_ppo_sampled": "randomized_ppo_sampled",
                "fixed_ppo_det": "fixed_ppo", "fixed_ppo_sampled": "fixed_ppo_sampled", "expert": "expert"}


def media(groups=None):
    """For each group: record its first success (with traffic) and first failure on the randomized test set.
    Each recording re-runs the episode and must reproduce the evaluated outcome and length."""
    with open(TESTSET) as f:
        specs = {s["episode"]: s for s in json.load(f)}
    with open(os.path.join(RESULTS, "episodes.json")) as f:
        all_rows = json.load(f)
    index_path = os.path.join(MEDIA, "media_index.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
    for group in groups or ["rand_ppo_det"]:
        rows = sorted([r for r in all_rows if r["set"] == "random" and r["group"] == group],
                      key=lambda r: r["episode"])
        succ = next(r for r in rows if r["outcome"] == "success" and r["traffic_density"] > 0)
        fail = next(r for r in rows if r["outcome"] != "success")
        for name, r in (("success", succ), ("failure", fail)):
            fname = f"{MEDIA_PREFIX[group]}_{name}.gif"
            rec = record(group, specs[r["episode"]], os.path.join(MEDIA, fname))
            assert rec["outcome"] == r["outcome"] and rec["steps"] == r["steps"], (rec, r)
            index[fname] = dict(group=group, episode=r["episode"], outcome=r["outcome"], steps=r["steps"],
                                map_seed=r["map_seed"], blocks=r["blocks"], traffic_density=r["traffic_density"],
                                tolerance_m=r["tolerance_m"])
    os.makedirs(MEDIA, exist_ok=True)
    with open(index_path, "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["testset", "run", "report", "media", "compare"])
    ap.add_argument("--episode", type=int, default=None, help="compare: test episode to show (default: auto)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--groups", type=str, default=None, help="comma-separated subset of GROUPS (default: all)")
    a = ap.parse_args()
    groups = a.groups.split(",") if a.groups else None
    {"testset": build_testset, "run": lambda: run_all(a.workers, groups), "report": report, "media": lambda: media(groups),
     "compare": lambda: compare(a.episode)}[a.cmd]()
