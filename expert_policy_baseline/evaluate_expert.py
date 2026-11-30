"""Evaluate MetaDrive's built-in PPO expert on the REACH task (success = MetaDrive's native ``arrive_dest``).

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY evaluate_expert.py --smoke                                   # 5 episodes, reference condition, + GIF
    $PY evaluate_expert.py --conditions all --workers 8              # 12 conditions x 2 modes x 100 episodes
    $PY evaluate_expert.py --aggregate                               # CSV / JSON / summary.json / comparison.png
    $PY evaluate_expert.py --media                                   # success + failure GIFs from the results
    $PY evaluate_expert.py --record ref sampled 10003 media/x.gif    # any single episode

No training happens here. The ego is driven by ``agent_policy`` (ExpertPolicy or its deterministic subclass);
the action given to env.step() is a constant full brake that MetaDrive ignores (see README, "Who drives?").
"""
import argparse
import csv
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from configs import (CONDITIONS, DENSITY_LADDER, DUMMY_ACTION, EPISODE_SEEDS, EXPERT_MODES, MEDIA,  # noqa: E402
                     MIN_ROUTE_LENGTH_M, MIN_SPAWN_CLEARANCE_M, ORDER, RESULTS, SMOKE_SEEDS, ensure_ref_map,
                     make_env_config)

OUTCOMES = ["success", "crash_vehicle", "crash_object_building", "out_of_road", "timeout", "other"]


# ============================================================== spawn / destination sampling
def socket_roads(env):
    """All block-socket roads (both directions) of the current map, i.e. the roads that connect blocks.

    MetaDrive itself picks the default destination from these (NodeNetworkNavigation.auto_assign_task uses
    block.get_socket_list()), so sampled destinations are the same kind of target as the default one.
    """
    rn = env.current_map.road_network
    out = []
    for block in env.current_map.blocks:
        for socket in block.get_socket_list():
            for road in (socket.positive_road, socket.negative_road):
                key = (road.start_node, road.end_node)
                if key not in out and road.start_node in rn.graph and road.end_node in rn.graph[road.start_node]:
                    out.append(key)
    return out


def route_to(rn, spawn_road, dest_road):
    """The route MetaDrive's navigation will use (same BFS as NodeRoadNetwork.shortest_path), or None if the
    destination is unreachable or the route would not start on the spawn road / end on the destination road."""
    if dest_road == spawn_road:
        return None
    path = next(rn.bfs_paths(spawn_road[0], dest_road[1]), [])
    if len(path) < 3 or path[1] != spawn_road[1] or path[-2] != dest_road[0]:
        return None
    return path


def path_length(rn, path):
    # identical to NodeNetworkNavigation.total_length
    return float(sum(rn.graph[a][b][0].length for a, b in zip(path[:-1], path[1:])))


def valid_destinations(rn, roads, spawn_road, spawn_long):
    out = []
    for dest in roads:
        path = route_to(rn, spawn_road, dest)
        if path is not None and path_length(rn, path) - spawn_long >= MIN_ROUTE_LENGTH_M:
            out.append((dest, path))
    return out


def other_vehicles(env):
    from metadrive.component.vehicle.base_vehicle import BaseVehicle
    return [o for o in env.engine.get_objects().values() if isinstance(o, BaseVehicle) and o is not env.agent]


def _new_env(condition, mode, agent_override=None):
    from metadrive.envs.metadrive_env import MetaDriveEnv
    cfg = make_env_config(condition, mode)
    if agent_override:
        # a user agent_configs entry replaces MetaDriveEnv's default one, so start from MetaDrive's own default
        # (use_special_color, spawn_lane_index=(">", ">>", 0)) and only change the overridden keys
        agent = dict(MetaDriveEnv.default_config()["agent_configs"]["default_agent"])
        agent.update(agent_override)
        cfg["agent_configs"] = {"default_agent": agent}
    return MetaDriveEnv(cfg)


def make_episode_env(condition, mode, seed):
    """Create a fresh env for one episode and reset it with MetaDrive's normal seeding.

    A fresh env per episode is required for exact reproducibility: replaying a seed in an env that has already
    run episodes diverges after ~30-90 steps (state carried across resets; see README "Reproducibility"), whereas
    a fresh env replays bit-exactly. Spawn/destination overrides are passed in the constructor config
    (agent_configs), never by mutating a live env. Every override is verified against the route that MetaDrive's
    navigation module computed. Returns (env, meta).
    """
    mode_sd = CONDITIONS[condition]["spawn_dest"]
    meta = dict(spawn_resamples=0)
    if mode_sd == "default":
        env = _new_env(condition, mode)
        env.reset(seed=seed)
        return env, meta

    # probe env: same seed -> same map (and spawn lane); only used to read the road network
    probe = _new_env(condition, mode)
    try:
        probe.reset(seed=seed)
        rn = probe.current_map.road_network
        roads = socket_roads(probe)
        default_spawn = tuple(probe.agent.lane_index)  # lane chosen by MetaDrive's random_spawn_lane_index
        default_long = float(probe.config["agent_configs"]["default_agent"]["spawn_longitude"])
        rng = np.random.default_rng(seed)  # independent stream, fully determined by the episode seed
        proposals = []
        if mode_sd == "random_dest":
            dests = valid_destinations(rn, roads, default_spawn[:2], default_long)
            assert dests, "no reachable destination from {}".format(default_spawn)
            dest, path = dests[rng.integers(len(dests))]
            proposals.append((dict(destination=dest[1]), path, None, len(dests)))
        else:
            assert mode_sd == "random_spawn_dest"
            while len(proposals) < 100:
                road = roads[rng.integers(len(roads))]
                lanes = rn.graph[road[0]][road[1]]
                lane_idx = int(rng.integers(len(lanes)))
                if lanes[lane_idx].length < 20:
                    continue
                long = float(rng.uniform(5.0, lanes[lane_idx].length - 10.0))
                dests = valid_destinations(rn, roads, road, long)
                if not dests:
                    continue
                dest, path = dests[rng.integers(len(dests))]
                proposals.append((dict(spawn_lane_index=(road[0], road[1], lane_idx), spawn_longitude=long,
                                       destination=dest[1]), path, road, len(dests)))
    finally:
        probe.close()

    for attempt, (override, path, road, n_cand) in enumerate(proposals):
        env = _new_env(condition, mode, override)
        env.reset(seed=seed)
        nav = env.agent.navigation
        assert list(nav.checkpoints) == list(path), (nav.checkpoints, path)
        if road is None:  # random_dest: spawn must be MetaDrive's own default spawn
            assert tuple(env.agent.lane_index) == default_spawn, (env.agent.lane_index, default_spawn)
            meta.update(candidates=n_cand)
            return env, meta
        assert tuple(env.agent.lane_index[:2]) == road, (env.agent.lane_index, road)
        clearance = min([np.linalg.norm(np.asarray(v.position) - np.asarray(env.agent.position))
                         for v in other_vehicles(env)] + [np.inf])
        if clearance >= MIN_SPAWN_CLEARANCE_M:
            meta.update(spawn_resamples=attempt, candidates=n_cand)
            return env, meta
        env.close()
    raise RuntimeError("could not sample a valid spawn/destination pair for seed {}".format(seed))


# ============================================================== one episode
def classify(info):
    if info["arrive_dest"]:
        return "success"
    if info["crash_vehicle"]:
        return "crash_vehicle"
    if info["crash_object"] or info["crash_building"]:
        return "crash_object_building"
    if info["out_of_road"]:
        return "out_of_road"
    if info["max_step"]:
        return "timeout"
    return "other"


def block_type(node):
    """PG node names are '<block index><block ID>...' (e.g. '3X1_0_'); '>' nodes belong to the first block 'I'."""
    import re
    node = str(node).lstrip("-")
    if node.startswith(">"):
        return "I"
    m = re.match(r"^\d+(\D)", node)
    return m.group(1) if m else "?"


def stuck_behind_stopped_traffic(env):
    """Diagnostic for timeouts: ego (almost) stopped with a stopped vehicle within 30 m ahead, +-6 m laterally."""
    ego = env.agent
    if ego.speed_km_h > 1.0:
        return False
    for v in other_vehicles(env):
        fwd, lat = ego.convert_to_local_coordinates(v.position, ego.position)
        if 0 < fwd < 30 and abs(lat) < 6 and v.speed_km_h < 1.0:
            return True
    return False


def run_episode(condition, mode, episode, seed, frame_cb=None):
    """One episode in its own env (created, reset, run, closed)."""
    t0 = time.time()
    env, meta = make_episode_env(condition, mode, seed)
    try:
        return _run(env, condition, mode, episode, seed, meta, t0, frame_cb)
    finally:
        env.close()


def _run(env, condition, mode, episode, seed, meta, t0, frame_cb):
    import torch
    # The official ExpertPolicy samples with torch.normal (numpy fallback: np.random.normal) from the global RNG,
    # which MetaDrive does not seed. Seeding it here makes sampled episodes reproducible and paired across modes.
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy = env.engine.get_policy(env.agent.id)
    assert type(policy) is EXPERT_MODES[mode], "ego is not driven by the expert: {}".format(policy)
    nav = env.agent.navigation
    c = CONDITIONS[condition]
    row = dict(condition=condition, group=c["group"], mode=mode, episode=episode, seed=seed, map=str(c["map"]),
               traffic_density=c["traffic_density"], traffic_mode=c["traffic_mode"], spawn_dest=c["spawn_dest"],
               spawn_lane="|".join(map(str, env.agent.lane_index)),
               spawn_longitude=round(float(env.config["agent_configs"]["default_agent"]["spawn_longitude"]), 2),
               destination=str(nav.checkpoints[-1]), route_roads=len(nav.checkpoints) - 1,
               route_length_m=round(float(nav.total_length), 1), n_traffic_vehicles=len(other_vehicles(env)),
               spawn_resamples=meta["spawn_resamples"], dest_candidates=meta.get("candidates", ""))
    if frame_cb:
        frame_cb(env, 0, None)

    ep_reward, speeds, applied_diff = 0.0, [], []
    while True:
        obs, reward, terminated, truncated, info = env.step(DUMMY_ACTION)
        ep_reward += reward
        speeds.append(env.agent.speed_km_h)
        applied_diff.append(float(np.abs(np.asarray(info["raw_action"]) - DUMMY_ACTION).max()))
        if frame_cb:
            frame_cb(env, len(speeds), info if (terminated or truncated) else None)
        if terminated or truncated:
            break

    outcome = classify(info)
    dt = env.config["physics_world_step_size"] * env.config["decision_repeat"]
    n = len(speeds)
    row.update(
        outcome=outcome,
        success=int(info["arrive_dest"]),
        crash_vehicle=int(info["crash_vehicle"]),
        crash_object=int(info["crash_object"]),
        crash_building=int(info["crash_building"]),
        crash_object_or_building=int(info["crash_object"] or info["crash_building"]),
        crash_human=int(info["crash_human"]),
        crash_sidewalk=int(info["crash_sidewalk"]),
        out_of_road=int(info["out_of_road"]),
        timeout=int(info["max_step"] and not info["arrive_dest"]),
        episode_reward=round(float(ep_reward), 3),
        episode_length=n,
        time_to_destination_s=round(n * dt, 2) if info["arrive_dest"] else "",
        route_completion=round(float(info["route_completion"]), 4),
        mean_speed_kmh=round(float(np.mean(speeds)), 2),
        stationary_frac=round(float(np.mean(np.asarray(speeds) < 1.0)), 3),
        end_lane="|".join(map(str, env.agent.lane_index)),
        end_block=block_type(env.agent.lane_index[1]),
        timeout_stuck_behind_stopped_traffic=int(outcome == "timeout" and stuck_behind_stopped_traffic(env)),
        # 1 if any step's applied action differed from the env.step() input -> the input was not used
        input_action_ignored=int(max(applied_diff) > 1e-6),
        wall_s=round(time.time() - t0, 2),
    )
    assert abs(ep_reward - info["episode_reward"]) < 1e-3
    return row


def run_task(task):
    condition, mode, seeds, out_path = task
    import torch
    torch.set_num_threads(1)
    rows = [run_episode(condition, mode, i, seed) for i, seed in enumerate(seeds)]
    with open(out_path, "w") as f:
        json.dump(rows, f)
    s = np.mean([r["success"] for r in rows])
    print(f"[done] {condition:18s} {mode:13s} success {s:.2f} ({len(rows)} ep)", flush=True)
    return out_path


# ============================================================== aggregation
def wilson(k, n, z=1.96):
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def summarize(rows):
    n = len(rows)
    out = dict(episodes=n)
    for key in ["success", "crash_vehicle", "crash_object_or_building", "out_of_road", "timeout",
                "timeout_stuck_behind_stopped_traffic"]:
        k = int(sum(r[key] for r in rows))
        out[key] = dict(count=k, rate=round(k / n, 4), ci95=wilson(k, n))
    out["outcome_counts"] = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    for key in ["episode_reward", "episode_length", "route_length_m", "mean_speed_kmh", "route_completion"]:
        v = np.array([r[key] for r in rows], dtype=float)
        out[key] = dict(mean=round(float(v.mean()), 3), std=round(float(v.std(ddof=1)) if n > 1 else 0.0, 3))
    t = np.array([r["time_to_destination_s"] for r in rows if r["success"]], dtype=float)
    out["time_to_destination_s"] = dict(
        n=int(t.size), mean=round(float(t.mean()), 2) if t.size else None,
        std=round(float(t.std(ddof=1)), 2) if t.size > 1 else None,
        median=round(float(np.median(t)), 2) if t.size else None)
    out["input_action_ignored_all_episodes"] = bool(all(r["input_action_ignored"] for r in rows))
    return out


def paired(rows_a, rows_b):
    a = {r["seed"]: r["success"] for r in rows_a}
    b = {r["seed"]: r["success"] for r in rows_b}
    seeds = sorted(set(a) & set(b))
    both = sum(a[s] and b[s] for s in seeds)
    only_a = sum(a[s] and not b[s] for s in seeds)
    only_b = sum(b[s] and not a[s] for s in seeds)
    # exact two-sided McNemar (binomial) test on discordant pairs
    m = only_a + only_b
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** m)
    return dict(seeds=len(seeds), both_success=both, only_sampled=only_a, only_deterministic=only_b,
                neither=len(seeds) - both - only_a - only_b, mcnemar_exact_p=round(p, 4))


CSV_FIELDS = None


def aggregate(results_dir=RESULTS):
    import metadrive
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "raw", "*.json"))):
        with open(path) as f:
            rows += json.load(f)
    order = {c: i for i, c in enumerate(ORDER)}
    rows.sort(key=lambda r: (order.get(r["condition"], 99), r["mode"], r["episode"]))
    fields = list(rows[0].keys())
    with open(os.path.join(results_dir, "episode_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(results_dir, "episode_results.json"), "w") as f:
        json.dump(rows, f, indent=1)

    by = {}
    for r in rows:
        by.setdefault((r["condition"], r["mode"]), []).append(r)
    conditions = {}
    for cond in [c for c in ORDER if any(k[0] == c for k in by)]:
        entry = dict(group=CONDITIONS[cond]["group"], parent=CONDITIONS[cond]["parent"],
                     description=CONDITIONS[cond]["desc"],
                     config={k: str(v) for k, v in CONDITIONS[cond].items() if k not in ("group", "parent", "desc")})
        for mode in EXPERT_MODES:
            if (cond, mode) in by:
                entry[mode] = summarize(by[(cond, mode)])
        if all((cond, m) in by for m in EXPERT_MODES):
            entry["paired_sampled_vs_deterministic"] = paired(by[(cond, "sampled")], by[(cond, "deterministic")])
        conditions[cond] = entry
    from metadrive.version import VERSION
    summary = dict(
        task="REACH: success = MetaDriveEnv info['arrive_dest'] (enter destination region; no need to stay)",
        metadrive_version=VERSION, metadrive_path=os.path.dirname(metadrive.__file__),
        episode_seeds=[min(r["seed"] for r in rows), max(r["seed"] for r in rows)],
        horizon_steps=1000, step_seconds=0.1,
        modes={"sampled": "metadrive.policy.expert_policy.ExpertPolicy (official, unchanged)",
               "deterministic": "configs.DeterministicExpertPolicy (expert(vehicle, deterministic=True))"},
        conditions=conditions)
    with open(os.path.join(results_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print_table(conditions)
    try:
        plot_comparison(conditions, os.path.join(results_dir, "comparison.png"))
    except ImportError as e:
        print("plot skipped:", e)
    return summary


def print_table(conditions):
    hdr = f"{'condition':18s} {'mode':13s} {'succ':>5s} {'crV':>4s} {'crO':>4s} {'off':>4s} {'tout':>4s} " \
          f"{'reward':>7s} {'len':>6s} {'t_dest':>6s}"
    print(hdr)
    for cond, e in conditions.items():
        for mode in EXPERT_MODES:
            if mode not in e:
                continue
            s = e[mode]
            print(f"{cond:18s} {mode:13s} {s['success']['rate']:5.2f} {s['crash_vehicle']['count']:4d} "
                  f"{s['crash_object_or_building']['count']:4d} {s['out_of_road']['count']:4d} "
                  f"{s['timeout']['count']:4d} {s['episode_reward']['mean']:7.1f} {s['episode_length']['mean']:6.0f} "
                  f"{s['time_to_destination_s']['mean'] or float('nan'):6.1f}")


def plot_comparison(conditions, out_path):
    from plot_results import plot  # kept separate so the evaluation itself has no plotting dependency
    plot(conditions, out_path, ORDER, DENSITY_LADDER)


# ============================================================== recording
def arrival_region(nav):
    """Corners of MetaDriveEnv._is_arrive_destination's region: final lane end +-5 m, across all final-road lanes."""
    fl = nav.final_lane
    w = nav.final_lane.width
    n = len(nav.final_road.get_lanes(nav.map.road_network))
    L = fl.length
    return [fl.position(s, t) for s, t in [(L - 5, w / 2), (L + 5, w / 2), (L + 5, (0.5 - n) * w),
                                            (L - 5, (0.5 - n) * w)]]


def record(condition, mode, seed, out_path, every=2, size=560, fps=20):
    import cv2
    import imageio.v2 as imageio
    ensure_ref_map()
    frames = []

    def frame_cb(env, step, final_info):
        if final_info is None and step % every != 0:
            return
        nav = env.agent.navigation
        status = classify(final_info).upper() if final_info is not None else "driving"
        text = {"condition": condition, "expert": mode, "seed": seed, "step": f"{step} (t={step * 0.1:.1f}s)",
                "speed": f"{env.agent.speed_km_h:.0f} km/h",
                "route left": f"{nav.total_length * (1 - nav.route_completion):.0f} m", "status": status}
        img = env.render(mode="topdown", window=False, screen_size=(size, size), film_size=(size, size),
                         center_on_map=True, scaling=None, draw_target_vehicle_trajectory=True, text=text)
        img = np.ascontiguousarray(img.copy())
        canvas = env.engine.top_down_renderer._frame_canvas
        pts = np.array([canvas.pos2pix(*p) for p in arrival_region(nav)], dtype=np.int32)
        cv2.polylines(img, [pts], True, (0, 150, 0), 2)
        cv2.putText(img, "destination", tuple(int(v) for v in pts.min(axis=0) - [0, 6]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 120, 0), 1, cv2.LINE_AA)
        frames.append(img)
        if final_info is not None:
            frames.extend([img] * int(1.5 * fps))

    row = run_episode(condition, mode, -1, seed, frame_cb=frame_cb)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    imageio.mimsave(out_path, frames, duration=1000 / fps, loop=0)
    print(f"saved {out_path}: {condition} {mode} seed {seed} -> {row['outcome']} in {row['episode_length']} steps")
    return row


def pick_media(results_dir=RESULTS):
    """Record one success and one failure of the official (sampled) expert, preferring the reference condition and
    collisions/off-road over timeouts. Each recording re-runs the episode and must reproduce the CSV outcome."""
    with open(os.path.join(results_dir, "episode_results.json")) as f:
        rows = json.load(f)
    rows = [r for r in rows if r["mode"] == "sampled"]
    order = {c: i for i, c in enumerate(ORDER)}
    rows.sort(key=lambda r: (order[r["condition"]], r["episode"]))
    success = next(r for r in rows if r["condition"] == "ref" and r["success"])
    prio = {"crash_vehicle": 0, "crash_object_building": 0, "out_of_road": 0, "timeout": 1, "other": 2}
    failures = [r for r in rows if not r["success"]]
    failure = min(failures, key=lambda r: (r["condition"] != "ref", prio[r["outcome"]], order[r["condition"]],
                                           r["episode"]))
    picks = []
    for name, r in [("expert_success.gif", success), ("expert_failure.gif", failure)]:
        rec = record(r["condition"], r["mode"], r["seed"], os.path.join(MEDIA, name))
        same = rec["outcome"] == r["outcome"] and rec["episode_length"] == r["episode_length"]
        print(f"  reproduces evaluation row: {same} (eval: {r['outcome']} / {r['episode_length']} steps)")
        picks.append(dict(file=name, condition=r["condition"], mode=r["mode"], seed=r["seed"],
                          outcome=rec["outcome"], steps=rec["episode_length"], reproduced=same))
    with open(os.path.join(MEDIA, "media_index.json"), "w") as f:
        json.dump(picks, f, indent=1)


# ============================================================== smoke test
def smoke():
    ensure_ref_map()
    out_dir = os.path.join(RESULTS, "smoke")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for mode in EXPERT_MODES:
        for i, seed in enumerate(SMOKE_SEEDS):
            r = run_episode("ref", mode, i, seed)
            rows.append(r)
            print(f"smoke {mode:13s} seed {seed}: {r['outcome']:14s} steps {r['episode_length']:4d} "
                  f"reward {r['episode_reward']:7.1f}  input ignored: {bool(r['input_action_ignored'])}")
    with open(os.path.join(out_dir, "smoke_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    record("ref", "sampled", SMOKE_SEEDS[0], os.path.join(MEDIA, "smoke_ref_seed{}.gif".format(SMOKE_SEEDS[0])))


# ============================================================== main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--conditions", nargs="*", default=None, help="'all' or condition names")
    ap.add_argument("--modes", nargs="*", default=list(EXPERT_MODES))
    ap.add_argument("--episodes", type=int, default=len(EPISODE_SEEDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--results-dir", default=RESULTS)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--media", action="store_true")
    ap.add_argument("--record", nargs=4, metavar=("CONDITION", "MODE", "SEED", "OUT"))
    args = ap.parse_args()

    if args.smoke:
        smoke()
    if args.conditions:
        conds = ORDER if args.conditions == ["all"] else args.conditions
        ensure_ref_map()  # generate the reference map once, before workers start
        raw = os.path.join(args.results_dir, "raw")
        os.makedirs(raw, exist_ok=True)
        tasks = [(c, m, EPISODE_SEEDS[:args.episodes], os.path.join(raw, f"{c}__{m}.json"))
                 for c in conds for m in args.modes]
        t0 = time.time()
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run_task, tasks))
        print(f"{len(tasks)} tasks in {time.time() - t0:.0f} s")
        aggregate(args.results_dir)
    elif args.aggregate:
        aggregate(args.results_dir)
    if args.media:
        pick_media(args.results_dir)
    if args.record:
        c, m, s, o = args.record
        record(c, m, int(s), o)
