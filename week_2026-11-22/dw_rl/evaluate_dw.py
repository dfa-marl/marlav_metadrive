"""Evaluation of dynamic-waypoint PPO runs: fixed episode sets, both action modes, selection on validation only.

Episode sets (held-out maps; training uses map seeds 0-4999), built once and stored as specs:
  validation  100 episodes from map seeds 200000+, density 0/0.1/0.2/0.3 balanced -> checkpoint / setting selection
  test        100 episodes from map seeds 100000+, same balance                    -> run once per selected group
  (maps with no usable episode, e.g. no route of 120 m or more, are skipped; the next map seed is used)
Protocol per episode (as randomized_ppo_pilot/evaluate.py): fresh env, reset_to_spec, random_traffic=False (traffic is
a function of the map seed), torch + numpy seeded with the map seed. Main score: DETERMINISTIC success (mean action);
sampled success is reported next to it as a diagnostic of noise reliance.

    PY=~/.venvs/metadrive-static-goal/bin/python; E=week_2026-11-22/dw_rl/evaluate_dw.py
    $PY $E build                                   # writes results/{validation,test}_episodes_spec.json
    $PY $E run --set validation --runs R0_std-0.3_s0,... --ks all --workers 8
    $PY $E select --runs ...                       # per run: best checkpoint by deterministic validation success
    $PY $E run --set test --groups-from results/selection_<tag>.json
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
from dw_env import OUTCOMES, DynamicWaypointEnv, outcome  # noqa: E402

RUNS = os.path.join(HERE, "runs")
RESULTS = os.path.join(HERE, "results")
SETS = {"validation": (200_000, 200), "test": (100_000, 200)}  # (first map seed, maps available)
SET_SIZE = 100  # episodes per set; maps without a usable episode (no route >= 120 m) are skipped
DENSITIES = (0.0, 0.1, 0.2, 0.3)


# ------------------------------------------------------------------ episode sets
def make_env(set_name, **extra):
    start, num = SETS[set_name]
    return DynamicWaypointEnv(dict(start_seed=start, num_scenarios=num, random_traffic=False, **extra))


def traffic_fingerprint(env):
    from evaluate_expert import other_vehicles
    pos = sorted((round(float(v.position[0]), 2), round(float(v.position[1]), 2)) for v in other_vehicles(env))
    return len(pos), round(float(sum(x + 2 * y for x, y in pos)), 2)


def build(set_name):
    start, num = SETS[set_name]
    specs = []
    for i in range(num):
        if len(specs) == SET_SIZE:
            break
        seed = start + i
        rng = np.random.default_rng(seed)
        env = make_env(set_name)
        try:
            proposals = env.propose_dw(rng, seed, DENSITIES[len(specs) % 4])
        finally:
            env.close()
        for k, spec in enumerate(proposals):
            env = make_env(set_name)
            try:
                env.reset_to_spec(spec)
                ok = env.episode_ok()
                fp = traffic_fingerprint(env)
            finally:
                env.close()
            if ok:
                specs.append(dict(spec, episode=len(specs), spawn_resamples=k, n_traffic_vehicles=fp[0], traffic_fingerprint=fp[1]))
                break
        else:
            print("no valid episode on map", seed, "- skipped", flush=True)
            continue
        s = specs[-1]
        print(set_name, i, s["blocks"], s["route_length_m"], s["traffic_density"], s["target"], flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{set_name}_episodes_spec.json"), "w") as f:
        json.dump(specs, f, indent=1)


def load_specs(set_name):
    with open(os.path.join(RESULTS, f"{set_name}_episodes_spec.json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ checkpoints
def trial(run):
    t = glob.glob(os.path.join(RUNS, run, "PPO_*"))
    assert len(t) == 1, (run, t)
    return t[0]


def checkpoints(run):
    """{k (thousand steps): checkpoint dir} for the run's milestone checkpoints."""
    import csv
    tr = trial(run)
    with open(os.path.join(tr, "progress.csv")) as f:
        steps = {int(r["training_iteration"]): int(r["timesteps_total"]) for r in csv.DictReader(f)}
    out = {}
    for c in sorted(glob.glob(os.path.join(tr, "checkpoint_*"))):
        ts = steps.get(int(c.rsplit("_", 1)[1]))
        if ts is not None:
            out[int(round(ts / 1000 / 500) * 500)] = c
    return out


def load_policy(ckpt):
    import fixed_std_model  # noqa: F401  (registers the custom model before unpickling)
    from ray.rllib.policy.policy import Policy
    return Policy.from_checkpoint(os.path.join(ckpt, "policies", "default_policy"))


# ------------------------------------------------------------------ one episode
def run_episode(act, spec, set_name, frames=None, reward_variant="R0"):
    import torch
    torch.manual_seed(spec["map_seed"])
    np.random.seed(spec["map_seed"])
    env = make_env(set_name, reward_variant=reward_variant)
    try:
        obs, info = env.reset_to_spec(spec)
        if frames is not None:
            frames.append(snapshot(env, None))
        total, steps = 0.0, []
        while True:
            action, dist = act(obs)
            obs, r, term, trunc, info = env.step(action)
            assert info["policy"] == "EnvInputPolicy" and np.allclose(info["raw_action"], action, atol=1e-6)
            total += r
            if dist is not None:
                steps.append([*dist, action[0], action[1], float(env.agent.speed)])
            if frames is not None:
                frames.append(snapshot(env, info if (term or trunc) else None))
            if term or trunc:
                break
    finally:
        env.close()
    row = dict(episode=spec["episode"], map_seed=spec["map_seed"], blocks=spec["blocks"],
               traffic_density=spec["traffic_density"], route_length_m=spec["route_length_m"],
               gap_m=spec["target"]["gap_m"], target_kmh=spec["target"]["speed_kmh"],
               target_lane_change=spec["target"]["change_at_tick"] is not None,
               outcome=outcome(info), reward=round(float(total), 3), steps=int(info["wp_tick"]),
               success_tick=info["wp_success_tick"], min_dist=info["wp_min_dist"],
               in_region_ever=bool(info["wp_in_region_ever"]), overshoot_ticks=int(info["wp_overshoot_ticks"]),
               passed_target_ticks=int(info["wp_passed_target_ticks"]),
               goal_invalid_reason=info.get("goal_invalid_reason"))
    return row, (np.array(steps, dtype=np.float32) if steps else None)


def policy_actor(policy, explore):
    def act(obs):
        a, _, extra = policy.compute_single_action(obs, explore=explore)
        d = np.asarray(extra["action_dist_inputs"], dtype=float)
        return np.clip(a, -1.0, 1.0).astype(np.float32), [d[0], d[1], np.exp(d[2]), np.exp(d[3])]
    return act


def summarize(rows, st):
    n = len(rows)
    out = dict(episodes=n, **{o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES})
    ok = [r for r in rows if r["outcome"] == "success"]
    out["mean_reward"] = float(np.mean([r["reward"] for r in rows]))
    out["mean_success_time_s"] = float(np.mean([r["success_tick"] * 0.1 for r in ok])) if ok else None
    out["entered_region"] = sum(r["in_region_ever"] for r in rows)
    out["episodes_overshoot"] = sum(r["overshoot_ticks"] > 0 for r in rows)
    out["episodes_passed_target"] = sum(r["passed_target_ticks"] > 0 for r in rows)
    if st is not None and len(st):
        out["median_std_steer"] = float(np.median(st[:, 2]))
        out["median_std_throttle"] = float(np.median(st[:, 3]))
        out["share_throttle_std_over_1"] = float(np.mean(st[:, 3] > 1))
        out["share_gauss_throttle_over_1"] = float(np.mean(st[:, 1] > 1))
        out["share_applied_brake"] = float(np.mean(st[:, 5] < 0))
    return out


def reward_of(run):
    return run.split("_")[0]


def run_group(task):
    run, k, mode, set_name = task
    import torch
    torch.set_num_threads(1)
    ckpt = checkpoints(run)[k]
    policy = load_policy(ckpt)
    act = policy_actor(policy, explore=(mode == "stoch"))
    t0, rows, sts = time.time(), [], []
    for spec in load_specs(set_name):
        r, st = run_episode(act, spec, set_name, reward_variant=reward_of(run))
        rows.append(r)
        if st is not None:
            sts.append(st)
    allst = np.concatenate(sts) if sts else None
    s = summarize(rows, allst)
    out = os.path.join(RESULTS, set_name, run)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{k}k_{mode}.json"), "w") as f:
        json.dump(dict(run=run, k=k, mode=mode, set=set_name, checkpoint=ckpt, summary=s, episodes=rows,
                       wall_s=round(time.time() - t0, 1)), f, indent=1, default=str)
    print(f"{set_name:10s} {run:22s} {k:5d}k {mode:5s} success {s['success']:3d} crash {s['crash_vehicle']:3d} "
          f"off {s['off_road']:3d} inval {s['goal_invalid']:3d} end {s['route_end']:3d} tout {s['timeout']:3d} "
          f"R {s['mean_reward']:7.1f} med-std {s.get('median_std_steer', 0):.2f}/{s.get('median_std_throttle', 0):.2f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    return task


def load(set_name, run, k, mode):
    with open(os.path.join(RESULTS, set_name, run, f"{k}k_{mode}.json")) as f:
        return json.load(f)


def rank_key(s):
    return (s["success"], -s["crash_vehicle"], s["mean_reward"])


def cmd_select(runs, tag):
    sel = {}
    for run in runs:
        rows = {}
        for k in checkpoints(run):
            p = os.path.join(RESULTS, "validation", run, f"{k}k_det.json")
            if os.path.exists(p):
                rows[k] = load("validation", run, k, "det")["summary"]
        best = max(rows, key=lambda k: rank_key(rows[k]))
        stoch = load("validation", run, best, "stoch")["summary"] if os.path.exists(
            os.path.join(RESULTS, "validation", run, f"{best}k_stoch.json")) else None
        sel[run] = dict(best_k=best, det=rows[best], stoch=stoch,
                        curve_det={k: rows[k]["success"] for k in sorted(rows)})
    order = sorted(runs, key=lambda r: rank_key(sel[r]["det"]), reverse=True)
    out = dict(rule="per run: checkpoint with the most DETERMINISTIC validation successes (then fewest vehicle "
                    "crashes, then mean reward); runs ranked the same way", ranking=order, runs=sel,
               test_groups=[[r, sel[r]["best_k"], m] for r in runs for m in ("det", "stoch")])
    with open(os.path.join(RESULTS, f"selection_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    for r in order:
        s, st = sel[r]["det"], sel[r]["stoch"]
        print(f"{r:24s} best {sel[r]['best_k']:5d}k  det success {s['success']:3d}  stoch success "
              f"{st['success'] if st else '-'}  curve {sel[r]['curve_det']}")


# ------------------------------------------------------------------ GIF frames and rendering
def snapshot(env, final_info):
    d = env.dw
    t = env.target()
    ego = env.agent
    others = [(float(v.position[0]), float(v.position[1]), float(v.heading_theta)) for v in env.engine.get_objects().values()
              if hasattr(v, "heading_theta") and v is not ego and v is not t and hasattr(v, "navigation")]
    box = None
    if d["live"].valid:
        lane = env.current_map.road_network.get_lane(d["live"].lane_index)
        L = d["live"].longitudinal
        box = [list(map(float, lane.position(L + a, b))) for a, b in
               ((-2.5, -lane.width / 2), (2.5, -lane.width / 2), (2.5, lane.width / 2), (-2.5, lane.width / 2))]
    return dict(tick=d["tick"], ego=(float(ego.position[0]), float(ego.position[1]), float(ego.heading_theta)),
                speed=float(ego.speed), target=(float(t.position[0]), float(t.position[1]), float(t.heading_theta))
                if t is not None else None, target_speed=float(t.speed) if t is not None else None,
                held=d["held"].position if d["held"].valid else None, box=box, others=others,
                dist=d["dist"], hold=d["hold"], final=outcome(final_info) if final_info else None)


def lane_polys(spec):
    set_name = next(n for n, (start, num) in SETS.items() if start <= spec["map_seed"] < start + num)
    env = make_env(set_name)
    try:
        env.propose(np.random.default_rng(0), spec["map_seed"], 0.0, 5.0, n=1)
        polys = []
        g = env.current_map.road_network.graph
        for s in g:
            for e in g[s]:
                for lane in g[s][e]:
                    ss = np.linspace(0, lane.length, max(4, int(lane.length / 3)))
                    left = [lane.position(x, -lane.width / 2) for x in ss]
                    right = [lane.position(x, lane.width / 2) for x in ss[::-1]]
                    polys.append(np.array(left + right))
        return polys
    finally:
        env.close()


LABEL_COLOR = {"success": "#2ca02c", "crash_vehicle": "#d62728", "off_road": "#d62728", "goal_invalid": "#7f7f7f",
               "route_end": "#ff7f0e", "timeout": "#ff7f0e"}


def render_frames(frames, polys, title, size=(6.4, 3.6), dpi=80, behind=25.0, ahead=55.0, half_width=20.0):
    """Ego-frame top-down view: the ego's heading always points right; 25 m behind to 55 m ahead."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Polygon

    def car(x, y, h, L=4.5, W=1.9):
        c, s = np.cos(h), np.sin(h)
        pts = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
        return pts @ np.array([[c, s], [-s, c]]) + [x, y]

    fig = plt.figure(figsize=size, dpi=dpi)
    ax = fig.add_axes([0.01, 0.2, 0.98, 0.7])
    ax.set_xlim(-behind, ahead)
    ax.set_ylim(-half_width, half_width)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.text(0.02, 0.95, title, fontsize=8.5, weight="bold", va="center")
    lanes = PolyCollection([], facecolors="#e3e3e3", edgecolors="#bdbdbd", linewidths=0.4, zorder=0)
    ax.add_collection(lanes)
    ego_p = Polygon(car(0, 0, 0), fc="#1f77b4", ec="k", lw=0.6, zorder=5)
    tgt_p = Polygon(np.zeros((4, 2)), fc="#ff7f0e", ec="k", lw=0.6, zorder=5)
    box_p = Polygon(np.zeros((4, 2)), fc="#d62728", alpha=0.22, ec="#d62728", lw=1.2, ls="--", zorder=3)
    for p in (ego_p, tgt_p, box_p):
        ax.add_patch(p)
    other_ps = [Polygon(np.zeros((4, 2)), fc="#8c8c8c", ec="k", lw=0.4, zorder=4) for _ in range(30)]
    for p in other_ps:
        ax.add_patch(p)
    star, = ax.plot([], [], marker="*", color="#d62728", ms=10, zorder=6)
    hud = fig.text(0.02, 0.03, "", fontsize=7.5, family="monospace", va="bottom")
    status = fig.text(0.98, 0.04, "", fontsize=10, weight="bold", ha="right", va="bottom")
    centres = [p.mean(axis=0) for p in polys]
    imgs = []
    for f in frames:
        ex, ey, eh = f["ego"]
        c, s = np.cos(-eh), np.sin(-eh)
        rot = np.array([[c, -s], [s, c]])
        tf = lambda pts: (np.asarray(pts) - [ex, ey]) @ rot.T  # noqa: E731
        near = [p for p, m in zip(polys, centres) if np.hypot(m[0] - ex, m[1] - ey) < 160]
        lanes.set_verts([tf(p) for p in near])
        tgt_p.set_visible(f["target"] is not None)
        if f["target"] is not None:
            tx, ty, th = f["target"]
            tgt_p.set_xy(car(*tf([tx, ty]), th - eh))
        box_p.set_visible(f["box"] is not None)
        if f["box"] is not None:
            box_p.set_xy(tf(f["box"]))
        if f["held"] is not None:
            hx, hy = tf(f["held"])
            star.set_data([hx], [hy])
        else:
            star.set_data([], [])
        for i, p in enumerate(other_ps):
            p.set_visible(i < len(f["others"]))
            if i < len(f["others"]):
                ox, oy, oh = f["others"][i]
                p.set_xy(car(*tf([ox, oy]), oh - eh))
        dist = f"{f['dist']:5.1f} m" if f["dist"] is not None else "  -  "
        tv = f"{f['target_speed']:4.1f}" if f["target_speed"] is not None else "  - "
        hud.set_text(f"t={0.1 * f['tick']:4.1f}s  ego {f['speed']:4.1f} m/s  target {tv} m/s\n"
                     f"to live goal {dist}   hold {f['hold']:2d}/20 ticks")
        if f["final"]:
            status.set_text(f["final"].upper().replace("_", " "))
            status.set_color(LABEL_COLOR[f["final"]])
        else:
            status.set_text("driving")
            status.set_color("#555555")
        fig.canvas.draw()
        imgs.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return imgs


LEGEND = "blue = ego (policy)   orange = target   red box = live goal (10 m behind target)   red star = goal the policy sees"


def save_gif(path, imgs, fps=10, hold_s=1.5):
    import imageio.v2 as imageio
    imgs = list(imgs) + [imgs[-1]] * int(fps * hold_s)
    imageio.mimsave(path, imgs, duration=1000 / fps, loop=0)


def record(run, k, mode, spec, set_name="test"):
    policy = load_policy(checkpoints(run)[k])
    frames = []
    row, _ = run_episode(policy_actor(policy, explore=(mode == "stoch")), spec, set_name, frames=frames,
                         reward_variant=reward_of(run))
    return row, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "select"])
    ap.add_argument("--set", choices=list(SETS), default="validation")
    ap.add_argument("--runs", default="")
    ap.add_argument("--ks", default="all")
    ap.add_argument("--modes", default="det,stoch")
    ap.add_argument("--groups-from", default=None)
    ap.add_argument("--tag", default="noise")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "build":
        for s in SETS:
            build(s)
    elif a.cmd == "select":
        cmd_select(a.runs.split(","), a.tag)
    else:
        if a.groups_from:
            with open(a.groups_from) as f:
                tasks = [(r, int(k), m, a.set) for r, k, m in json.load(f)["test_groups"]]
        else:
            tasks = []
            for run in a.runs.split(","):
                ks = sorted(checkpoints(run)) if a.ks == "all" else [int(x) for x in a.ks.split(",")]
                tasks += [(run, k, m, a.set) for k in ks for m in a.modes.split(",")]
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run_group, tasks))
