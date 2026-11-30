"""Task 4 demo: a goal 10 m behind a moving target vehicle, updated every 10 ticks, reached by a scripted ego.

Scenarios (all deterministic; MetaDriveEnv, map "SCS" seed 0, no background traffic, ego driven via env.step()):
  success_lane_change   target starts 60 m into the third road, changes lane, then crosses a road boundary into
                        the curve (waypoint walked back onto the previous road for ~10 m); ego reaches the goal
  target_disappears     target starts near the end of the map, the slow ego cannot catch up, MetaDrive removes the
                        target when it leaves the last road -> goal invalid (target_missing) -> episode ends
  no_point_behind       target spawned 6 m into the first road of the map: there is no lane 10 m behind it
                        -> goal invalid (no_same_lane_point_behind) at the first update -> episode ends

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/dynamic_waypoint/run_demo.py --probe        # print the map's roads
    $PY week_2026-11-15/dynamic_waypoint/run_demo.py                # all scenarios -> results/, media/
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dynamic_waypoint import (GOAL_HALF_LENGTH, OFFSET_M, UPDATE_EVERY, DynamicGoal, ScriptedTargetPolicy,  # noqa: E402
                              WaypointPursuitController, as_dicts, waypoint_behind)

RESULTS, MEDIA = os.path.join(HERE, "results"), os.path.join(HERE, "media")
MAP = "SCS"

SCENARIOS = {
    "success_lane_change": dict(target_road=2, target_long=60.0, target_lane=1, target_speed_kmh=20.0,
                                change_at_tick=25, change_to=2, ego_lane=1, ego_long=5.0, ego_vmax=12.0, horizon=400),
    "target_disappears": dict(target_road=-1, target_long_from_end=30.0, target_lane=0, target_speed_kmh=30.0,
                              change_at_tick=None, change_to=None, ego_lane=0, ego_long=5.0, ego_vmax=6.0, horizon=400, view="target"),
    "no_point_behind": dict(target_road=0, target_long=6.0, target_lane=2, target_speed_kmh=20.0,
                            change_at_tick=None, change_to=None, ego_lane=0, ego_long=5.0, ego_vmax=12.0, horizon=100),
}


def make_env(ego_lane, ego_long, horizon):
    from metadrive.envs.metadrive_env import MetaDriveEnv
    agent = dict(MetaDriveEnv.default_config()["agent_configs"]["default_agent"])  # agent_configs replaces, not merges
    agent.update(spawn_lane_index=(">", ">>", ego_lane), spawn_longitude=ego_long)
    return MetaDriveEnv(dict(map=MAP, num_scenarios=1, start_seed=0, traffic_density=0.0, random_spawn_lane_index=False,
                             horizon=horizon, log_level=50, agent_configs={"default_agent": agent}))


def route_roads(env):
    cps = list(env.agent.navigation.checkpoints)
    return list(zip(cps[:-1], cps[1:]))


def spawn_target(env, cfg):
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle
    rn = env.current_map.road_network
    roads = route_roads(env)
    road = roads[cfg["target_road"]]
    lane = rn.graph[road[0]][road[1]][cfg["target_lane"]]
    long = cfg["target_long"] if "target_long" in cfg else lane.length - cfg["target_long_from_end"]
    tm = env.engine.traffic_manager  # owned by MetaDrive's traffic manager: actuated, stepped and removed like traffic
    v = tm.spawn_object(DefaultVehicle, vehicle_config=dict(spawn_lane_index=(road[0], road[1], cfg["target_lane"]),
                                                           spawn_longitude=float(long), destination=roads[-1][1]))
    tm.add_policy(v.id, ScriptedTargetPolicy, v, 0, lane_idx=cfg["target_lane"], target_speed_kmh=cfg["target_speed_kmh"],
                  change_at_tick=cfg["change_at_tick"], change_to=cfg["change_to"])
    tm._traffic_vehicles.append(v)
    return v


def lane_polys(env):
    polys = []
    graph = env.current_map.road_network.graph
    for s in graph:
        for e in graph[s]:
            for lane in graph[s][e]:
                ss = np.linspace(0, lane.length, 25)
                left = [lane.position(x, -lane.width / 2) for x in ss]
                right = [lane.position(x, lane.width / 2) for x in ss[::-1]]
                polys.append(np.array(left + right))
    return polys


def goal_box(lane, long, half=GOAL_HALF_LENGTH):
    return np.array([lane.position(long + a, b) for a, b in
                     ((-half, -lane.width / 2), (half, -lane.width / 2), (half, lane.width / 2), (-half, lane.width / 2))])


def run(name, cfg):
    env = make_env(cfg["ego_lane"], cfg["ego_long"], cfg["horizon"])
    frames = []
    try:
        env.reset()
        target = spawn_target(env, cfg)
        goal = DynamicGoal(env.engine, target.id)
        ctrl = WaypointPursuitController(v_max=cfg["ego_vmax"])
        rn = env.current_map.road_network
        polys = lane_polys(env)
        status, info = "running", {}
        while True:
            t = env.engine.get_objects().get(goal.target_id)
            frame = dict(tick=goal.tick, ego=(*env.agent.position, env.agent.heading_theta),
                         target=(*t.position, t.heading_theta) if t is not None else None)
            valid, success = goal.step(env.agent)  # update (every 10 ticks) + REACH check on the current state
            g = goal.goal
            frame.update(goal_valid=valid, success=success, reason=g.reason, waypoint=g.position,
                         box=goal_box(rn.get_lane(g.lane_index), g.longitudinal) if valid else None,
                         updated=goal.log[-1].updated, target_lane=goal.log[-1].target_lane,
                         dist=goal.log[-1].ego_distance, speed=float(env.agent.speed))
            frames.append(frame)
            if success:
                status = "SUCCESS (REACH)"
                break
            if not valid:
                status = f"GOAL_INVALID: {g.reason} -> episode ended"
                break
            action, gap = ctrl.act(env.agent, goal, cfg["target_speed_kmh"] / 3.6)
            _, _, term, trunc, info = env.step(action)
            assert info["policy"] == "EnvInputPolicy"
            if term or trunc:
                status = "TIMEOUT" if info.get("max_step") else ("COLLISION" if info.get("crash") else "ENV_TERMINATED")
                break
        log = as_dicts(goal.log)
        pol = env.engine.get_policy(goal.target_id) if goal.target() is not None else None
        summary = dict(scenario=name, config=cfg, map=MAP, offset_m=OFFSET_M, update_every_ticks=UPDATE_EVERY,
                       goal_half_length_m=GOAL_HALF_LENGTH, target_id=goal.target_id, status=status,
                       ticks=goal.tick, waypoint_updates=goal.updates, success=goal.success,
                       success_tick=next((r["tick"] for r in log if r["success"]), None),
                       final_goal_reason=goal.goal.reason,
                       target_lanes_seen=sorted({r["target_lane"] for r in log if r["target_lane"]}),
                       waypoint_lanes_seen=sorted({r["waypoint_lane"] for r in log if r["waypoint_lane"]}),
                       max_roads_walked_back=max(r["roads_walked_back"] for r in log),
                       max_naive_xy_error_m=max([r["naive_xy_waypoint_error_m"] or 0 for r in log]),
                       target_changed_lane_at_tick=getattr(pol, "changed_lane_at", None))
        summary["checks"] = verify(log, env)
        return summary, log, frames, polys
    finally:
        env.close()


def verify(log, env):
    """Independent checks of the logged waypoints (no use of waypoint_behind's internals)."""
    upd = [r for r in log if r["updated"] and r["goal_valid"]]
    held = all(log[i]["waypoint_x"] == log[i - 1]["waypoint_x"] for i in range(1, len(log))
               if not log[i]["updated"] and log[i]["goal_valid"])
    same_idx = all(r["waypoint_lane"].split("|")[2] == r["target_lane"].split("|")[2] for r in upd)
    moved = [np.hypot(b["waypoint_x"] - a["waypoint_x"], b["waypoint_y"] - a["waypoint_y"]) for a, b in zip(upd, upd[1:])]
    return dict(valid_updates=len(upd), waypoint_held_constant_between_updates=bool(held),
                waypoint_lane_index_equals_target_lane_index=bool(same_idx),
                update_ticks_multiple_of_10=bool(all(r["tick"] % UPDATE_EVERY == 0 for r in log if r["updated"])),
                waypoint_moved_between_updates_m=[round(float(m), 2) for m in moved])


def along_lane_check():
    """Unit check of waypoint_behind on the demo map: arc length between target and waypoint is exactly 10 m along
    the same lane index, on a straight, across a road boundary, and on the curve; and the naive global-xy answer
    differs on the curve."""
    env = make_env(1, 5.0, 10)
    try:
        env.reset()
        rn = env.current_map.road_network
        rows = []
        for (s, e) in route_roads(env):
            for idx, lane in enumerate(rn.graph[s][e]):
                for long in (3.0, 12.0, lane.length / 2, lane.length - 1.0):
                    w = waypoint_behind(rn, lane, long)
                    if not w.valid:
                        rows.append(dict(road=f"{s}->{e}", lane=idx, long=round(long, 2), valid=False, reason=w.reason))
                        continue
                    # arc length from the waypoint forward to the target along the chain of lanes
                    arc, cur, sw = 0.0, rn.get_lane(w.lane_index), w.longitudinal
                    while cur.index != lane.index:
                        arc += cur.length - sw
                        nxt = [l for l in rn.graph[cur.index[1]].values()][0][idx] if cur.index[1] in rn.graph else None
                        cur, sw = nxt, 0.0
                    arc += long - sw
                    lat = rn.get_lane(w.lane_index).local_coordinates(w.position)[1]
                    p, h = lane.position(long, 0), lane.heading_theta_at(long)
                    naive = np.asarray(p) - OFFSET_M * np.array([np.cos(h), np.sin(h)])
                    rows.append(dict(road=f"{s}->{e}", lane=idx, long=round(long, 2), valid=True,
                                     arc_length_m=round(arc, 6), lateral_offset_m=round(float(lat), 6),
                                     roads_walked_back=w.roads_walked_back, curved=type(lane).__name__,
                                     naive_xy_error_m=round(float(np.linalg.norm(naive - np.asarray(w.position))), 3)))
        return rows
    finally:
        env.close()


def render(name, summary, frames, polys, out, fps=10, every=1):
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    # framing: ego + target, or (if they are far apart) the target and its waypoints only
    tx = [f["target"][0] for f in frames if f["target"]] + [f["waypoint"][0] for f in frames if f["goal_valid"]]
    ty = [f["target"][1] for f in frames if f["target"]] + [f["waypoint"][1] for f in frames if f["goal_valid"]]
    if summary["config"].get("view") == "target" and tx:
        xs, ys = tx, ty
    else:
        xs, ys = [f["ego"][0] for f in frames] + tx, [f["ego"][1] for f in frames] + ty
    fig = plt.figure(figsize=(9, 6), dpi=80)
    ax = fig.add_axes([0.08, 0.25, 0.88, 0.67])
    for p in polys:
        ax.add_patch(Polygon(p, closed=True, fc="#dcdcdc", ec="#b5b5b5", lw=0.5, zorder=0))
    pad = 25
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad * 0.6, max(ys) + pad * 0.6)
    ax.set_aspect("equal")
    ax.set_title(f"Dynamic waypoint: {OFFSET_M:.0f} m behind target, updated every {UPDATE_EVERY} ticks  [{name}]", fontsize=10)

    def car(x, y, h, L=4.5, W=1.9):
        c, s = np.cos(h), np.sin(h)
        pts = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
        return pts @ np.array([[c, s], [-s, c]]) + [x, y]

    ego_p = Polygon(car(*frames[0]["ego"]), fc="#1f77b4", ec="k", zorder=4)
    tgt_p = Polygon(car(*frames[0]["target"]) if frames[0]["target"] else np.zeros((4, 2)), fc="#ff7f0e", ec="k", zorder=4)
    box_p = Polygon(np.zeros((4, 2)), fc="#d62728", alpha=0.25, ec="#d62728", lw=1.5, ls="--", zorder=2)
    for p in (ego_p, tgt_p, box_p):
        ax.add_patch(p)
    star, = ax.plot([], [], marker="*", color="#d62728", ms=14, zorder=5)
    hist, = ax.plot([], [], "o", color="#d62728", ms=3, alpha=0.5, zorder=3)
    tgt_label = ax.text(0, 0, "", fontsize=8, color="#b35900", zorder=6)
    hud = fig.text(0.02, 0.02, "", va="bottom", family="monospace", fontsize=8.5,
                  bbox=dict(fc="white", alpha=0.9, ec="#999999"))
    fig.text(0.98, 0.02, "blue: ego (scripted controller)\norange: target vehicle\nred star + box: current goal region\n"
             "red dots: earlier waypoints", ha="right", va="bottom", fontsize=7.5,
            bbox=dict(fc="white", alpha=0.8, ec="#cccccc"))
    trail, = ax.plot([], [], color="#1f77b4", lw=1, zorder=3)
    imgs, past = [], []
    for i, f in enumerate(frames[::every] + ([frames[-1]] if (len(frames) - 1) % every else [])):
        ego_p.set_xy(car(*f["ego"]))
        trail.set_data([g["ego"][0] for g in frames[:frames.index(f) + 1]], [g["ego"][1] for g in frames[:frames.index(f) + 1]])
        if f["target"]:
            tgt_p.set_xy(car(*f["target"]))
            tgt_p.set_visible(True)
            tgt_label.set_position((f["target"][0] + 2.5, f["target"][1] + 2.5))
            tgt_label.set_text(f"target {summary['target_id'][:6]}")
        else:
            tgt_p.set_visible(False)
            tgt_label.set_text("target removed")
        if f["goal_valid"]:
            if f["updated"]:
                past.append(f["waypoint"])
            star.set_data([f["waypoint"][0]], [f["waypoint"][1]])
            box_p.set_xy(f["box"])
            box_p.set_visible(True)
        else:
            star.set_data([], [])
            box_p.set_visible(False)
        hist.set_data([p[0] for p in past], [p[1] for p in past])
        last = f is frames[-1]
        state = summary["status"] if last else ("goal valid" if f["goal_valid"] else f"invalid: {f['reason']}")
        hud.set_text(f"tick {f['tick']:3d}  t={0.1 * f['tick']:4.1f}s   waypoint {'UPDATED' if f['updated'] else 'held   '}\n"
                     f"target lane {f['target_lane'] or '-'}\n"
                     f"ego speed {f['speed']:4.1f} m/s   dist to waypoint "
                     f"{'%5.1f m' % f['dist'] if f['dist'] is not None else '  -  '}\n"
                     f"status: {state}")
        hud.get_bbox_patch().set_edgecolor("#2ca02c" if f["success"] else ("#d62728" if last else "#999999"))
        fig.canvas.draw()
        imgs.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    imgs += [imgs[-1]] * (2 * fps)
    imageio.mimsave(out, imgs, duration=1000 / fps, loop=0)
    plt.close(fig)


def write_outputs(results):
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(MEDIA, exist_ok=True)
    with open(os.path.join(RESULTS, "scenario_summary.json"), "w") as f:
        json.dump([r[0] for r in results], f, indent=1, default=str)
    for summary, log, _, _ in results:
        with open(os.path.join(RESULTS, f"log_{summary['scenario']}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
            w.writeheader()
            w.writerows(log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    if args.probe:
        env = make_env(1, 5.0, 10)
        env.reset()
        rn = env.current_map.road_network
        for s, e in route_roads(env):
            print(s, "->", e, [(type(l).__name__, round(l.length, 1)) for l in rn.graph[s][e]])
        env.close()
        sys.exit()
    checks = along_lane_check()
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "waypoint_unit_check.json"), "w") as f:
        json.dump(checks, f, indent=1)
    valid = [c for c in checks if c["valid"]]
    print(f"unit check: {len(valid)} valid points, max |arc - 10| = {max(abs(c['arc_length_m'] - OFFSET_M) for c in valid):.2e} m, "
          f"max |lateral| = {max(abs(c['lateral_offset_m']) for c in valid):.2e} m, "
          f"max naive-xy error = {max(c['naive_xy_error_m'] for c in valid):.2f} m, "
          f"invalid: {sorted({(c['road'], c['long']) for c in checks if not c['valid']})}")
    results = []
    for name in args.scenarios.split(","):
        s, log, frames, polys = run(name, SCENARIOS[name])
        results.append((s, log, frames, polys))
        print(json.dumps({k: v for k, v in s.items() if k != "config"}, default=str))
        if not args.no_gif:
            render(name, s, frames, polys, os.path.join(MEDIA, f"{name}.gif"))
    write_outputs(results)
