"""Why do chain handoffs fail? Fresh single-goal episodes started from each previous slot (no chain history),
for the trained policy and for a scripted go-around driver.

    $PY diagnose_sequence.py 50 scripted,mdppo     # -> results/sequence/diagnose_scripted_mdppo.json
    $PY diagnose_sequence.py 50 mdppo:stoch        # sampled actions
"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

DW = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DW)
OUT = os.path.join(DW, "results", "sequence")
# previous slot -> (ego minus car along the road, lane index; the car is in lane 1)
STARTS = dict(FRONT=(20.0, 1), BACK=(-15.0, 1), LEFT=(0.0, 0), RIGHT=(0.0, 2),
              train_mid=(-35.0, 1), train_left=(-35.0, 0), train_right=(-35.0, 2))
GOALS = ("FRONT", "BACK", "LEFT", "RIGHT")


def place(env, start):
    import stage_env as se
    lead, lane = STARTS[start]
    t = env.target()
    road = t.lane_index[:2]
    car_lane = env.current_map.road_network.get_lane((*road, 1))
    s_car = car_lane.local_coordinates(t.position)[0]
    ln = env.current_map.road_network.get_lane((*road, lane))
    s = s_car + lead
    # the road is straight, so positions before / past this segment extrapolate onto its neighbours
    env.agent.set_position(ln.position(s, 0.0))
    env.agent.set_heading_theta(ln.heading_theta_at(s))
    se.hold_speed(env.agent, t.speed)
    env.agent.last_position = env.agent.position
    env._init_dw()
    env.dw.update(hw_prev=env._highway_potentials(), hw_side=False)
    o = env.observations[next(iter(env.agents))]
    o.reset(env, env.agent)
    return o.observe(env.agent)


def relative(env):
    """(ego - car along the road, ego lateral offset from the car's lane centre (+ = lane 2 side), ego - car speed)."""
    st = env.shared_state(env.agent)
    return float(st.lead), float(st.ego.y - st.anchor_lane * st.lane_width), float(env.agent.speed - env.target().speed)


class Scripted:
    """Goes around the car: clear it in one lane, cross at a safe distance, then close in. Not a trained policy."""

    def __init__(self, start, goal):
        s_lead, s_lane = STARTS[start]
        offset = {-1: -4.0, 0: 0.0, 1: 4.0}
        y0 = offset[s_lane - 1]
        gy = dict(FRONT=0.0, BACK=0.0, LEFT=-4.0, RIGHT=4.0)[goal]
        gl = dict(FRONT=20.0, BACK=-15.0, LEFT=0.0, RIGHT=0.0)[goal]
        side = 4.0 if gy >= 0 else -4.0
        if {start, goal} == {"LEFT", "RIGHT"}:        # drop behind, cross, come back up
            self.plan = [(-14.0, y0), (-14.0, gy), (gl, gy)]
        elif start == "FRONT" and goal == "BACK":     # step aside, let the car pass, merge behind
            self.plan = [(20.0, side), (-15.0, side), (gl, gy)]
        elif start == "FRONT":                        # move across while still well ahead, then fall back
            self.plan = [(20.0, gy), (gl, gy)]
        elif goal == "FRONT" and y0 == 0.0:           # from behind: pass in a side lane
            self.plan = [(-15.0, 4.0), (18.0, 4.0), (gl, gy)]
        elif goal == "FRONT":
            self.plan = [(18.0, y0), (gl, gy)]
        elif start == "BACK":
            self.plan = [(-15.0, gy), (gl, gy)]
        else:                                          # beside -> behind
            self.plan = [(-15.0, y0), (gl, gy)]
        self.i = 0

    def __call__(self, env):
        from metadrive.utils.math import wrap_to_pi
        lead, across, dv = relative(env)
        want_lead, want_y = self.plan[self.i]
        if self.i < len(self.plan) - 1 and abs(lead - want_lead) < 3.0 and abs(across - want_y) < 0.8:
            self.i += 1
            want_lead, want_y = self.plan[self.i]
        t, ego = env.target(), env.agent
        lane = env.current_map.road_network.get_lane((*t.lane_index[:2], 1))
        s = lane.local_coordinates(ego.position)[0]
        aim = np.asarray(lane.position(s + 14.0, want_y)) - np.asarray(ego.position)
        steer = np.clip(3.0 * wrap_to_pi(np.arctan2(aim[1], aim[0]) - ego.heading_theta), -1, 1)
        want_v = t.speed + np.clip(0.4 * (want_lead - lead), -4.0, 5.0)
        return [float(steer), float(np.clip(0.5 * (want_v - ego.speed), -1, 1))]


def run(task):
    start, goal, driver, specs = task
    import torch
    torch.set_num_threads(1)
    import evaluate_stage as ev
    from sequence_env import SequenceEnv, sequence_config
    from stage_env import outcome
    import glob
    act = None
    if driver != "scripted":
        arm, _, mode = driver.partition(":")  # "mdppo:stoch" = sampled actions
        run_dir = glob.glob(os.path.join(ev.RUNS, f"HW_*_cap0.5_{arm}_*_s0"))[0]
        act = ev.policy_actor(ev.load_policy(ev.checkpoints(os.path.basename(run_dir))[1500]), explore=mode == "stoch")
    env = SequenceEnv(sequence_config(count_input=False, rebase_origin=True, start_seed=100000, num_scenarios=1,
                                      random_traffic=False))
    rows = []
    try:
        for spec in specs:
            torch.manual_seed(spec["episode"])
            spec = dict(spec, goal_type=goal, goals=[goal] * 6)
            obs, _ = env.reset_to_spec(spec)
            if not start.startswith("train"):
                obs = place(env, start)
            else:  # the training start: 35 m behind, in the given lane, at 20 m/s
                lead, lane = STARTS[start]
                ln = env.current_map.road_network.get_lane((">", ">>", lane))
                env.agent.set_position(ln.position(5.0, 0.0))
                import stage_env as se
                se.hold_speed(env.agent, 20.0)
                env.agent.last_position = env.agent.position
                env._init_dw()
                env.dw.update(hw_prev=env._highway_potentials(), hw_side=False)
                o = env.observations[next(iter(env.agents))]
                o.reset(env, env.agent)
                obs = o.observe(env.agent)
            script = Scripted(start, goal) if driver == "scripted" else None
            path = [relative(env)]
            term = trunc = False
            info = {}
            while not (term or trunc):
                action = script(env) if script else act(obs)[0]
                obs, _, term, trunc, info = env.step(action)
                if info.get("completed_goal"):
                    break
                path.append(relative(env) if env.shared_state(env.agent) is not None else path[-1])
            end = "success" if info.get("completed_goal") else outcome(info)
            p = np.array(path)
            rows.append(dict(end=end, seconds=len(p) / 10, final=[round(float(x), 2) for x in p[-1]],
                             min_dv=float(p[:, 2].min()), max_side=float(np.abs(p[:, 1]).max()),
                             # lead when the ego first came within 2.2 m laterally of the car's lane centre
                             first_in_car_lane=next((round(float(a), 1) for a, y, _ in p if abs(y) < 2.2), None),
                             path=[[round(float(x), 1) for x in q] for q in p[::5]]))
    finally:
        env.close()
    return (start, goal, driver), rows


if __name__ == "__main__":
    specs = json.load(open(os.path.join(DW, "results/sequence/episodes.json")))[: int(sys.argv[1])]
    drivers = sys.argv[2].split(",")
    pairs = [(p, g) for p in ("FRONT", "BACK", "LEFT", "RIGHT") for g in GOALS if p != g]
    pairs += [(p, g) for p in ("train_mid", "train_left", "train_right") for g in GOALS]
    tasks = []
    for d in drivers:
        tasks += [(p, g, d, specs) for p, g in pairs if not (d == "scripted" and p.startswith("train"))]
    with get_context("spawn").Pool(4, maxtasksperchild=1) as pool:
        results = dict(pool.map(run, tasks, chunksize=1))
    with open(os.path.join(OUT, f"diagnose_{'_'.join(drivers).replace(':', '-')}.json"), "w") as f:
        json.dump({"|".join(k): v for k, v in results.items()}, f)
    for k, rows in results.items():
        n = len(rows)
        ends = {e: sum(r["end"] == e for r in rows) for e in ("success", "crash_vehicle", "off_road", "timeout")}
        print(f"{k[2]:8s} {k[0]:11s}->{k[1]:5s} n={n} {ends}", flush=True)
