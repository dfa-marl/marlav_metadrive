"""The HighwayEnv project's policy observation, rebuilt from MetaDrive state.

Reference: mgvillafane/Marlav_HighwayEnv @ 4d3dc1757ea8 (baseline_waypoint/environment.py,
baseline_dynamic_waypoint/environment.py + maneuver_guidance.py, task_wrapper/task_distribution.py + mixed_goals.py)
and highway-env 1.12.1 Road.close_objects_to.

Raw observation: one flat float32 vector of 81 values in the order of LAYOUT (the reference's alphabetical Dict keys).
active_task_token holds an integer value; shared_model.SharedEmbedFC replaces it by an 8-dim embedding (88 features).

encode(State) is pure (no simulator) and is what the differential test compares with the reference code.
extract_state(env) fills State from MetaDrive in the route frame of route_frame.py.

Adaptations to MetaDrive (also listed in SHARED_TASKS.md):
  requested lane   HighwayEnv: the lane commanded by its discrete LANE_LEFT/RIGHT actions. MetaDrive's continuous
                   control has no commanded lane, so requested lane := ego's current lane (feature 2 is always 0 and
                   feature 3 is the offset to the ego's own lane centre).
  task_budget      single goal: [0, remaining fraction of horizon * dt]; terminal success [1, 0].
  lane width       physical metres (3.5 m here) with the reference's fixed normalisers (/4, /8, /12).
  off-route cars   a vehicle with no route coordinates is placed in the road-tangent frame at the ego (exact on
                   straight roads).
  invalid state    if ego, target or goal has no route coordinates (or the goal is invalid), every geometric field
                   is zero; task context (token, slot, progress, route, budget, hold) is still reported.
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np

SCHEMA_VERSION = "shared81-v1"
LAYOUT = (("achieved_goal", 2), ("active_task_token", 1), ("anchor", 4), ("desired_goal", 2), ("goal_delta", 2),
          ("hold_progress", 1), ("navigation", 16), ("passing_route", 2), ("slot", 5), ("slot_error", 3),
          ("task_budget", 2), ("task_progress", 6), ("vehicles", 35))
SLICES, _i = {}, 0
for _k, _n in LAYOUT:
    SLICES[_k] = slice(_i, _i + _n)
    _i += _n
RAW_DIM = _i
TOKEN_INDEX = SLICES["active_task_token"].start
TOKENS = ("DONE", "FRONT", "BACK", "LEFT", "RIGHT", "PASS_LEFT", "PASS_RIGHT", "STATIC")
EMBED_DIM = 8
FEATURE_DIM = RAW_DIM - 1 + EMBED_DIM
SLOT_ORDER = ("FRONT", "BACK", "LEFT", "RIGHT", "STATIC")
PROGRESS_ORDER = ("BACK", "SIDE", "PASS", "FRONT", "DONE", "STATIC")
NAVIGATION_FEATURES = (
    "anchor_lane_minus_ego_lane", "goal_lane_minus_ego_lane", "requested_lane_minus_ego_lane",
    "requested_lane_lateral_error", "anchor_gap", "anchor_minus_ego_speed", "slot_longitudinal_error",
    "navigation_lateral_error", "preferred_minus_ego_speed", "preferred_speed", "front_merge_fraction",
    "front_pass_fraction", "front_merge_clearance", "left_lane_available", "right_lane_available", "collision_risk")

POSITION_SCALE = np.array([200.0, 12.0])
VEHICLE_SCALE = np.array([200.0, 12.0, 30.0, 10.0])  # x, y, vx, vy
SLOT_ERROR_SCALE = np.array([10.0, 4.0, 10.0])
LANE_COUNT_SCALE = 2.0                               # (lanes - 1) of the reference road
LANE_WIDTH_SCALE, LONG_SCALE, LAT_SCALE, SPEED_SCALE = 4.0, 60.0, 8.0, 10.0
SPEED_RANGE = (5.0, 25.0)                            # reference ego target speeds
SPEED_GAIN, MAX_REL_SPEED, TTC_HORIZON = 0.25, 5.0, 5.0
MERGE_LEAD = (10.0, 20.0)
PASS_MARGIN = 10.0
MAX_OTHERS, PERCEPTION_M = 6, 200.0


@dataclass
class Car:
    s: float      # route distance on the datum lane
    y: float      # lateral, + right, 0 = centre of lane 0
    vx: float     # along the road
    vy: float     # to the right
    speed: float = 0.0
    length: float = 4.515
    width: float = 1.852


@dataclass
class State:
    ego: Car
    anchor: Car
    goal_s: float
    goal_y: float
    ego_lane: int
    anchor_lane: int
    goal_lane: int
    requested_lane: int
    lanes: int
    lane_width: float
    lead: float                # ego minus anchor along the anchor's lane
    slot_long: float           # goal minus ego along the goal lane
    origin_s: float            # ego datum s at reset
    others: List[Car] = field(default_factory=list)  # every other vehicle, the anchor included


@dataclass
class TaskContext:
    goal: str                  # FRONT | BACK | LEFT | RIGHT
    done: bool                 # terminal success
    hold_progress: float
    time_remaining: float      # fraction of the episode deadline (goal chains: of the current goal's deadline)
    completed: float = 0.0     # goal chains: fraction of the episode's goals already completed


def guidance(st: State, goal: str):
    """(navigation lateral error m, FRONT merge fraction, preferred ego speed m/s), unclipped reference values."""
    ego, anchor = st.ego, st.anchor
    lat_error = st.goal_y - ego.y
    lead = st.lead
    merge = 1.0
    nav_lat = lat_error
    front = goal == "FRONT"
    if front:
        # nearest legal lane beside the anchor; a tie goes to the left lane (listed first), as in the reference
        beside = [k for k in (st.anchor_lane - 1, st.anchor_lane + 1) if 0 <= k < st.lanes]
        passing = min((k * st.lane_width - ego.y for k in beside), key=abs) if beside else lat_error
        low, high = MERGE_LEAD
        merge = float(np.clip((lead - low) / (high - low), 0.0, 1.0))
        nav_lat = (1 - merge) * passing + merge * lat_error
    preferred = float(np.clip(anchor.speed + np.clip(SPEED_GAIN * st.slot_long, -MAX_REL_SPEED, MAX_REL_SPEED),
                              *SPEED_RANGE))
    return nav_lat, merge, preferred


def route_cost(st: State, goal: str) -> float:
    """Reference route cost (maneuver profiles): |e_s| + 2 |n_y| + |preferred speed - ego speed|."""
    nav_lat, _, preferred = guidance(st, goal)
    return float(abs(st.slot_long) + 2.0 * abs(nav_lat) + abs(preferred - st.ego.speed))


def navigation_features(st: State, goal: str) -> np.ndarray:
    ego, anchor = st.ego, st.anchor
    lead, front = st.lead, goal == "FRONT"
    nav_lat, merge, preferred = guidance(st, goal)
    closing, gap = ego.speed - anchor.speed, -lead
    risk = 0.0
    across = ego.y - st.anchor_lane * st.lane_width  # ego offset from the anchor LANE centre, as in the reference
    if gap > 0 and closing > 0 and abs(across) < (ego.width + anchor.width) / 2:
        bumper = max(0.0, gap - (ego.length + anchor.length) / 2)
        risk = float(np.clip(1 - (bumper / closing) / TTC_HORIZON, 0.0, 1.0))
    return np.clip(np.array([
        (st.anchor_lane - st.ego_lane) / LANE_COUNT_SCALE,
        (st.goal_lane - st.ego_lane) / LANE_COUNT_SCALE,
        (st.requested_lane - st.ego_lane) / LANE_COUNT_SCALE,
        (st.requested_lane * st.lane_width - ego.y) / LANE_WIDTH_SCALE,
        -lead / LONG_SCALE,
        (anchor.speed - ego.speed) / SPEED_SCALE,
        st.slot_long / LONG_SCALE,
        nav_lat / LAT_SCALE,
        (preferred - ego.speed) / SPEED_SCALE,
        preferred / SPEED_RANGE[1],
        merge if front else 0.0,
        1 - merge if front else 0.0,
        (lead - PASS_MARGIN) / LONG_SCALE if front else 0.0,
        float(st.ego_lane > 0), float(st.ego_lane < st.lanes - 1), risk,
    ], dtype=np.float32), -1, 1)


def vehicle_rows(st: State) -> np.ndarray:
    """7 x 5 [presence, x, y, vx, vy]. Row 0 = ego (x = progress since reset, others absolute). Rows 1-6 relative to
    the ego: vehicles within 200 m (Euclidean), nearest by |longitudinal distance| first (highway-env's order)."""
    ego = st.ego
    rows = np.zeros((1 + MAX_OTHERS, 5), dtype=np.float64)
    rows[0] = [1.0, *np.clip(np.array([ego.s - st.origin_s, ego.y, ego.vx, ego.vy]) / VEHICLE_SCALE, -1, 1)]
    near = [c for c in st.others if np.hypot(c.s - ego.s, c.y - ego.y) < PERCEPTION_M]
    # secondary keys make ties independent of MetaDrive's (random) object ids
    near.sort(key=lambda c: (abs(c.s - ego.s), abs(c.y - ego.y), c.s, c.y))
    for i, c in enumerate(near[:MAX_OTHERS], start=1):
        rel = np.array([c.s - ego.s, c.y - ego.y, c.vx - ego.vx, c.vy - ego.vy]) / VEHICLE_SCALE
        rows[i] = [1.0, *np.clip(rel, -1, 1)]
    return rows.astype(np.float32)


def task_fields(task: TaskContext) -> dict:
    goal = task.goal
    token = "DONE" if task.done else goal
    category = "DONE" if task.done else "SIDE" if goal in ("LEFT", "RIGHT") else goal
    return dict(
        active_task_token=[TOKENS.index(token)],
        hold_progress=[min(1.0, max(0.0, task.hold_progress))],
        passing_route=[float(not task.done and goal == "LEFT"), float(not task.done and goal == "RIGHT")],
        slot=[float(s == goal) for s in SLOT_ORDER],  # keeps the last goal's geometry after success
        task_budget=[1.0, 0.0] if task.done else [float(task.completed), float(np.clip(task.time_remaining, 0.0, 1.0))],
        task_progress=[float(c == category) for c in PROGRESS_ORDER],
    )


def encode(st, task: TaskContext, mask_navigation=False) -> np.ndarray:
    """Flat 81-value raw observation. st=None is the invalid-state placeholder (geometry all zero)."""
    out = np.zeros(RAW_DIM, dtype=np.float32)
    for key, value in task_fields(task).items():
        out[SLICES[key]] = value
    if st is None:
        return out
    ego, anchor = st.ego, st.anchor
    achieved = np.array([ego.s - st.origin_s, ego.y]) / POSITION_SCALE
    desired = np.array([st.goal_s - st.origin_s, st.goal_y]) / POSITION_SCALE
    out[SLICES["achieved_goal"]] = achieved
    out[SLICES["desired_goal"]] = desired
    out[SLICES["goal_delta"]] = desired.astype(np.float32) - achieved.astype(np.float32)
    out[SLICES["anchor"]] = np.clip(np.array([anchor.s - ego.s, anchor.y - ego.y, anchor.vx - ego.vx,
                                              anchor.vy - ego.vy]) / VEHICLE_SCALE, -1, 1)
    out[SLICES["slot_error"]] = np.clip(np.array([st.slot_long, st.goal_y - ego.y,
                                                  anchor.speed - ego.speed]) / SLOT_ERROR_SCALE, -1, 1)
    if not mask_navigation:
        out[SLICES["navigation"]] = navigation_features(st, task.goal)
    out[SLICES["vehicles"]] = vehicle_rows(st).reshape(-1)
    return out


def split(raw) -> dict:
    return {k: np.asarray(raw)[..., s] for k, s in SLICES.items()}


def space_bounds():
    low, high = np.full(RAW_DIM, -1.0, np.float32), np.full(RAW_DIM, 1.0, np.float32)
    for k in ("achieved_goal", "desired_goal", "goal_delta"):
        low[SLICES[k]], high[SLICES[k]] = -np.inf, np.inf
    for k in ("hold_progress", "passing_route", "slot", "task_budget", "task_progress"):
        low[SLICES[k]] = 0.0
    low[SLICES["active_task_token"]], high[SLICES["active_task_token"]] = 0.0, len(TOKENS) - 1
    low[SLICES["vehicles"]][::5] = 0.0  # presence column (basic slice, so this writes into `low`)
    return low, high


# ---------------------------------------------------------------------------- MetaDrive side
def extract_state(frame, ego, target, waypoint, origin_s, others):
    """State for the current simulator instant, or None if ego, target or goal has no route coordinates."""
    from route_frame import road_velocity
    if frame is None or target is None or waypoint is None or not waypoint.valid or origin_s is None:
        return None
    pe = frame.locate(ego.position, ego.lane_index)
    pa = frame.locate(target.position, target.lane_index)
    pg = frame.locate(waypoint.position, waypoint.lane_index)
    goal_s_lane = frame.s_of_lane_point(waypoint.lane_index, waypoint.longitudinal)
    if pe is None or pa is None or pg is None or goal_s_lane is None:
        return None

    def car(v, p):
        vx, vy = road_velocity(v.velocity, p.heading)
        return Car(p.s, p.y, vx, vy, float(v.speed), float(v.LENGTH), float(v.WIDTH))

    ego_car = car(ego, pe)
    goal_lane = int(waypoint.lane_index[2])
    try:
        lead = frame.s_on_lane(pe, ego.position, pa.lane) - frame.s_on_lane(pa, target.position, pa.lane)
        slot_long = goal_s_lane - frame.s_on_lane(pe, ego.position, goal_lane)
    except ValueError:
        return None
    cars = []
    for v in others:
        p = frame.locate(v.position, v.lane_index)
        if p is not None:
            cars.append(car(v, p))
        else:  # no route coordinates: road-tangent frame at the ego
            d = np.asarray(v.position, dtype=float) - np.asarray(ego.position, dtype=float)
            ds, dy = road_velocity(d, pe.heading)  # same rotation as for a velocity
            vx, vy = road_velocity(v.velocity, pe.heading)
            cars.append(Car(pe.s + ds, pe.y + dy, vx, vy, float(v.speed), float(v.LENGTH), float(v.WIDTH)))
    return State(ego=ego_car, anchor=car(target, pa), goal_s=pg.s, goal_y=pg.y, ego_lane=pe.lane,
                 anchor_lane=pa.lane, goal_lane=goal_lane, requested_lane=pe.lane, lanes=pa.lanes,
                 lane_width=pa.width, lead=lead, slot_long=slot_long, origin_s=origin_s, others=cars)
