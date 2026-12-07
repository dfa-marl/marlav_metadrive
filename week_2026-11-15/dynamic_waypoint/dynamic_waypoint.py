"""Minimal dynamic-waypoint infrastructure for MetaDrive 0.4.3 (Task 4). No learning, no planner.

    target vehicle state  ->  waypoint_behind()  ->  DynamicGoal.goal (updated every UPDATE_EVERY ticks)
                          ->  DynamicGoal.reached(ego)  (REACH: ego enters the goal region once)

Pieces (each usable on its own):
  waypoint_behind(road_network, lane, long, offset)
      The point `offset` metres behind (lane, long), measured ALONG THE LANE CENTRE LINE, walking back onto the
      predecessor road's lane with the same lane index when the current lane is too short. Never adds to global
      x/y. Returns a Waypoint with valid=False and a reason when no same-lane point exists.
  DynamicGoal
      Holds the target's stable id, recomputes the waypoint every UPDATE_EVERY env steps, and checks REACH against
      the current goal region: |longitudinal| <= GOAL_HALF_LENGTH and |lateral| <= lane width / 2 in the
      waypoint lane's own frame. If the target is missing, off any lane, or no same-lane point exists, the goal is
      marked invalid; the documented fallback is to end the episode (status GOAL_INVALID:<reason>).
  ScriptedTargetPolicy
      MetaDrive's IDMPolicy controllers (same PIDs, same IDM speed law) with lane changes disabled, except one
      optional forced change to an adjacent lane at a given tick, so edge cases are reproducible.
  WaypointPursuitController
      A scripted ego controller (not RL): lane-keeping PID on the waypoint's lane index plus a speed law on the
      along-route gap to the waypoint. It produces [steering, throttle] for env.step(), so the ego is still driven
      through EnvInputPolicy exactly like an RL policy would be.

One "tick" is one env.step() = decision_repeat (5) x 0.02 s physics steps = 0.1 s, so the goal moves at 1 Hz.
"""
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from metadrive.policy.idm_policy import IDMPolicy
from metadrive.utils.math import wrap_to_pi

OFFSET_M = 10.0  # waypoint distance behind the target, along the lane
UPDATE_EVERY = 10  # env steps between waypoint updates
GOAL_HALF_LENGTH = 2.5  # goal region: +-2.5 m along the waypoint lane, +- half a lane width across it


@dataclass
class Waypoint:
    valid: bool
    reason: str = "ok"  # ok | target_missing | target_off_lane | no_same_lane_point_behind | see goal_waypoint
    position: Optional[Tuple[float, float]] = None
    lane_index: Optional[Tuple[str, str, int]] = None
    longitudinal: Optional[float] = None  # position along lane_index's centre line
    heading: Optional[float] = None
    roads_walked_back: int = 0  # 0: same road as the target; 1: predecessor road; ...


def predecessor_lane(road_network, lane, prefer_start=None):
    """Lane with the same index on a road that ends where `lane` starts (MetaDrive node graph), or None.

    If several roads lead into this one (e.g. after a junction), `prefer_start` (the target's own previous route
    node) disambiguates; without it the choice is ambiguous and treated as 'no point'."""
    start, _, idx = lane.index
    candidates = []
    for s, ends in road_network.graph.items():
        if start in ends:
            lanes = ends[start]
            if idx < len(lanes):
                candidates.append((s, lanes[idx]))
    if prefer_start is not None:
        candidates = [c for c in candidates if c[0] == prefer_start] or candidates
    if len(candidates) != 1:
        return None
    return candidates[0][1]


def waypoint_behind(road_network, lane, long, offset=OFFSET_M, route: Optional[List[str]] = None) -> Waypoint:
    """Point `offset` m behind longitudinal position `long` on `lane`, along the centre line of the same lane index."""
    remaining, cur, s, walked = float(offset), lane, float(long), 0
    while s - remaining < 0.0:
        remaining -= s
        prefer = None
        if route is not None and cur.index[0] in route:
            i = route.index(cur.index[0])
            prefer = route[i - 1] if i > 0 else None
        prev = predecessor_lane(road_network, cur, prefer)
        if prev is None:
            return Waypoint(False, "no_same_lane_point_behind", lane_index=tuple(lane.index), roads_walked_back=walked)
        cur, s, walked = prev, prev.length, walked + 1
    s_wp = s - remaining
    pos = cur.position(s_wp, 0.0)
    return Waypoint(True, "ok", (float(pos[0]), float(pos[1])), tuple(cur.index), float(s_wp),
                    float(cur.heading_theta_at(s_wp)), walked)


# ---------------------------------------------------------------------- four target-relative goals (opt-in)
# "legacy" geometry is the original task only (BACK, OFFSET_M behind, waypoint_behind, unchanged).
# "shared" geometry is the HighwayEnv project's slot definition (task_wrapper, commit 4d3dc175): FRONT/BACK along the
# target's lane, LEFT/RIGHT level with the target in the physically adjacent lane. MetaDrive lane 0 is the leftmost
# lane and lane-local lateral is positive to the right (checked on straight and curved lanes in tests/test_geometry.py).
GOALS = ("FRONT", "BACK", "LEFT", "RIGHT")
GEOMETRIES = ("legacy", "shared")
SHARED_OFFSETS_M = {"FRONT": 20.0, "BACK": 15.0}
SIDE_STEP = {"LEFT": -1, "RIGHT": +1}
MAX_ROADS_WALKED = 10
LONG_TOL_M = 2.0  # MetaDrive's localisation may report a longitude slightly outside [0, length]
JOIN_TOL_M = 1.0  # max gap between the end of a lane and the start of its successor


def successor_lane(road_network, lane, prefer_end=None):
    """(lane with the same index on a road starting where `lane` ends, "ok") or (None, reason).

    `prefer_end` is the target's next route node. When given, only that road is accepted; without it the successor
    must be unique."""
    _, end, idx = lane.index
    roads = road_network.graph.get(end, {})
    if prefer_end is not None:
        lanes = roads.get(prefer_end)
        if lanes is None or idx >= len(lanes):
            return None, "no_successor_lane_on_route"
        return lanes[idx], "ok"
    candidates = [lanes[idx] for lanes in roads.values() if idx < len(lanes)]
    if not candidates:
        return None, "no_successor_lane"
    if len(candidates) > 1:
        return None, "ambiguous_successor_lane"
    return candidates[0], "ok"


def waypoint_ahead(road_network, lane, long, offset, route: Optional[List[str]] = None) -> Waypoint:
    """Point `offset` m ahead of (lane, long) along the same lane index, walking onto successor roads (of `route`
    while it lasts). roads_walked_back is negative: minus the number of roads walked forward."""
    remaining, cur, s, walked = float(offset), lane, float(long), 0

    def fail(reason):
        return Waypoint(False, reason, lane_index=tuple(lane.index), roads_walked_back=-walked)

    while s + remaining > cur.length:
        if walked >= MAX_ROADS_WALKED:
            return fail("traversal_limit")
        remaining -= cur.length - s
        prefer = None
        if route is not None and cur.index[1] in route:
            i = route.index(cur.index[1])
            prefer = route[i + 1] if i + 1 < len(route) else None
        nxt, reason = successor_lane(road_network, cur, prefer)
        if nxt is None:
            return fail(reason)
        if np.linalg.norm(np.asarray(cur.position(cur.length, 0.0)) - np.asarray(nxt.position(0.0, 0.0))) > JOIN_TOL_M:
            return fail("discontinuous_successor_lane")
        cur, s, walked = nxt, 0.0, walked + 1
    s_wp = s + remaining
    pos = cur.position(s_wp, 0.0)
    return Waypoint(True, "ok", (float(pos[0]), float(pos[1])), tuple(cur.index), float(s_wp),
                    float(cur.heading_theta_at(s_wp)), -walked)


def waypoint_beside(road_network, lane, position, side, route: Optional[List[str]] = None) -> Waypoint:
    """Point on the centre line of the lane physically LEFT / RIGHT of `lane` (same road, same direction), level with
    `position` (the target)."""
    a, b, idx = lane.index
    lanes = road_network.graph[a][b]
    j = idx + SIDE_STEP[side]
    name = side.lower()
    if not 0 <= j < len(lanes):
        return Waypoint(False, f"no_{name}_lane", lane_index=tuple(lane.index))
    other = lanes[j]
    try:
        s = float(other.local_coordinates(position)[0])
        inside = float(np.clip(s, 0.0, other.length))
        across = float(lane.local_coordinates(other.position(inside, 0.0))[1])
    except ValueError:  # CircularLane: longitude undetermined
        return Waypoint(False, "invalid_longitudinal", lane_index=tuple(lane.index))
    if across * SIDE_STEP[side] <= 0:  # lane-local lateral is positive to the right
        return Waypoint(False, f"{name}_lane_geometry_mismatch", lane_index=tuple(lane.index))
    if s < 0.0:
        return waypoint_behind(road_network, other, 0.0, -s, route)
    if s > other.length:
        return waypoint_ahead(road_network, other, other.length, s - other.length, route)
    pos = other.position(s, 0.0)
    return Waypoint(True, "ok", (float(pos[0]), float(pos[1])), tuple(other.index), s,
                    float(other.heading_theta_at(s)), 0)


def goal_waypoint(road_network, lane, position, goal="BACK", route: Optional[List[str]] = None,
                  geometry="legacy") -> Waypoint:
    """The active goal for a target at `position` on `lane`. Never substitutes another goal: an impossible request
    returns valid=False with a reason."""
    if goal not in GOALS or geometry not in GEOMETRIES:
        raise ValueError(f"unknown goal {goal!r} or geometry {geometry!r}")
    long = float(lane.local_coordinates(position)[0])
    if geometry == "legacy":
        if goal != "BACK":
            raise ValueError("legacy geometry defines only the BACK goal")
        return waypoint_behind(road_network, lane, long, OFFSET_M, route)
    if not -LONG_TOL_M <= long <= lane.length + LONG_TOL_M:
        return Waypoint(False, "invalid_longitudinal", lane_index=tuple(lane.index))
    if goal == "BACK":
        return waypoint_behind(road_network, lane, long, SHARED_OFFSETS_M["BACK"], route)
    if goal == "FRONT":
        return waypoint_ahead(road_network, lane, long, SHARED_OFFSETS_M["FRONT"], route)
    return waypoint_beside(road_network, lane, position, goal, route)


@dataclass
class GoalLog:
    tick: int
    updated: bool
    target_id: Optional[str]
    target_present: bool
    target_x: Optional[float]
    target_y: Optional[float]
    target_lane: Optional[str]
    target_long: Optional[float]
    goal_valid: bool
    goal_reason: str
    waypoint_x: Optional[float]
    waypoint_y: Optional[float]
    waypoint_lane: Optional[str]
    waypoint_long: Optional[float]
    roads_walked_back: int
    ego_x: float
    ego_y: float
    ego_speed: float
    ego_goal_long: Optional[float]  # ego position in the waypoint lane's frame (relative to the waypoint)
    ego_goal_lat: Optional[float]
    ego_distance: Optional[float]  # Euclidean ego -> waypoint
    in_goal_region: bool
    success: bool
    naive_xy_waypoint_error_m: Optional[float]  # |lane-frame waypoint - (target xy - 10 m along its heading)|


class DynamicGoal:
    def __init__(self, engine, target_id, offset=OFFSET_M, update_every=UPDATE_EVERY, half_length=GOAL_HALF_LENGTH):
        self.engine, self.target_id = engine, target_id
        self.offset, self.update_every, self.half_length = offset, update_every, half_length
        self.goal: Waypoint = Waypoint(False, "not_computed")
        self.success, self.tick, self.updates, self.log = False, 0, 0, []

    def target(self):
        return self.engine.get_objects().get(self.target_id)  # None once MetaDrive has removed the vehicle

    def compute(self) -> Waypoint:
        v = self.target()
        if v is None:
            return Waypoint(False, "target_missing")
        lane = v.lane  # MetaDrive's own localisation (NodeNetworkNavigation.current_lane)
        if lane is None:
            return Waypoint(False, "target_off_lane")
        long, _ = lane.local_coordinates(v.position)
        return waypoint_behind(self.engine.current_map.road_network, lane, long, self.offset,
                               list(v.navigation.checkpoints) if v.navigation is not None else None)

    def lane(self):
        return self.engine.current_map.road_network.get_lane(self.goal.lane_index) if self.goal.valid else None

    def in_region(self, ego):
        if not self.goal.valid:
            return False, None, None
        lane = self.lane()
        long, lat = lane.local_coordinates(ego.position)
        dl = long - self.goal.longitudinal
        return bool(abs(dl) <= self.half_length and abs(lat) <= lane.width / 2), float(dl), float(lat)

    def step(self, ego):
        """Call once after every env.step(). Returns (goal_valid, success)."""
        updated = self.tick % self.update_every == 0
        if updated:
            self.goal = self.compute()
            self.updates += 1
        elif self.target() is None and self.goal.valid:
            # the waypoint is only refreshed every update_every ticks, but a vanished target invalidates it at once
            self.goal = Waypoint(False, "target_missing")
        inside, dl, dlat = self.in_region(ego)
        self.success = self.success or inside
        v = self.target()
        t_lane = v.lane if v is not None else None
        t_long = float(t_lane.local_coordinates(v.position)[0]) if t_lane is not None else None
        naive = None
        if updated and v is not None and self.goal.valid:  # only on update ticks (otherwise the goal is stale)
            h = v.heading_theta
            naive_pt = np.asarray(v.position) - self.offset * np.array([np.cos(h), np.sin(h)])
            naive = float(np.linalg.norm(naive_pt - np.asarray(self.goal.position)))
        g = self.goal
        self.log.append(GoalLog(
            tick=self.tick, updated=updated, target_id=self.target_id if v is not None else None,
            target_present=v is not None,
            target_x=float(v.position[0]) if v is not None else None, target_y=float(v.position[1]) if v is not None else None,
            target_lane="|".join(map(str, t_lane.index)) if t_lane is not None else None, target_long=t_long,
            goal_valid=g.valid, goal_reason=g.reason,
            waypoint_x=g.position[0] if g.valid else None, waypoint_y=g.position[1] if g.valid else None,
            waypoint_lane="|".join(map(str, g.lane_index)) if g.lane_index else None,
            waypoint_long=g.longitudinal, roads_walked_back=g.roads_walked_back,
            ego_x=float(ego.position[0]), ego_y=float(ego.position[1]), ego_speed=float(ego.speed),
            ego_goal_long=dl, ego_goal_lat=dlat,
            ego_distance=float(np.linalg.norm(np.asarray(ego.position) - np.asarray(g.position))) if g.valid else None,
            in_goal_region=inside, success=self.success, naive_xy_waypoint_error_m=naive))
        self.tick += 1
        return g.valid, self.success


class ScriptedTargetPolicy(IDMPolicy):
    """IDMPolicy's PID steering and IDM speed law on a chosen lane index; one optional forced lane change."""
    def __init__(self, control_object, random_seed, lane_idx=1, target_speed_kmh=20.0, change_at_tick=None,
                 change_to=None):
        super().__init__(control_object, random_seed)
        self.enable_lane_change = False
        self.target_speed, self.lane_idx = target_speed_kmh, lane_idx
        self.change_at_tick, self.change_to, self.ticks = change_at_tick, change_to, 0
        self.changed_lane_at = None

    def act(self, *args, **kwargs):
        if self.change_at_tick is not None and self.ticks == self.change_at_tick:
            self.lane_idx, self.changed_lane_at = self.change_to, self.ticks
        self.ticks += 1
        lanes = self.control_object.navigation.current_ref_lanes
        lane = lanes[min(self.lane_idx, len(lanes) - 1)]
        action = [self.steering_control(lane), self.acceleration(None, 0)]
        self.action_info["action"] = action
        return action


class WaypointPursuitController:
    """Scripted ego controller. Steering: IDMPolicy-style heading + lateral PID on the ego's current road lane with
    the waypoint's lane index. Speed: v_des = clip(target_speed + K_GAP * gap, 0, v_max), gap measured along the
    ego's route; throttle = K_V * (v_des - v)."""
    K_GAP, K_V = 0.6, 0.5

    def __init__(self, v_max=12.0):
        from metadrive.component.vehicle.PID_controller import PIDController as PID  # same class IDMPolicy uses
        self.heading_pid, self.lateral_pid = PID(1.7, 0.01, 3.5), PID(0.3, .002, 0.05)
        self.v_max = v_max
        self.last_lane_idx = None

    @staticmethod
    def route_s(nav, lane_index, long):
        """Distance along the ego's route (sum of lane-0 lengths of earlier route roads + long)."""
        cps = list(nav.checkpoints)
        rn = nav.map.road_network
        s = 0.0
        for a, b in zip(cps[:-1], cps[1:]):
            if (a, b) == tuple(lane_index[:2]):
                return s + long
            s += rn.graph[a][b][0].length
        return None

    def act(self, ego, goal: DynamicGoal, target_speed):
        nav = ego.navigation
        lanes = nav.current_ref_lanes
        if goal.goal.valid:
            self.last_lane_idx = goal.goal.lane_index[2]
        idx = self.last_lane_idx if self.last_lane_idx is not None else ego.lane_index[2]
        lane = lanes[min(idx, len(lanes) - 1)]
        long, lat = lane.local_coordinates(ego.position)
        steer = self.heading_pid.get_result(-wrap_to_pi(lane.heading_theta_at(long + 1) - ego.heading_theta))
        steer += self.lateral_pid.get_result(-lat)
        gap = None
        if goal.goal.valid:
            s_wp = self.route_s(nav, goal.goal.lane_index, goal.goal.longitudinal)
            s_ego = self.route_s(nav, ego.lane_index, ego.lane.local_coordinates(ego.position)[0])
            if s_wp is not None and s_ego is not None:
                gap = s_wp - s_ego
        v_des = 0.0 if gap is None else float(np.clip(target_speed + self.K_GAP * gap, 0.0, self.v_max))
        throttle = float(np.clip(self.K_V * (v_des - ego.speed), -1.0, 1.0))
        return np.array([np.clip(steer, -1, 1), throttle], dtype=np.float32), gap


def as_dicts(log):
    return [asdict(r) for r in log]
