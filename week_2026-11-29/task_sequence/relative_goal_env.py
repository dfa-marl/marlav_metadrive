"""Relative goals on any car: the MetaDrive counterpart of the friend's DynamicGoalHighwayEnv + PassingManeuverEnv.

Extends week_2026-11-22/dw_rl/dw_env.DynamicWaypointEnv. Kept from dw_rl: the 152-value observation, the R0-R6
reward variants (reward_function unchanged, always measured against the CURRENT goal; every success pays dw_rl's
full success reward), MetaDrive traffic (Respawn, density 0-0.3), the scripted target's lane and speed (15-30 km/h)
and its 20-35 m starting gap, the 300-tick (30 s) horizon, ending on off-road / crash / ego route end.

Task values from the friend's single-car config (baseline_dynamic_waypoint/config.py, SINGLE_CAR_*):
  slots       back 15 m behind / front 20 m ahead of the anchor along its lane; left/right level with it in the
              adjacent lane (MetaDrive's lane 0 is the leftmost lane, as in highway-env)
  in slot     |along-lane slot error| < 5 m (radius), |lateral| < 1.8 m (lateral_tolerance) in the slot lane's
              frame, |ego speed - anchor speed| <= 2 m/s (speed_tolerance)
  hold        0.5 s (5 ticks) in the slot, with 0.3 s (3 ticks) grace: a short exit keeps the count, never adds to it
  pass        success when the ego leads the anchor by >= pass_clearance (15 m) along its route while within 1.8 m
              of the pass lane's centre line, held 0.1 s; leaving the pass lane while passing ends the episode
              (route violation, terminated; no extra penalty). Goal point: pass lane at anchor + clearance + 5 m.
  target      the scripted target keeps its lane and speed and does NOT react to the ego (friend: constant_speed);
              unlike the friend's empty highway there is other traffic here, which it still brakes for
  target lost (gone, crashed, off its lane, slot point off the map) -> TRUNCATED, not the ego's failure
Changed for longer sequences: 5-block maps and routes of 300-500 m (dw_rl: 3 blocks, 120-250 m; most 3-block maps
have no route of 300 m).

set_goal(anchor, slot) changes the goal mid-episode; it switches off the anchor's lane changes (no car is moved).
With terminate_on_success=False a success does not end the episode (the sequence wrapper's non-final stages).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_DW = os.path.join(ROOT, "week_2026-11-22", "dw_rl")
if _DW not in sys.path:
    sys.path.insert(0, _DW)

import dw_env  # noqa: E402  (importing it also puts the older experiment folders on sys.path)
from dw_env import DynamicWaypointEnv  # noqa: E402
from dynamic_waypoint import ScriptedTargetPolicy, Waypoint, waypoint_behind  # noqa: E402
from evaluate_expert import path_length, route_to, socket_roads  # noqa: E402
from metadrive.component.vehicle.base_vehicle import BaseVehicle  # noqa: E402
from metadrive.component.vehicle.vehicle_type import DefaultVehicle  # noqa: E402
from metadrive.envs.metadrive_env import MetaDriveEnv  # noqa: E402
from metadrive.policy.idm_policy import FrontBackObjects  # noqa: E402
from randomized_env import DEFAULT_SPAWN  # noqa: E402

SLOTS = ("front", "back", "left", "right")
PASS_SLOTS = ("pass_left", "pass_right")
ALL_SLOTS = SLOTS + ("left_or_right",) + PASS_SLOTS
SIDE_STEP = {"left": -1, "right": +1}

# friend's SINGLE_CAR_GOAL_CONFIG
SLOT_OFFSETS_M = {"front": 20.0, "back": 15.0}
RADIUS_M, LAT_TOL_M, SPEED_TOL_MS = 5.0, 1.8, 2.0
HOLD_TICKS, GRACE_TICKS, PASS_HOLD_TICKS = 5, 3, 1  # 0.5 s, 0.3 s, 0.1 s at 10 Hz
MAP_BLOCKS, MIN_ROUTE_M, MAX_ROUTE_M = 5, 300.0, 500.0


# ---------------------------------------------------------------------- lane geometry
def successor_lane(road_network, lane, prefer_end=None):
    """Lane with the same index on a road that starts where `lane` ends, or None (mirror of predecessor_lane)."""
    _, end, idx = lane.index
    candidates = [(e, lanes[idx]) for e, lanes in road_network.graph.get(end, {}).items() if idx < len(lanes)]
    if prefer_end is not None:
        candidates = [c for c in candidates if c[0] == prefer_end] or candidates
    return candidates[0][1] if len(candidates) == 1 else None


def waypoint_ahead(road_network, lane, long, offset, route=None):
    """Point `offset` m ahead of (lane, long) along the same lane index, walking onto the successor roads of `route`.
    roads_walked_back is negative: the number of roads walked FORWARD."""
    remaining, cur, s, walked = float(offset), lane, float(long), 0
    while s + remaining > cur.length:
        remaining -= cur.length - s
        prefer = None
        if route is not None and cur.index[1] in route:
            i = route.index(cur.index[1])
            prefer = route[i + 1] if i + 1 < len(route) else None
        nxt = successor_lane(road_network, cur, prefer)
        if nxt is None:
            return Waypoint(False, "no_same_lane_point_ahead", lane_index=tuple(lane.index), roads_walked_back=-walked)
        cur, s, walked = nxt, 0.0, walked + 1
    s_wp = s + remaining
    pos = cur.position(s_wp, 0.0)
    return Waypoint(True, "ok", (float(pos[0]), float(pos[1])), tuple(cur.index), float(s_wp),
                    float(cur.heading_theta_at(s_wp)), -walked)


def route_s(road_network, route, road, long):
    """Distance along `route` (lane-0 lengths of the earlier roads + long), or None if `road` is not on the route."""
    s = 0.0
    for a, b in zip(route[:-1], route[1:]):
        if (a, b) == tuple(road[:2]):
            return s + long
        s += road_network.graph[a][b][0].length
    return None


def side_lane_index(road_network, lane_index, side):
    """Adjacent lane on the same road (side = 'left' | 'right'), or None if it does not exist."""
    a, b, idx = lane_index
    j = idx + SIDE_STEP[side]
    return (a, b, j) if 0 <= j < len(road_network.graph[a][b]) else None


# ---------------------------------------------------------------------- target car
class EgoBlindTargetPolicy(ScriptedTargetPolicy):
    """dw_env.TargetPolicy (chosen lane, IDM speed law to its set speed, one optional lane change), except it ignores
    the ego: it brakes for traffic ahead in its lane but never for the ego, so it keeps its speed while the ego holds
    its FRONT slot or passes it (the friend's constant-speed target)."""

    def act(self, *args, **kwargs):
        if self.change_at_tick is not None and self.ticks == self.change_at_tick:
            self.lane_idx, self.changed_lane_at = self.change_to, self.ticks
        self.ticks += 1
        v = self.control_object
        lanes = v.navigation.current_ref_lanes
        lane = lanes[min(self.lane_idx, len(lanes) - 1)]
        try:
            egos = set(id(a) for a in self.engine.agents.values())
            objs = [o for o in v.lidar.get_surrounding_objects(v) if id(o) not in egos]
            fb = FrontBackObjects.get_find_front_back_objs(objs, lane, v.position, max_distance=self.MAX_LONG_DIST)
            front, dist = fb.front_object(), fb.front_min_distance()
        except Exception:
            front, dist = None, 5.0
        action = [self.steering_control(lane), self.acceleration(front, dist)]
        self.action_info["action"] = action
        return action


def freeze_lane(env, vehicle):
    """Switch off the lane changes of the vehicle's policy. No car is moved."""
    policy = env.engine.get_policy(vehicle.id)
    if policy is None:
        return
    if hasattr(policy, "change_at_tick"):  # scripted target
        policy.change_at_tick = None
        policy.lane_idx = int(vehicle.lane_index[2])
    elif hasattr(policy, "enable_lane_change"):  # MetaDrive IDMPolicy: keeps following routing_target_lane
        policy.enable_lane_change = False
        policy.routing_target_lane = vehicle.lane


# ---------------------------------------------------------------------- environment
class RelativeGoalEnv(DynamicWaypointEnv):
    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(dict(map=MAP_BLOCKS))
        return config

    def __init__(self, config=None):
        super().__init__(config)
        self._defaults()

    def _defaults(self):
        self.slot, self.pass_clearance, self.hold_required = "back", 15.0, HOLD_TICKS
        self.terminate_on_success, self.route_failed, self.hold_gap = True, False, 0

    # ------------------------------------------------------------------ episodes: longer routes, ego-blind target
    def propose(self, rng, map_seed, density, tolerance, n=20, max_tries=200):
        """RandomizedGoalEnv.propose with routes of MIN_ROUTE_M-MAX_ROUTE_M instead of 80-250 m."""
        self._apply(dict(spawn_lane_index=DEFAULT_SPAWN, spawn_longitude=0.0, destination=None,
                         traffic_density=0.0, tolerance_m=5.0))
        MetaDriveEnv.reset(self, seed=map_seed)
        rn = self.current_map.road_network
        roads = socket_roads(self)
        blocks = "".join(b.ID for b in self.current_map.blocks)
        out = []
        for _ in range(max_tries):
            if len(out) == n:
                break
            road = roads[rng.integers(len(roads))]
            lanes = rn.graph[road[0]][road[1]]
            lane_idx = int(rng.integers(len(lanes)))
            if lanes[lane_idx].length < 20:
                continue
            long = float(rng.uniform(5.0, lanes[lane_idx].length - 10.0))
            dests = []
            for dest in roads:
                path = route_to(rn, road, dest)
                if path is not None and MIN_ROUTE_M <= path_length(rn, path) - long <= MAX_ROUTE_M:
                    dests.append((dest, path))
            if not dests:
                continue
            dest, path = dests[rng.integers(len(dests))]
            out.append(dict(map_seed=int(map_seed), blocks=blocks, spawn_lane_index=[road[0], road[1], lane_idx],
                            spawn_longitude=round(long, 3), destination=dest[1], route=list(path),
                            route_length_m=round(path_length(rn, path) - long, 1), traffic_density=float(density),
                            tolerance_m=float(tolerance)))
        return out

    def _spawn_target(self, t):
        """dw_env._spawn_target with EgoBlindTargetPolicy."""
        tm = self.engine.traffic_manager
        v = tm.spawn_object(DefaultVehicle, vehicle_config=dict(
            spawn_lane_index=(t["road"][0], t["road"][1], int(t["lane"])), spawn_longitude=float(t["long"]),
            destination=self.spec["destination"]))
        tm.add_policy(v.id, EgoBlindTargetPolicy, v, 0, lane_idx=int(t["lane"]), target_speed_kmh=float(t["speed_kmh"]),
                      change_at_tick=t["change_at_tick"], change_to=t["change_to"])
        tm._traffic_vehicles.append(v)
        tm.respawn_lanes = tm._get_available_respawn_lanes(self.current_map)  # see dw_env._spawn_target
        self.target_id = v.id
        return v

    def reset_to_spec(self, spec):
        self._defaults()
        return super().reset_to_spec(spec)

    # ------------------------------------------------------------------ goal selection
    def vehicle(self, vid):
        v = self.engine.get_objects().get(vid)
        return v if isinstance(v, BaseVehicle) else None

    def traffic_vehicles(self):
        return [v for v in self.engine.get_objects().values() if isinstance(v, BaseVehicle) and v is not self.agent]

    def valid_slots(self, vehicle):
        """Slots that exist for this anchor now (side and pass slots need an adjacent lane on its road)."""
        if vehicle is None or vehicle.lane is None:
            return ()
        rn = self.current_map.road_network
        sides = tuple(s for s in ("left", "right") if side_lane_index(rn, vehicle.lane_index, s) is not None)
        return ("front", "back") + sides + tuple("pass_" + s for s in sides)

    def resolve_slot(self, slot, vehicle):
        """Concrete slot; left_or_right -> the side lane laterally nearest the ego (ties go left). ValueError if none."""
        if slot not in ALL_SLOTS:
            raise ValueError(f"unknown slot {slot}")
        valid = self.valid_slots(vehicle)
        if slot != "left_or_right":
            if slot not in valid:
                raise ValueError(f"slot {slot} is off the road for car {vehicle.id} in lane {vehicle.lane_index}")
            return slot
        sides = [s for s in ("left", "right") if s in valid]
        if not sides:
            raise ValueError(f"car {vehicle.id} has no on-road side slot")
        rn = self.current_map.road_network
        return min(sides, key=lambda s: abs(rn.get_lane(side_lane_index(rn, vehicle.lane_index, s))
                                            .local_coordinates(self.agent.position)[1]))

    def check_anchor(self, anchor_id):
        v = self.vehicle(anchor_id)
        if v is None or v is self.agent:
            raise ValueError(f"car {anchor_id} is not an available traffic car")
        if v.crash_vehicle or v.lane is None or self._is_out_of_road(v):
            raise ValueError(f"car {anchor_id} is crashed or off the road")
        return v

    def set_goal(self, anchor_id, slot, hold_ticks=None, pass_clearance=15.0, terminate_on_success=True):
        """Point the goal at (anchor, slot); returns the resolved slot. The goal state, hold counter and progress
        baseline start afresh, so the switch itself earns no progress reward. ValueError if unavailable."""
        v = self.check_anchor(anchor_id)
        slot = self.resolve_slot(slot, v)
        freeze_lane(self, v)
        self._defaults()
        self.target_id, self.slot, self.pass_clearance = anchor_id, slot, float(pass_clearance)
        self.hold_required = int(hold_ticks) if hold_ticks is not None else (
            PASS_HOLD_TICKS if slot in PASS_SLOTS else HOLD_TICKS)
        self.terminate_on_success = bool(terminate_on_success)
        self._init_dw()
        return slot

    # ------------------------------------------------------------------ goal geometry
    def _anchor_frame(self):
        t = self.target()
        if t is None or t.lane is None:
            return None
        route = list(t.navigation.checkpoints) if t.navigation is not None else None
        return t, t.lane, float(t.lane.local_coordinates(t.position)[0]), route

    def live_waypoint(self):
        t = self.target()
        if t is None:
            return Waypoint(False, "target_missing")
        if t.crash_vehicle:
            return Waypoint(False, "target_crashed")
        a = self._anchor_frame()
        if a is None:
            return Waypoint(False, "target_off_lane")
        t, lane, long, route = a
        rn = self.current_map.road_network
        if self.slot == "back":
            return waypoint_behind(rn, lane, long, SLOT_OFFSETS_M["back"], route)
        if self.slot == "front":
            return waypoint_ahead(rn, lane, long, SLOT_OFFSETS_M["front"], route)
        idx = side_lane_index(rn, lane.index, self.slot.removeprefix("pass_"))
        if idx is None:
            return Waypoint(False, "no_side_lane", lane_index=tuple(lane.index))
        side_lane = rn.get_lane(idx)
        s = float(side_lane.local_coordinates(t.position)[0])
        ahead = self.pass_clearance + RADIUS_M if self.slot in PASS_SLOTS else 0.0
        return waypoint_ahead(rn, side_lane, s, ahead, route)

    def pass_state(self):
        """(lead, across) or None. lead = ego minus anchor along the anchor's route (m); across = ego lateral offset
        in the pass lane: the anchor-side lane index on the ego's road when that road is on the anchor's route,
        otherwise on the anchor's road."""
        a = self._anchor_frame()
        if a is None:
            return None
        t, lane, long, route = a
        rn, ego = self.current_map.road_network, self.agent
        road = tuple(lane.index[:2])
        if ego.lane is not None and route is not None and route_s(rn, route, ego.lane_index, 0.0) is not None:
            road = tuple(ego.lane_index[:2])
        idx = side_lane_index(rn, road + (lane.index[2],), self.slot.removeprefix("pass_"))
        if idx is None:
            return None
        e_long, across = rn.get_lane(idx).local_coordinates(ego.position)
        s_ego = route_s(rn, route, idx, e_long) if route is not None else None
        s_tgt = route_s(rn, route, lane.index, long) if route is not None else None
        if s_ego is None or s_tgt is None:  # fall back to the anchor lane's own frame
            s_ego, s_tgt = lane.local_coordinates(ego.position)[0], long
        return float(s_ego - s_tgt), float(across)

    def in_slot(self, live, ego, t):
        """Friend's in_slot (+ speed_tolerance): slot error inside the radius / lateral tolerance box."""
        if self.slot in PASS_SLOTS:
            ps = self.pass_state()
            return ps is not None and ps[0] >= self.pass_clearance and abs(ps[1]) < LAT_TOL_M
        dl, lat, _, _ = self._goal_frame(live, ego)
        return abs(dl) < RADIUS_M and abs(lat) < LAT_TOL_M and abs(ego.speed - t.speed) <= SPEED_TOL_MS

    # ------------------------------------------------------------------ dw_rl hooks, generalised
    def _update_dw(self):
        """dw_env._update_dw with the friend's in-slot test, hold time and grace, and the pass lane check."""
        d, ego, t = self.dw, self.agent, self.target()
        d["tick"] += 1
        live = self.live_waypoint()
        d["live"] = live
        if d["tick"] % dw_env.UPDATE_EVERY == 0 and live.valid:
            d["held"] = live
        if not live.valid:
            d["invalid"], d["hold"], d["prev_dist"] = live.reason, 0, d["dist"]
            return
        inside = self.in_slot(live, ego, t)
        if inside:
            d["hold"], self.hold_gap = d["hold"] + 1, 0
        else:
            self.hold_gap += 1
            if self.hold_gap > GRACE_TICKS:  # grace keeps the count; it never adds to it
                d["hold"] = 0
        if inside and d["hold"] >= self.hold_required and not d["success"]:
            d["success"], d["success_tick"] = True, d["tick"]
        if self.slot in PASS_SLOTS and not d["success"]:
            ps = self.pass_state()
            self.route_failed = ps is None or abs(ps[1]) >= LAT_TOL_M
        dist = self._dist(live)
        d["prev_dist"] = float(np.linalg.norm(np.asarray(ego.last_position) - np.asarray(live.position)))
        d["dist"], d["min_dist"] = dist, min(d["min_dist"], dist)
        dl, lat, _, _ = self._goal_frame(live, ego)
        d["in_region_ever"] = d["in_region_ever"] or (abs(dl) < RADIUS_M and abs(lat) < LAT_TOL_M)
        d["overshoot_ticks"] += int(dl > RADIUS_M and abs(lat) < LAT_TOL_M)
        tl = t.lane
        if tl is not None:
            e_long, e_lat = tl.local_coordinates(ego.position)
            d["passed_target_ticks"] += int(e_long > tl.local_coordinates(t.position)[0] and abs(e_lat) <= 2 * tl.width)

    def goal_features(self, vehicle):
        out = super().goal_features(vehicle)
        if self.dw is not None:
            out[14] = min(1.0, self.dw["hold"] / max(1, self.hold_required))
        return out

    # reward_function: dw_env's, unchanged (R0-R6), measured against the current goal

    def done_function(self, vehicle_id):
        done, info = super().done_function(vehicle_id)
        if self.dw is None:
            return done, info
        if self.dw["success"] and not self.terminate_on_success:
            # dw_env ends on success; a stage success only ends the episode if MetaDrive's own conditions do
            native, _ = MetaDriveEnv.done_function(self, vehicle_id)
            done = bool(native or self.dw["invalid"] is not None)
        done = bool(done or self.route_failed)
        info.update(route_violation=self.route_failed, slot=self.slot, anchor_id=self.target_id,
                    hold_required=self.hold_required, hold_gap=self.hold_gap)
        return done, info

    def step(self, actions):
        """A lost target ends the episode as TRUNCATED (not the ego's failure), as in the friend's env, unless the
        ego failed or succeeded on the same tick."""
        obs, reward, terminated, truncated, info = super().step(actions)
        ego_end = any(info.get(k) for k in ("crash_vehicle", "crash_object", "crash_building", "crash_sidewalk",
                                            "out_of_road", "route_violation", "route_end", "wp_success"))
        if info.get("goal_invalid") and not ego_end:
            terminated, truncated = False, True
        info["target_lost"] = bool(info.get("goal_invalid") and not ego_end)
        return obs, reward, terminated, truncated, info


def outcome(info):
    """dw_env.outcome with the pass route violation (checked before the generic failures)."""
    if info.get("route_violation"):
        return "route_violation"
    return dw_env.outcome(info)
