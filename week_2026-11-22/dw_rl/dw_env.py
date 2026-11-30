"""Dynamic-waypoint task on random maps with the full-state observation (week of 2026-11-22).

Task: a target vehicle drives ahead of the ego on the ego's route. The goal is the point 10 m behind the target,
measured along the target's lane centre line (week_2026-11-15/dynamic_waypoint.waypoint_behind).

  * shown to the policy: the goal HELD for 10 ticks (updated when tick % 10 == 0), plus the target's own state
  * success test: the LIVE goal (recomputed every tick). Success = these hold for 20 consecutive ticks (2 s):
      |along-lane offset to the live goal| <= 2.5 m, the ego body inside the goal's lane,
      heading within 15 deg of the lane, |ego speed - target speed| <= 2 m/s
  * episode ends on: success, vehicle crash (incl. the target), off-road, goal invalid (target gone / no lane point
    10 m behind), ego reaching its route end (counted as a failure), or the 300-step horizon (timeout)

Built on randomized_ppo_pilot/fullstate_random_env.RandomizedFullStateEnv, unchanged except:
  * observation = the 137-value map-independent full state + 15 goal/target features (152 values, all in [-1, 1])
  * reward = REWARD variants below (R0 baseline; one change each), replacing MetaDrive's route-progress reward
  * MetaDrive's arrival at the route end no longer counts as success
  * routes of 120-250 m (pilot: 80-250) so the target has road ahead of it; the target is placed 20-35 m ahead of
    the ego on the ego's route, random lane, 15-30 km/h, and with probability 0.3 one lane change at tick 20-99
Maps, traffic (Respawn, density 0-0.3), spawn sampler, horizon, action space: as the randomized pilot.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
for _p in ("static_goal", "static_goal_traffic", "static_goal_traffic_full_state", "expert_policy_baseline",
           "randomized_ppo_pilot", os.path.join("week_2026-11-15", "dynamic_waypoint")):
    _d = os.path.join(ROOT, _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)

import full_state_env as fs  # noqa: E402
from dynamic_waypoint import ScriptedTargetPolicy, Waypoint, waypoint_behind  # noqa: E402
from fullstate_random_env import PortableFullStateObservation, RandomizedFullStateEnv, junction_nodes  # noqa: E402
from metadrive.component.vehicle.base_vehicle import BaseVehicle  # noqa: E402
from metadrive.component.vehicle.vehicle_type import DefaultVehicle  # noqa: E402
from metadrive.constants import TerminationState  # noqa: E402
from metadrive.utils.math import wrap_to_pi  # noqa: E402
from randomized_env import DENSITIES, MIN_CLEARANCE_M  # noqa: E402

OFFSET_M, UPDATE_EVERY = 10.0, 10
HOLD_TICKS, HOLD_LONG_M, HOLD_HEADING_RAD, HOLD_SPEED_MS = 20, 2.5, np.deg2rad(15.0), 2.0
GAP_M, TARGET_KMH, CHANGE_PROB, CHANGE_TICK = (20.0, 35.0), (15.0, 30.0), 0.3, (20, 100)
MIN_ROUTE_DW_M = 120.0
TARGET_CLEARANCE_M = 8.0
GOAL_SCALE, TGT_REL_VEL_SCALE = 50.0, 20.0
PROGRESS_CLIP_M = 2.0  # max |progress| per 0.1 s step (20 m/s)
EXTRA_FEATURES = [
    ("goal.x", "held goal position in the ego frame, forward (/50 m)"),
    ("goal.y", "held goal position in the ego frame, left (/50 m)"),
    ("goal.dlong", "ego minus goal along the goal lane (/50 m); >0 = ego ahead of the goal"),
    ("goal.dlat", "ego lateral offset in the goal lane (/3 lane widths)"),
    ("goal.sin_dh", "sin(goal lane heading - ego heading)"),
    ("goal.cos_dh", "cos(goal lane heading - ego heading)"),
    ("goal.phase", "(tick % 10) / 10: time since the held goal was updated"),
    ("target.x", "target position in the ego frame, forward (/50 m)"),
    ("target.y", "target position in the ego frame, left (/50 m)"),
    ("target.dvx", "target minus ego velocity in the ego frame, forward (/20 m/s)"),
    ("target.dvy", "target minus ego velocity in the ego frame, left (/20 m/s)"),
    ("target.speed", "target speed (/30 m/s)"),
    ("target.sin_dh", "sin(target heading - ego heading)"),
    ("target.cos_dh", "cos(target heading - ego heading)"),
    ("hold.progress", "consecutive ticks meeting the success test / 20"),
]

# One change per variant relative to R0 (values merged into the env config).
REWARDS = {
    "R0": dict(),                               # progress toward the live goal, success +10 (+ remaining follow value), -5 crash / off-road
    "R1": dict(time_penalty=0.05),              # + small penalty every step
    "R2": dict(crash_vehicle_penalty=20.0),     # vehicle-crash penalty 5 -> 20
    "R3": dict(distance_shaping=0.01),          # -0.01 * distance every step INSTEAD of progress
    "R4": dict(speed_match=0.1),                # - up to 0.1 per step for a speed mismatch with the target within 10 m
    "R5": dict(lateral_factor=True),            # progress x lane-centring factor (MetaDrive's lateral reward)
    "R6": dict(success_reward=50.0),            # success bonus 10 -> 50
}


class TargetPolicy(ScriptedTargetPolicy):
    """ScriptedTargetPolicy (chosen lane, IDM speed law, one optional lane change) that also brakes for the vehicle
    in front of it on that lane, using IDMPolicy's own front-object query."""

    def act(self, *args, **kwargs):
        from metadrive.utils.math import norm  # noqa: F401
        from metadrive.policy.idm_policy import FrontBackObjects
        if self.change_at_tick is not None and self.ticks == self.change_at_tick:
            self.lane_idx, self.changed_lane_at = self.change_to, self.ticks
        self.ticks += 1
        v = self.control_object
        lanes = v.navigation.current_ref_lanes
        lane = lanes[min(self.lane_idx, len(lanes) - 1)]
        try:
            objs = v.lidar.get_surrounding_objects(v)
            fb = FrontBackObjects.get_find_front_back_objs(objs, lane, v.position, max_distance=self.MAX_LONG_DIST)
            front, dist = fb.front_object(), fb.front_min_distance()
        except Exception:
            front, dist = None, 5.0
        action = [self.steering_control(lane), self.acceleration(front, dist)]
        self.action_info["action"] = action
        return action


class DynamicWaypointObservation(PortableFullStateObservation):
    env = None  # set by DynamicWaypointEnv.get_single_observation

    @property
    def observation_space(self):
        import gymnasium as gym
        n = super().observation_space.shape[0] + len(EXTRA_FEATURES)
        return gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

    def observe(self, vehicle):
        base = super().observe(vehicle)
        extra = self.env.goal_features(vehicle) if self.env is not None else np.zeros(len(EXTRA_FEATURES))
        return np.concatenate([base, np.clip(extra, -1.0, 1.0)]).astype(np.float32)


class DynamicWaypointEnv(RandomizedFullStateEnv):
    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(dict(agent_observation=DynamicWaypointObservation, reward_variant="R0", time_penalty=0.0,
                           distance_shaping=0.0, speed_match=0.0, lateral_factor=False), allow_add_new_key=True)
        return config

    def __init__(self, config=None):
        config = dict(config or {})
        merged = dict(REWARDS[config.get("reward_variant", "R0")])
        merged.update(config)
        super().__init__(merged)
        self.dw = None
        self.target_id = None

    def get_single_observation(self):
        o = super().get_single_observation()
        if isinstance(o, DynamicWaypointObservation):
            o.env = self
        return o

    # ------------------------------------------------------------------ episode specs
    def place_target(self, rng, spec):
        """Target spawn for this spec on the CURRENTLY LOADED map (call right after propose). None if unusable."""
        rn = self.current_map.road_network
        route = spec["route"]
        entry, exit_ = junction_nodes(self.current_map)
        gap = float(rng.uniform(*GAP_M))
        s = float(spec["spawn_longitude"]) + gap
        for a, b in zip(route[:-1], route[1:]):
            lanes = rn.graph[a][b]
            if s < lanes[0].length:
                break
            s -= lanes[0].length
        else:
            return None
        if a in entry and b in exit_:  # never spawn the target inside a junction
            return None
        lane_idx = int(rng.integers(len(lanes)))
        length = lanes[lane_idx].length
        if not 3.0 <= s <= length - 3.0:
            return None
        change_at, change_to = None, None
        if rng.random() < CHANGE_PROB:
            change_at = int(rng.integers(*CHANGE_TICK))
            change_to = int(max(0, lane_idx + (1 if rng.random() < 0.5 else -1)))
        return dict(road=[a, b], lane=lane_idx, long=round(s, 3), gap_m=round(gap, 2),
                    speed_kmh=round(float(rng.uniform(*TARGET_KMH)), 2), change_at_tick=change_at, change_to=change_to)

    def propose_dw(self, rng, map_seed, density, n=20):
        self.dw, self.target_id = None, None  # propose() resets onto a new map: drop the old episode's goal
        out = []
        for spec in self.propose(rng, map_seed, density, 5.0, n=n):
            if spec["route_length_m"] < MIN_ROUTE_DW_M:
                continue
            t = self.place_target(rng, spec)
            if t is not None:
                out.append(dict(spec, target=t))
        return out

    def _spawn_target(self, t):
        tm = self.engine.traffic_manager
        v = tm.spawn_object(DefaultVehicle, vehicle_config=dict(
            spawn_lane_index=(t["road"][0], t["road"][1], int(t["lane"])), spawn_longitude=float(t["long"]),
            destination=self.spec["destination"]))
        tm.add_policy(v.id, TargetPolicy, v, 0, lane_idx=int(t["lane"]), target_speed_kmh=float(t["speed_kmh"]),
                      change_at_tick=t["change_at_tick"], change_to=t["change_to"])
        tm._traffic_vehicles.append(v)
        # When the target drives off the map, MetaDrive removes it and respawns a car of the same type on one of
        # tm.respawn_lanes. With traffic density 0 MetaDrive never refreshes that list, so it would still name the
        # previous map's lanes (KeyError). Refresh it for this map; the episode ends on that step anyway.
        tm.respawn_lanes = tm._get_available_respawn_lanes(self.current_map)
        self.target_id = v.id
        return v

    def reset_to_spec(self, spec):
        self.dw, self.target_id = None, None
        obs, info = super().reset_to_spec(spec)
        target = self._spawn_target(spec["target"])
        self._init_dw()
        o = self.observations[next(iter(self.agents))]
        o.reset(self, self.agent)
        obs = o.observe(self.agent)
        info.update(self._dw_info(), target_id=target.id)
        return obs, info

    def target_clearance(self):
        t = self.target()
        if t is None:
            return 0.0
        p = np.asarray(t.position)
        others = [v for v in self.engine.get_objects().values()
                  if isinstance(v, BaseVehicle) and v is not t and v is not self.agent]
        return min([np.linalg.norm(np.asarray(v.position) - p) for v in others] + [np.inf])

    def episode_ok(self):
        return (self.clearance() >= MIN_CLEARANCE_M and self.target_clearance() >= TARGET_CLEARANCE_M
                and self.dw["live"].valid)

    def reset(self, *args, seed=None, **kwargs):
        rng = self._cond_rng
        start, num = self.config["start_seed"], self.config["num_scenarios"]
        while True:
            map_seed = int(seed) if seed is not None else int(start + rng.integers(num))
            density = float(rng.choice(DENSITIES))
            for attempt, spec in enumerate(self.propose_dw(rng, map_seed, density)):
                obs, info = self.reset_to_spec(spec)
                if self.episode_ok():
                    self.spawn_resamples = attempt
                    info.update(self._episode_info())
                    return obs, info
            seed = None

    # ------------------------------------------------------------------ dynamic goal state
    def target(self):
        return self.engine.get_objects().get(self.target_id) if self.target_id is not None else None

    def live_waypoint(self):
        t = self.target()
        if t is None:
            return Waypoint(False, "target_missing")
        lane = t.lane
        if lane is None:
            return Waypoint(False, "target_off_lane")
        long, _ = lane.local_coordinates(t.position)
        route = list(t.navigation.checkpoints) if t.navigation is not None else None
        return waypoint_behind(self.current_map.road_network, lane, long, OFFSET_M, route)

    def _init_dw(self):
        live = self.live_waypoint()
        self.dw = dict(tick=0, held=live, live=live, hold=0, success=False, invalid=None,
                       dist=self._dist(live), prev_dist=self._dist(live), in_region_ever=False,
                       overshoot_ticks=0, passed_target_ticks=0, min_dist=self._dist(live), success_tick=None)

    def _dist(self, wp):
        return float(np.linalg.norm(np.asarray(self.agent.position) - np.asarray(wp.position))) if wp.valid else None

    def _goal_frame(self, wp, vehicle):
        """Ego in the waypoint lane's frame: (along-lane offset ego - goal, lateral, heading error, lane width)."""
        lane = self.current_map.road_network.get_lane(wp.lane_index)
        long, lat = lane.local_coordinates(vehicle.position)
        dh = wrap_to_pi(lane.heading_theta_at(float(np.clip(long, 0.0, lane.length))) - vehicle.heading_theta)
        return long - wp.longitudinal, lat, dh, lane.width

    def _update_dw(self):
        d, ego, t = self.dw, self.agent, self.target()
        d["tick"] += 1
        live = self.live_waypoint()
        d["live"] = live
        if d["tick"] % UPDATE_EVERY == 0 and live.valid:
            d["held"] = live
        if not live.valid:
            d["invalid"] = live.reason
            d["hold"] = 0
            d["prev_dist"] = d["dist"]  # last known distance, used by the terminal shaping term
            return
        dl, lat, dh, width = self._goal_frame(live, ego)
        half_w = getattr(ego, "WIDTH", 1.85) / 2
        dist = self._dist(live)
        ok = (abs(dl) <= HOLD_LONG_M and abs(lat) + half_w <= width / 2 and abs(dh) <= HOLD_HEADING_RAD
              and abs(ego.speed - t.speed) <= HOLD_SPEED_MS and dist <= HOLD_LONG_M + width)
        d["hold"] = d["hold"] + 1 if ok else 0
        if d["hold"] >= HOLD_TICKS and not d["success"]:
            d["success"], d["success_tick"] = True, d["tick"]
        # progress term (reward_function): how far the EGO moved toward the current live goal this step
        d["prev_dist"] = float(np.linalg.norm(np.asarray(ego.last_position) - np.asarray(live.position)))
        d["dist"] = dist
        d["min_dist"] = min(d["min_dist"], dist)
        d["in_region_ever"] = d["in_region_ever"] or (abs(dl) <= HOLD_LONG_M and abs(lat) <= width / 2)
        d["overshoot_ticks"] += int(dl > HOLD_LONG_M and abs(lat) <= width)
        tl = t.lane
        if tl is not None:
            e_long, e_lat = tl.local_coordinates(ego.position)
            t_long, _ = tl.local_coordinates(t.position)
            d["passed_target_ticks"] += int(e_long > t_long and abs(e_lat) <= 2 * tl.width)

    def goal_features(self, vehicle):
        d, t = self.dw, self.target()
        out = np.zeros(len(EXTRA_FEATURES))
        if d is None:
            return out
        g = d["held"] if d["held"].valid else d["live"]
        pos, heading = np.asarray(vehicle.position, dtype=float), vehicle.heading_theta
        if g.valid:
            gx, gy = fs.ego_frame(np.asarray(g.position) - pos, heading) / GOAL_SCALE
            dl, lat, dh, width = self._goal_frame(g, vehicle)
            out[0:6] = [gx, gy, dl / GOAL_SCALE, lat / (3 * width), np.sin(dh), np.cos(dh)]
        out[6] = (d["tick"] % UPDATE_EVERY) / UPDATE_EVERY
        if t is not None:
            tx, ty = fs.ego_frame(np.asarray(t.position) - pos, heading) / GOAL_SCALE
            dvx, dvy = fs.ego_frame(np.asarray(t.velocity) - np.asarray(vehicle.velocity), heading) / TGT_REL_VEL_SCALE
            tdh = t.heading_theta - heading
            out[7:14] = [tx, ty, dvx, dvy, t.speed / fs.VEL_SCALE, np.sin(tdh), np.cos(tdh)]
        out[14] = d["hold"] / HOLD_TICKS
        return out

    # ------------------------------------------------------------------ reward and termination
    def reward_function(self, vehicle_id):
        v, c = self.agents[vehicle_id], self.config
        if self.dw is None:  # MetaDrive also calls this inside reset(), before the target exists
            return 0.0, dict(step_reward=0.0, route_completion=v.navigation.route_completion)
        self._update_dw()
        d = self.dw
        crashed = bool(self._is_out_of_road(v) or v.crash_vehicle or v.crash_object or v.crash_sidewalk
                       or v.crash_building)
        # Progress term (v6, MetaDrive-style): how far the ego moved toward the live goal this step (driving toward
        #   it pays, standing still earns 0, moving away / overshooting costs). Because the goal moves with the target,
        #   a car that only follows keeps earning; so success also pays what following until the time limit would
        #   still earn (target speed x remaining time). Totals: success >= following + 10 > standing still (0) >
        #   crash (progress so far - 5). Crash / off-road keep MetaDrive's -5.
        # Earlier versions (runs/failed_v1..v5_reward): v1 = this without the success term (following forever beat
        # finishing); v2 = change of distance to the goal (leaving the road early beat falling behind); v3 = exact
        # potential-based shaping (only +10/0/-5 left, standing still won); v4 = v2 capped at 30 m (no signal once
        # 30 m behind); v5 = v2 + crash charged the remaining gap growth (moving was punished harder than standing
        # still while the policy could not yet steer, so it never learned to drive).
        shaping = 0.0
        if d["prev_dist"] is not None and d["live"].valid and d["dist"] is not None:
            shaping = float(np.clip(d["prev_dist"] - d["dist"], -PROGRESS_CLIP_M, PROGRESS_CLIP_M))
        reward = 0.0
        if c["distance_shaping"]:  # R3: plain distance penalty instead of the shaping term
            reward -= c["distance_shaping"] * (d["dist"] if d["dist"] is not None else 0.0)
        else:
            factor = 1.0
            if c["lateral_factor"]:  # R5: MetaDrive's lane-centring factor on the progress term
                lane = v.lane if v.lane is not None else v.navigation.current_ref_lanes[0]
                _, lat = lane.local_coordinates(v.position)
                factor = float(np.clip(1 - 2 * abs(lat) / lane.width, 0.0, 1.0))
            reward += c["driving_reward"] * shaping * factor
        t = self.target()
        if c["speed_match"] and d["live"].valid and t is not None and d["dist"] < OFFSET_M:  # R4 (a penalty)
            reward -= c["speed_match"] * min(1.0, abs(v.speed - t.speed) / 5.0)
        reward -= c["time_penalty"]  # R1
        step_info = dict(step_reward=reward, shaping=shaping)
        # terminal values are ADDED (MetaDrive replaces the step reward; here the final shaping term must stay)
        if d["success"]:
            t = self.target()
            dt = self.config["physics_world_step_size"] * self.config["decision_repeat"]
            remaining = max(0, c["horizon"] - self.episode_lengths[vehicle_id])
            follow_value = (t.speed if t is not None else 0.0) * dt * remaining
            reward += c["success_reward"] + (0.0 if c["distance_shaping"] else c["driving_reward"] * follow_value)
            step_info["success_follow_value"] = follow_value
        elif self._is_out_of_road(v):
            reward -= c["out_of_road_penalty"]
        elif v.crash_vehicle:
            reward -= c["crash_vehicle_penalty"]
        elif v.crash_object:
            reward -= c["crash_object_penalty"]
        elif v.crash_sidewalk:
            reward -= c["crash_sidewalk_penalty"]
        step_info["route_completion"] = v.navigation.route_completion
        return reward, step_info

    def done_function(self, vehicle_id):
        done, info = super().done_function(vehicle_id)
        route_end = bool(info[TerminationState.SUCCESS])
        if self.dw is None:  # inside reset(), before the target exists
            info[TerminationState.SUCCESS] = False
            return False, dict(info, route_end=route_end)
        info[TerminationState.SUCCESS] = bool(self.dw["success"])
        info.update(self._dw_info(), route_end=route_end)
        done = bool(done or self.dw["success"] or self.dw["invalid"] is not None)
        return done, info

    def _dw_info(self):
        d = self.dw
        return dict(wp_success=d["success"], goal_invalid=d["invalid"] is not None, goal_invalid_reason=d["invalid"],
                    hold_ticks=d["hold"], wp_dist=d["dist"], wp_min_dist=d["min_dist"],
                    wp_in_region_ever=d["in_region_ever"], wp_overshoot_ticks=d["overshoot_ticks"],
                    wp_passed_target_ticks=d["passed_target_ticks"], wp_success_tick=d["success_tick"],
                    wp_tick=d["tick"])


def outcome(info):
    """One label per episode, in this priority."""
    if info.get("wp_success"):
        return "success"
    if info.get("crash_vehicle"):
        return "crash_vehicle"
    if info.get("out_of_road") or info.get("crash_sidewalk") or info.get("crash_building") or info.get("crash_object"):
        return "off_road"
    if info.get("goal_invalid"):
        return "goal_invalid"
    if info.get("route_end"):
        return "route_end"
    return "timeout"


OUTCOMES = ("success", "crash_vehicle", "off_road", "goal_invalid", "route_end", "timeout")
