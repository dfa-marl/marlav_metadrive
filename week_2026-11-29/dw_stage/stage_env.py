"""Simplified dynamic-waypoint task (week of 2026-11-29): same goal (10 m behind the target, in its lane), easier
conditions, set by STAGE. Built on week_2026-11-22/dw_rl/dw_env.DynamicWaypointEnv (imported, not modified).

Changes vs the week_2026-11-22 env, for every stage and method:
  * map: a straight road ("SSSSSS": 6 straight blocks, 3 lanes each way, new block lengths per map seed); no traffic
  * the goal shown to the policy is the LIVE goal, refreshed every tick (was: held for 10 ticks)
  * 5 extra observation values (fine-scale goal error, see FINE_FEATURES); the 15 old goal/target values stay
Target placement per STAGE (gap = target distance ahead of the ego along the route):
  S1  target in the ego's lane, gap 25 m, 20 km/h, no lane change
  S2  target in the ego's lane, gap 20-35 m, 15-30 km/h, no lane change
  S3  target in the ego's lane or an adjacent one (50/50), gap 20-35 m, 15-30 km/h, no lane change
  S4  as S3, plus a target lane change at tick 20-99 with probability 0.3
  S5  as S3 on last week's random 3-block maps (curves, 4-way and T junctions), no traffic
  S6  S5 plus last week's traffic (density 0 / 0.1 / 0.2 / 0.3 per episode, Respawn mode)
  OT  overtake: target in the ego's lane, gap 35-45 m, 18-25 km/h; a slow blocker car (5-9 km/h, same scripted lane
      keeping + braking policy as the target) in the ego's lane 14-20 m ahead; routes >= 170 m
Methods (env_config["method"]):
  R0  last week's baseline reward, unchanged (progress toward the live goal, success +10 + follow value, -5 crash)
  H   R0 with (1) progress measured on a lane-aware distance sqrt(dlong^2 + (3*dlat)^2) in the GOAL's lane frame, so
      changing into the goal lane and centring in it pay; (2) a near-goal bonus 0.3 * (hold checks met)/4 per tick
      when |dlong| <= 5 m and |dlat| <= one lane width; (3) success also pays the bonus it would have kept earning
      (0.3 x remaining ticks), so finishing the hold never loses reward. Used with a capped action noise (model).
  H2  H, but the near-goal bonus is paid only inside the +-2.5 m along-lane window (then 0.3 x checks met / 4).
      Reason: sampled H policies hovered 2.5-5 m from the goal, where 3 of 4 checks pass (75% of the bonus).
  HS  H plus a proximity penalty: for every vehicle other than the target within 8 m (centre to centre),
      -0.1 x (1 - d / 8 m) per step, at most -0.3 in total. Reason: on S6 16/17 crashes were traffic cars cutting in
      at junctions/merges while the ego caught up at 9-10 m/s; the crash penalty alone arrives only after contact.
  H3  H, but the near-goal bonus is scaled by (1 - |dlong| / 5 m): full at the goal, half at 2.5 m, zero at 5 m.
      Reason: H2 removed the pull from 5 m to 2.5 m; its deterministic policy kept dropping in and out of the
      +-2.5 m window (22/100 validation episodes ran out of road while holding 3-19 ticks).
env_config["other_lane_keep"] < 1 (training only) drops episodes whose ego does not start in lane 0 with probability
1 - other_lane_keep, so lane-0 starts are oversampled (0.4 -> ~55% of episodes start in lane 0 instead of ~33%).
Success test and episode endings: unchanged (hold 20 ticks: |dlong| <= 2.5 m, whole body inside the goal lane,
heading <= 15 deg, |dv| <= 2 m/s). env_config["lane_check"] = "centre" relaxes the lane check to the car centre
(reporting only; never used for training unless stated).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
DW = os.path.join(ROOT, "week_2026-11-22", "dw_rl")
if DW not in sys.path:
    sys.path.insert(0, DW)

import dw_env  # noqa: E402
from dw_env import (EXTRA_FEATURES, HOLD_HEADING_RAD, HOLD_LONG_M, HOLD_SPEED_MS, HOLD_TICKS, DynamicWaypointEnv,  # noqa: E402,F401
                    DynamicWaypointObservation, OUTCOMES, outcome)

STAGES = {
    "S1": dict(lanes="same", gap=(25.0, 25.0), kmh=(20.0, 20.0), change_prob=0.0),
    "S2": dict(lanes="same", gap=(20.0, 35.0), kmh=(15.0, 30.0), change_prob=0.0),
    "S3": dict(lanes="same_or_adjacent", gap=(20.0, 35.0), kmh=(15.0, 30.0), change_prob=0.0),
    "S4": dict(lanes="same_or_adjacent", gap=(20.0, 35.0), kmh=(15.0, 30.0), change_prob=0.3),
    # overtake: a slow blocker car in the ego's lane between the ego and the target (target in the ego's lane, further
    # ahead); the ego has to leave the lane, pass the blocker and merge back behind the target
    "OT": dict(lanes="same", gap=(35.0, 45.0), kmh=(18.0, 25.0), change_prob=0.0, min_route=170.0,
               blocker_gap=(14.0, 20.0), blocker_kmh=(5.0, 9.0)),
    # S5: S3's target rules on last week's random 3-block maps (straight, curve, 4-way and T junctions), no traffic
    "S5": dict(lanes="same_or_adjacent", gap=(20.0, 35.0), kmh=(15.0, 30.0), change_prob=0.0, map=3),
    # S6: S5 plus last week's traffic (Respawn mode, density 0 / 0.1 / 0.2 / 0.3 per episode)
    "S6": dict(lanes="same_or_adjacent", gap=(20.0, 35.0), kmh=(15.0, 30.0), change_prob=0.0, map=3,
               densities=(0.0, 0.1, 0.2, 0.3)),
}
MAP = "SSSSSS"
LAT_WEIGHT = 3.0         # H: lateral metres count 3x in the progress distance
NEAR_BONUS = 0.3         # H: per tick, scaled by the share of hold checks met
NEAR_LONG_M = 5.0
PROX_M, PROX_PENALTY, PROX_MAX = 8.0, 0.1, 0.3  # HS only
FINE_FEATURES = [
    ("fine.dlong", "ego minus live goal along the goal lane (/5 m)"),
    ("fine.dlat", "ego lateral offset in the goal lane (/half lane width)"),
    ("fine.dv", "ego speed minus target speed (/5 m/s)"),
    ("fine.lane_ok", "1 if the whole ego body is inside the goal lane"),
    ("fine.hold_ok", "1 if all four hold checks pass this tick"),
]


class StageObservation(DynamicWaypointObservation):
    @property
    def observation_space(self):
        import gymnasium as gym
        n = super().observation_space.shape[0] + len(FINE_FEATURES)
        return gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

    def observe(self, vehicle):
        base = super().observe(vehicle)
        fine = self.env.fine_features(vehicle) if self.env is not None else np.zeros(len(FINE_FEATURES))
        return np.concatenate([base, np.clip(fine, -1.0, 1.0)]).astype(np.float32)


class StageEnv(DynamicWaypointEnv):
    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(dict(agent_observation=StageObservation, map=MAP, stage="S1", method="R0", lane_check="body",
                           other_lane_keep=1.0),
                      allow_add_new_key=True)
        return config

    def __init__(self, config=None):
        config = dict(config or {})
        config.setdefault("reward_variant", "R0")
        st = STAGES[config.get("stage", "S1")]
        if "map" in st:
            config.setdefault("map", st["map"])
        super().__init__(config)

    # ------------------------------------------------------------------ episodes
    def _route_point(self, spec, ahead):
        """(road, longitude on it, its lanes) of the point `ahead` metres past the ego spawn along the route."""
        rn = self.current_map.road_network
        route = spec["route"]
        s = float(spec["spawn_longitude"]) + ahead
        for a, b in zip(route[:-1], route[1:]):
            lanes = rn.graph[a][b]
            if s < lanes[0].length:
                return [a, b], s, lanes
            s -= lanes[0].length
        return None

    def place_target(self, rng, spec):
        st = STAGES[self.config["stage"]]
        if spec["route_length_m"] < st.get("min_route", 0.0):
            return None
        gap = float(rng.uniform(*st["gap"]))
        p = self._route_point(spec, gap)
        if p is None:
            return None
        (a, b), s, lanes = p
        ego_lane = int(spec["spawn_lane_index"][2])
        # training-only option: keep episodes whose ego starts outside lane 0 with this probability (oversamples
        # lane-0 starts; fixed evaluation sets are unaffected because they are replayed from stored specs)
        if ego_lane != 0 and rng.random() >= self.config["other_lane_keep"]:
            return None
        if st["lanes"] == "same" or rng.random() < 0.5:
            lane_idx = ego_lane
        else:
            options = [i for i in (ego_lane - 1, ego_lane + 1) if 0 <= i < len(lanes)]
            lane_idx = int(options[rng.integers(len(options))])
        if not 3.0 <= s <= lanes[lane_idx].length - 3.0:
            return None
        change_at, change_to = None, None
        if rng.random() < st["change_prob"]:
            options = [i for i in (lane_idx - 1, lane_idx + 1) if 0 <= i < len(lanes)]
            change_at = int(rng.integers(*dw_env.CHANGE_TICK))
            change_to = int(options[rng.integers(len(options))])
        out = dict(road=[a, b], lane=lane_idx, long=round(s, 3), gap_m=round(gap, 2),
                   speed_kmh=round(float(rng.uniform(*st["kmh"])), 2), change_at_tick=change_at, change_to=change_to,
                   ego_lane=ego_lane)
        if "blocker_gap" in st:
            bgap = float(rng.uniform(*st["blocker_gap"]))
            q = self._route_point(spec, bgap)
            if q is None or not 3.0 <= q[1] <= q[2][ego_lane].length - 3.0:
                return None
            out["blocker"] = dict(road=list(q[0]), lane=ego_lane, long=round(q[1], 3), gap_m=round(bgap, 2),
                                  speed_kmh=round(float(rng.uniform(*st["blocker_kmh"])), 2))
        return out

    def reset_to_spec(self, spec):
        self.blocker_id = None
        obs, info = super().reset_to_spec(spec)
        b = spec["target"].get("blocker")
        if b is not None:
            tm = self.engine.traffic_manager
            v = tm.spawn_object(dw_env.DefaultVehicle, vehicle_config=dict(
                spawn_lane_index=(b["road"][0], b["road"][1], int(b["lane"])), spawn_longitude=float(b["long"]),
                destination=spec["destination"]))
            tm.add_policy(v.id, dw_env.TargetPolicy, v, 0, lane_idx=int(b["lane"]), target_speed_kmh=float(b["speed_kmh"]),
                          change_at_tick=None, change_to=None)
            tm._traffic_vehicles.append(v)
            self.blocker_id = v.id
            self.dw["passed_blocker"] = False
            o = self.observations[next(iter(self.agents))]
            o.reset(self, self.agent)
            obs = o.observe(self.agent)
        return obs, info

    def blocker(self):
        return self.engine.get_objects().get(self.blocker_id) if getattr(self, "blocker_id", None) else None

    def reset(self, *args, seed=None, **kwargs):
        rng = self._cond_rng
        start, num = self.config["start_seed"], self.config["num_scenarios"]
        while True:
            map_seed = int(seed) if seed is not None else int(start + rng.integers(num))
            density = float(rng.choice(STAGES[self.config["stage"]].get("densities", (0.0,))))
            for attempt, spec in enumerate(self.propose_dw(rng, map_seed, density)):
                obs, info = self.reset_to_spec(spec)
                if self.episode_ok():
                    self.spawn_resamples = attempt
                    info.update(self._episode_info())
                    return obs, info
            seed = None

    # ------------------------------------------------------------------ goal: live every tick
    def _update_dw(self):
        super()._update_dw()
        d = self.dw
        bl = self.blocker()
        if bl is not None and bl.lane is not None:
            e_long, _ = bl.lane.local_coordinates(self.agent.position)
            b_long, _ = bl.lane.local_coordinates(bl.position)
            d["passed_blocker"] = d.get("passed_blocker", False) or e_long > b_long + 5.0
        if d["live"].valid:
            d["held"] = d["live"]
        if self.config["lane_check"] == "centre" and d["live"].valid and d["invalid"] is None:
            # re-run the hold test with the relaxed lane check (centre inside the lane)
            ok = self._checks(self.agent)
            all_ok = ok is not None and all(ok.values())
            d["hold"] = (d.get("_hold_c", 0) + 1) if all_ok else 0
            d["_hold_c"] = d["hold"]
            if d["hold"] >= HOLD_TICKS and not d["success"]:
                d["success"], d["success_tick"] = True, d["tick"]
            elif d["hold"] < HOLD_TICKS and d["success"] and d["success_tick"] == d["tick"]:
                d["success"], d["success_tick"] = False, None

    def _checks(self, vehicle):
        d, t = self.dw, self.target()
        if d is None or not d["live"].valid or t is None:
            return None
        dl, lat, dh, width = self._goal_frame(d["live"], vehicle)
        half_w = getattr(vehicle, "WIDTH", 1.85) / 2
        lane_ok = (abs(lat) <= width / 2) if self.config["lane_check"] == "centre" else (abs(lat) + half_w <= width / 2)
        dist = float(np.hypot(dl, lat))
        return dict(along=abs(dl) <= HOLD_LONG_M and dist <= HOLD_LONG_M + width, lane=lane_ok,
                    heading=abs(dh) <= HOLD_HEADING_RAD, speed=abs(vehicle.speed - t.speed) <= HOLD_SPEED_MS)

    def goal_features(self, vehicle):
        out = super().goal_features(vehicle)
        out[6] = 0.0  # update phase: the goal is refreshed every tick now
        return out

    def fine_features(self, vehicle):
        out = np.zeros(len(FINE_FEATURES))
        d, t = self.dw, self.target()
        if d is None or not d["live"].valid or t is None:
            return out
        dl, lat, dh, width = self._goal_frame(d["live"], vehicle)
        ok = self._checks(vehicle)
        out[:] = [dl / 5.0, lat / (width / 2), (vehicle.speed - t.speed) / 5.0, float(ok["lane"]), float(all(ok.values()))]
        return out

    def _dw_info(self):
        out = super()._dw_info()
        out["passed_blocker"] = self.dw.get("passed_blocker")
        return out

    # ------------------------------------------------------------------ reward
    def reward_function(self, vehicle_id):
        if self.config["method"] == "R0" or self.dw is None:
            return super().reward_function(vehicle_id)
        v, c = self.agents[vehicle_id], self.config
        self._update_dw()
        d, t = self.dw, self.target()
        reward, progress, bonus = 0.0, 0.0, 0.0
        if d["live"].valid and t is not None:
            wp = d["live"]
            lane = self.current_map.road_network.get_lane(wp.lane_index)
            l1, y1 = lane.local_coordinates(v.position)
            l0, y0 = lane.local_coordinates(v.last_position)
            now = np.hypot(l1 - wp.longitudinal, LAT_WEIGHT * y1)
            before = np.hypot(l0 - wp.longitudinal, LAT_WEIGHT * y0)
            progress = float(np.clip(before - now, -dw_env.PROGRESS_CLIP_M, dw_env.PROGRESS_CLIP_M))
            dl, lat = l1 - wp.longitudinal, y1
            near_long = HOLD_LONG_M if c["method"] == "H2" else NEAR_LONG_M
            if abs(dl) <= near_long and abs(lat) <= lane.width:
                ok = self._checks(v)
                bonus = NEAR_BONUS * sum(ok.values()) / 4.0
                if c["method"] == "H3":
                    bonus *= max(0.0, 1.0 - abs(dl) / NEAR_LONG_M)
        reward += c["driving_reward"] * progress + bonus
        prox = 0.0
        if c["method"] == "HS":
            from metadrive.component.vehicle.base_vehicle import BaseVehicle
            p = np.asarray(v.position)
            for o in self.engine.get_objects().values():
                if isinstance(o, BaseVehicle) and o is not v and o is not t:
                    dd = float(np.linalg.norm(np.asarray(o.position) - p))
                    if dd < PROX_M:
                        prox += PROX_PENALTY * (1.0 - dd / PROX_M)
            prox = min(prox, PROX_MAX)
            reward -= prox
        info = dict(step_reward=reward, shaping=progress, near_bonus=bonus, proximity_penalty=prox)
        if d["success"]:
            dt = c["physics_world_step_size"] * c["decision_repeat"]
            remaining = max(0, c["horizon"] - self.episode_lengths[vehicle_id])
            follow_value = (t.speed if t is not None else 0.0) * dt * remaining
            reward += c["success_reward"] + c["driving_reward"] * follow_value + NEAR_BONUS * remaining
            info["success_follow_value"] = follow_value
        elif self._is_out_of_road(v):
            reward -= c["out_of_road_penalty"]
        elif v.crash_vehicle:
            reward -= c["crash_vehicle_penalty"]
        elif v.crash_object:
            reward -= c["crash_object_penalty"]
        elif v.crash_sidewalk:
            reward -= c["crash_sidewalk_penalty"]
        info["route_completion"] = v.navigation.route_completion
        return reward, info
