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
  HENRY +1 on success, -1 on collision or off-road, -0.004 per tick, nothing else (HighwayEnv crosscheck setups
      henry_scratch / henry_success_first). env_config["henry_cost_after"] = N > 0: only the +1 is paid until
      set_henry_costs(True), which goal_callbacks calls (with a fresh optimizer) after N training steps.
env_config["other_lane_keep"] < 1 (training only) drops episodes whose ego does not start in lane 0 with probability
1 - other_lane_keep, so lane-0 starts are oversampled (0.4 -> ~55% of episodes start in lane 0 instead of ~33%).
Success test and episode endings: unchanged (hold 20 ticks: |dlong| <= 2.5 m, whole body inside the goal lane,
heading <= 15 deg, |dv| <= 2 m/s). env_config["lane_check"] = "centre" relaxes the lane check to the car centre
(reporting only; never used for training unless stated).

Opt-in four-goal tasks and observations (all defaults reproduce the above; see SHARED_TASKS.md):
  dw_goal         BACK (default) | FRONT | LEFT | RIGHT | random (uniform over the four, drawn once per episode)
  dw_geometry     legacy (default: 10 m behind) | shared (FRONT +20 m, BACK -15 m, LEFT/RIGHT beside, adjacent lane)
  dw_obs          native (157) | native_task (161: + goal flags) | shared (81 raw -> 88 features) | shared_masked
  dw_success      legacy (the hold test above) | shared (|ds| < 5 m, |dy| < 1.8 m, |dv| <= 2 m/s for 0.5 s with 0.3 s
                  exit grace; collision / off-road / invalid goal take priority)
  dw_target_lane  stage (default: the STAGES rule) | middle (target spawned in the middle lane)
"""
import collections
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
DW = os.path.join(ROOT, "week_2026-11-22", "dw_rl")
for _p in (HERE, DW):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dw_env  # noqa: E402
from dw_env import (EXTRA_FEATURES, HOLD_HEADING_RAD, HOLD_LONG_M, HOLD_SPEED_MS, HOLD_TICKS, DynamicWaypointEnv,  # noqa: E402,F401
                    DynamicWaypointObservation, OUTCOMES, outcome)
import shared_observation as shared  # noqa: E402
from dynamic_waypoint import GEOMETRIES, GOALS, Waypoint, goal_waypoint  # noqa: E402
from metadrive.component.vehicle.base_vehicle import BaseVehicle  # noqa: E402
from metadrive.obs.observation_base import BaseObservation  # noqa: E402
from route_frame import RouteFrame  # noqa: E402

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
    # HW: the start conditions of the HighwayEnv project's single-car four-goal runs (see HIGHWAY_BASELINE.md):
    # one long straight 3-lane road with 4 m lanes, ego and target lanes uniform (target: any lane that has the goal),
    # target 35 m ahead at a constant 12-18 m/s, ego starting at 20 m/s
    "HW": dict(lanes="any", gap=(35.0, 35.0), kmh=(43.2, 64.8), change_prob=0.0, map="S" * 16, lane_width=4.0,
               ego_speed=20.0, constant_target=True, max_speed_kmh=90.0),
}
HW_SPAWN_LONG = 5.0
# HW training option hw_start="any": the ego may also start wherever a finished goal of a chain would have left it,
# i.e. in a slot of the car: (metres ahead of the car, lanes to the right of it). "behind" is the usual start.
HW_START_SLOTS = dict(FRONT=(20.0, 0), BACK=(-15.0, 0), LEFT=(0.0, -1), RIGHT=(0.0, 1))
HW_STARTS = ("behind",) + tuple(HW_START_SLOTS)
HW_START_JITTER = (5.0, 1.0, 2.0)  # uniform +/- metres along, metres across, m/s around the car's speed
# reward weights of the reference profile maneuver_side10 (run ppo_maneuver69_notrack_side10_seed7_1p5m)
HW_REWARD = dict(goal=50.0, collision=50.0, timeout=10.0, time=0.05, hold=0.2, progress=0.1, route_progress=0.5,
                 front_side=10.0)
HENRY_REWARD = dict(goal=1.0, collision=1.0, time=0.004)
HW_SIDE_LONG_M, HW_SIDE_LAT_M = 5.0, 1.8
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


class ConstantSpeedTarget(dw_env.TargetPolicy):
    """HW stage: lane keeping at exactly the sampled speed, no braking (the reference's constant-speed car)."""

    def act(self, *args, **kwargs):
        v = self.control_object
        lanes = v.navigation.current_ref_lanes
        lane = lanes[min(self.lane_idx, len(lanes) - 1)]
        hold_speed(v, self.target_speed / 3.6)  # target_speed is in km/h (ScriptedTargetPolicy)
        action = [self.steering_control(lane), 0.0]
        self.action_info["action"] = action
        return action


def hold_speed(vehicle, speed):
    h = vehicle.heading_theta
    vehicle.set_velocity([np.cos(h), np.sin(h)], speed)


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


class TaskStageObservation(StageObservation):
    """native_task: the 157 native values + one flag per goal, in the order of GOALS."""
    @property
    def observation_space(self):
        import gymnasium as gym
        n = super().observation_space.shape[0] + len(GOALS)
        return gym.spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

    def observe(self, vehicle):
        base = super().observe(vehicle)
        flags = np.zeros(len(GOALS))
        if self.env is not None and self.env.dw is not None:
            flags[GOALS.index(self.env.goal_type)] = 1.0
        return np.concatenate([base, flags]).astype(np.float32)


class SharedObservation(BaseObservation):
    """shared / shared_masked: the flat 81-value vector of shared_observation (read-only: never advances the hold)."""
    env = None  # set by StageEnv.get_single_observation

    @property
    def observation_space(self):
        import gymnasium as gym
        low, high = shared.space_bounds()
        return gym.spaces.Box(low, high, dtype=np.float32)

    def observe(self, vehicle):
        if self.env is None or self.env.dw is None:  # MetaDrive's reset(), before the target exists
            return np.zeros(shared.RAW_DIM, dtype=np.float32)
        return self.env.shared_vector(vehicle)


OBSERVATIONS = {"native": StageObservation, "native_task": TaskStageObservation, "shared": SharedObservation,
                "shared_masked": SharedObservation}
GOAL_CHOICES = GOALS + ("random",)
SUCCESS_PRESETS = ("legacy", "shared")
TARGET_LANES = ("stage", "middle")
MODE_DEFAULTS = dict(dw_goal="BACK", dw_geometry="legacy", dw_obs="native", dw_success="legacy",
                     dw_target_lane="stage")
SHARED_SUCCESS = dict(long_m=5.0, lat_m=1.8, speed_ms=2.0, hold_s=0.5, grace_s=0.3)
H2_WINDOW_M = HOLD_LONG_M  # H2's near-goal window: fixed, independent of the success preset
MAX_MAP_DRAWS = 50         # opt-in modes only: give up (loudly) instead of searching forever


def check_modes(config):
    """Validate the dw_* switches (missing = default); returns the complete mode dict."""
    m = {k: config.get(k, v) for k, v in MODE_DEFAULTS.items()}
    for key, allowed in (("dw_goal", GOAL_CHOICES), ("dw_geometry", GEOMETRIES), ("dw_obs", tuple(OBSERVATIONS)),
                         ("dw_success", SUCCESS_PRESETS), ("dw_target_lane", TARGET_LANES)):
        if m[key] not in allowed:
            raise ValueError(f"{key}={m[key]!r}; allowed: {allowed}")
    if m["dw_geometry"] == "legacy" and m["dw_goal"] != "BACK":
        raise ValueError(f"legacy geometry defines only BACK; dw_goal={m['dw_goal']} needs dw_geometry=shared")
    if m["dw_success"] == "shared" and config.get("lane_check", "body") != "body":
        raise ValueError("lane_check applies to the legacy success test only")
    if m["dw_target_lane"] == "middle" and config.get("stage") == "OT":
        raise ValueError("OT places the target relative to the ego's lane; dw_target_lane=middle is not defined")
    return m


class StageEnv(DynamicWaypointEnv):
    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(dict(agent_observation=StageObservation, map=MAP, stage="S1", method="R0", lane_check="body",
                           other_lane_keep=1.0, hw_start="behind", henry_cost_after=0, **MODE_DEFAULTS),
                      allow_add_new_key=True)
        return config

    def __init__(self, config=None):
        config = dict(config or {})
        config.setdefault("reward_variant", "R0")
        st = STAGES[config.get("stage", "S1")]
        if "lane_width" in st:  # MetaDrive only takes a lane width through map_config (then "map" must stay default)
            config.setdefault("map_config", dict(type="block_sequence", config=st["map"], lane_width=st["lane_width"],
                                                 lane_num=3))
            config.setdefault("store_map", True)  # one fixed road per env
        elif "map" in st:
            config.setdefault("map", st["map"])
        modes = check_modes(config)
        assert config.get("hw_start", "behind") in ("behind", "any"), config["hw_start"]
        config.setdefault("agent_observation", OBSERVATIONS[modes["dw_obs"]])
        super().__init__(config)
        self.goal_type = "BACK" if modes["dw_goal"] == "random" else modes["dw_goal"]
        self.henry_costs = not self.config["henry_cost_after"]
        self.frame, self.origin_s = None, None
        self.goal_stats = {g: collections.Counter() for g in GOALS}  # sampled / accepted / map draws / rejections
        self._rejections = collections.Counter()

    def get_single_observation(self):
        o = super().get_single_observation()
        if isinstance(o, SharedObservation):
            o.env = self
        return o

    # ------------------------------------------------------------------ modes
    @property
    def legacy_task(self):
        """True when every choice that affects episode sampling is the historical one."""
        c = self.config
        return c["dw_goal"] == "BACK" and c["dw_geometry"] == "legacy" and c["dw_target_lane"] == "stage"

    @property
    def uses_frame(self):
        c = self.config
        return (c["dw_geometry"] == "shared" or c["dw_success"] == "shared" or c["dw_obs"].startswith("shared")
                or c["method"] == "HW")

    @property
    def dt(self):
        return self.config["physics_world_step_size"] * self.config["decision_repeat"]

    @property
    def hold_required(self):
        return int(round(SHARED_SUCCESS["hold_s"] / self.dt)) if self.config["dw_success"] == "shared" else HOLD_TICKS

    @property
    def grace_ticks(self):
        return int(round(SHARED_SUCCESS["grace_s"] / self.dt)) if self.config["dw_success"] == "shared" else 0

    def _fixed_goal(self):
        goal = self.config["dw_goal"]
        if goal == "random":
            raise ValueError("dw_goal=random: pass the episode's goal explicitly (propose_dw(..., goal=...))")
        return goal

    def spec_goal(self, spec):
        """The goal of a saved episode. Specs without goal_type are historical BACK episodes."""
        configured = self.config["dw_goal"]
        goal = spec.get("goal_type")
        if goal is None:
            if configured != "BACK":
                raise ValueError(f"episode spec has no goal_type; only dw_goal=BACK may replay it, not {configured}")
            return "BACK"
        if goal not in GOALS or (configured != "random" and goal != configured):
            raise ValueError(f"episode spec goal_type={goal!r} does not match dw_goal={configured}")
        return goal

    def live_waypoint(self):
        if self.config["dw_geometry"] == "legacy":
            return super().live_waypoint()
        t = self.target()
        if t is None:
            return Waypoint(False, "target_missing")
        lane = t.lane
        if lane is None:
            return Waypoint(False, "target_off_lane")
        route = list(t.navigation.checkpoints) if t.navigation is not None else None
        return goal_waypoint(self.current_map.road_network, lane, t.position, self.goal_type, route, "shared")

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

    def propose_dw(self, rng, map_seed, density, n=20, goal=None):
        """dw_env.propose_dw for one goal; outside the historical task every spec records its goal_type."""
        goal = goal or self._fixed_goal()
        if self.config["dw_goal"] != "random" and goal != self.config["dw_goal"]:
            raise ValueError(f"goal {goal} requested from an env configured for {self.config['dw_goal']}")
        self.goal_type = goal
        if self.config["stage"] == "HW":
            out = self._propose_highway(rng, n)
        else:
            out = super().propose_dw(rng, map_seed, density, n=n)
        return out if self.legacy_task else [dict(s, goal_type=goal) for s in out]

    def _propose_highway(self, rng, n):
        """Specs on the one fixed straight road of this env (map seed = start_seed): only the lanes and the target
        speed vary, all drawn from `rng`."""
        self.dw, self.target_id = None, None
        map_seed = int(self.config["start_seed"])
        base = self.propose(rng, map_seed, 0.0, 5.0, n=1)  # loads the map
        assert base, "no route on the HW road"
        rn = self.current_map.road_network
        route = [">", ">>"]
        while len(rn.graph.get(route[-1], {})) >= 1:
            ahead = [e for e in rn.graph[route[-1]] if not e.startswith("-")]
            if not ahead:
                break
            route.append(ahead[0])
        length = sum(rn.graph[a][b][0].length for a, b in zip(route[:-1], route[1:]))
        out = []
        start = "behind"
        if self.config["hw_start"] == "any":  # drawn once per call, so lane constraints do not skew the mix
            start = HW_STARTS[int(rng.integers(len(HW_STARTS)))]
        tries, limit = 0, n if start == "behind" else 20 * n  # slot starts reject some lane draws
        while len(out) < n and tries < limit:
            tries += 1
            lane = int(rng.integers(3))
            long = min(HW_SPAWN_LONG, rn.graph[route[0]][route[1]][lane].length - 1.0)
            spec = dict(map_seed=map_seed, blocks=base[0]["blocks"], spawn_lane_index=[route[0], route[1], lane],
                        spawn_longitude=round(float(long), 3), destination=route[-1], route=route,
                        route_length_m=round(float(length - long), 1), traffic_density=0.0, tolerance_m=5.0)
            t = self.place_target(rng, spec)
            if t is None:
                continue
            if start != "behind":
                if not 0 <= t["lane"] + HW_START_SLOTS[start][1] < 3:  # the car's lane has no such side
                    continue
                jitter = [round(float(rng.uniform(-j, j)), 3) for j in HW_START_JITTER]
                spec = dict(spec, start=dict(slot=start, dlong=jitter[0], dlat=jitter[1], dv=jitter[2]))
            out.append(dict(spec, target=t))
        return out

    def _place_in_slot(self, start):
        """Move the freshly spawned ego into a slot of the car and start the episode from there."""
        t = self.target()
        ahead, side = HW_START_SLOTS[start["slot"]]
        a, b, k = self.spec["target"]["road"][0], self.spec["target"]["road"][1], int(self.spec["target"]["lane"])
        lane = self.current_map.road_network.get_lane((a, b, k + side))
        # the HW road is straight, so a longitude before this segment extrapolates onto the one behind it
        s = float(self.spec["target"]["long"]) + ahead + start["dlong"]
        self.agent.set_position(lane.position(s, start["dlat"]))
        self.agent.set_heading_theta(lane.heading_theta_at(max(s, 0.0)))
        hold_speed(self.agent, t.speed + start["dv"])
        self.agent.last_position = self.agent.position
        self._init_dw()
        o = self.observations[next(iter(self.agents))]
        o.reset(self, self.agent)
        return o.observe(self.agent)

    def _spawn_target(self, t):
        if not STAGES[self.config["stage"]].get("constant_target"):
            return super()._spawn_target(t)
        tm = self.engine.traffic_manager
        v = tm.spawn_object(dw_env.DefaultVehicle, vehicle_config=dict(
            spawn_lane_index=(t["road"][0], t["road"][1], int(t["lane"])), spawn_longitude=float(t["long"]),
            destination=self.spec["destination"]))
        tm.add_policy(v.id, ConstantSpeedTarget, v, 0, lane_idx=int(t["lane"]),
                      target_speed_kmh=float(t["speed_kmh"]), change_at_tick=None, change_to=None)
        tm._traffic_vehicles.append(v)
        tm.respawn_lanes = tm._get_available_respawn_lanes(self.current_map)
        self.target_id = v.id
        hold_speed(v, float(t["speed_kmh"]) / 3.6)
        return v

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
        if st["lanes"] == "any":
            side = dict(LEFT=(1, len(lanes)), RIGHT=(0, len(lanes) - 1)).get(self.goal_type, (0, len(lanes)))
            lane_idx = int(rng.integers(*side))
        elif st["lanes"] == "same" or rng.random() < 0.5:
            lane_idx = ego_lane
        else:
            options = [i for i in (ego_lane - 1, ego_lane + 1) if 0 <= i < len(lanes)]
            lane_idx = int(options[rng.integers(len(options))])
        if self.config["dw_target_lane"] == "middle":
            lane_idx = len(lanes) // 2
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
        # a side goal needs a lane on that side of the target (checked after all random draws, never relabelled)
        if (self.goal_type == "LEFT" and lane_idx == 0) or (self.goal_type == "RIGHT" and lane_idx == len(lanes) - 1):
            self._rejections[f"no_{self.goal_type.lower()}_lane"] += 1
            return None
        return out

    def reset_to_spec(self, spec):
        self.goal_type = self.spec_goal(spec)  # before the parent reset: it spawns the target and builds the goal
        self.blocker_id, self.frame, self.origin_s = None, None, None
        obs, info = super().reset_to_spec(spec)
        speed = STAGES[self.config["stage"]].get("ego_speed")
        if speed:
            # MetaDrive's 80 km/h cap would stop the ego 1.5 - 4 m/s short of the reference's 25 m/s top speed
            self.agent.config["max_speed_km_h"] = STAGES[self.config["stage"]]["max_speed_kmh"]
            hold_speed(self.agent, speed)
            o = self.observations[next(iter(self.agents))]
            o.reset(self, self.agent)
            obs = o.observe(self.agent)
        if spec.get("start"):
            obs = self._place_in_slot(spec["start"])
        if self.config["method"] == "HW":
            # an ego that starts beside the car has not earned FRONT's reach-the-side bonus
            beside = (spec.get("start") or {}).get("slot") in ("LEFT", "RIGHT")
            self.dw.update(hw_prev=self._highway_potentials(), hw_side=beside)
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

    def episode_problem(self):
        """Why the episode just reset is unusable, or None."""
        if not self.dw["live"].valid:
            return self.dw["live"].reason
        if not self.spec.get("start") and self.clearance() < dw_env.MIN_CLEARANCE_M:  # slot starts are close on purpose
            return "ego_clearance"
        if self.target_clearance() < dw_env.TARGET_CLEARANCE_M:
            return "target_clearance"
        if self.config["dw_geometry"] == "shared" and self.shared_state(self.agent) is None:
            return "no_route_coordinates"
        return None

    def episode_ok(self):
        return self.episode_problem() is None

    def reset(self, *args, seed=None, **kwargs):
        rng = self._cond_rng
        start, num = self.config["start_seed"], self.config["num_scenarios"]
        goal = self.config["dw_goal"]
        if goal == "random":  # drawn ONCE per episode; infeasible scenarios are redrawn, the goal never is
            goal = GOALS[int(rng.integers(len(GOALS)))]
        stats = self.goal_stats[goal]
        stats["sampled"] += 1
        self._rejections = collections.Counter()
        draws = 0
        while True:
            if not self.legacy_task and draws >= MAX_MAP_DRAWS:
                raise RuntimeError(f"no feasible {goal} episode in {draws} map draws (stage "
                                   f"{self.config['stage']}); rejections {dict(self._rejections)}")
            draws += 1
            map_seed = int(seed) if seed is not None else int(start + rng.integers(num))
            density = float(rng.choice(STAGES[self.config["stage"]].get("densities", (0.0,))))
            for attempt, spec in enumerate(self.propose_dw(rng, map_seed, density, goal=goal)):
                obs, info = self.reset_to_spec(spec)
                problem = self.episode_problem()
                if problem is None:
                    self.spawn_resamples = attempt
                    info.update(self._episode_info())
                    stats["accepted"] += 1
                    stats["map_draws"] += draws
                    stats.update(self._rejections)
                    info.update(goal_map_draws=draws, goal_rejections=dict(self._rejections))
                    return obs, info
                self._rejections[problem] += 1
            self._rejections["map_without_accepted_spec"] += 1
            seed = None

    # ------------------------------------------------------------------ shared frame and observation
    def _init_dw(self):
        super()._init_dw()
        self.dw.update(gap=0, frame_invalid_ticks=0)
        if self.uses_frame:
            self.frame = RouteFrame(self.current_map.road_network, self.spec["route"])
            p = self.frame.locate(self.agent.position, self.agent.lane_index)
            self.origin_s = None if p is None else p.s

    def shared_state(self, vehicle):
        t = self.target()
        others = [v for v in self.engine.get_objects().values() if isinstance(v, BaseVehicle) and v is not vehicle]
        return shared.extract_state(self.frame, vehicle, t, self.dw["live"], self.origin_s, others)

    def shared_vector(self, vehicle):
        d = self.dw
        time_left = 1.0 - d["tick"] / self.config["horizon"]
        task = shared.TaskContext(self.goal_type, bool(d["success"]), d["hold"] / self.hold_required, time_left)
        st = self.shared_state(vehicle) if d["invalid"] is None else None
        return shared.encode(st, task, mask_navigation=self.config["dw_obs"] == "shared_masked")

    def goal_errors(self, vehicle):
        """(goal minus ego along the goal lane, goal minus ego across it (+ right), ego speed minus target speed),
        in the route frame when one is in use, else in the goal lane's own frame. None without a valid goal."""
        d, t = self.dw, self.target()
        if d is None or not d["live"].valid or t is None:
            return None
        if self.uses_frame:
            st = self.shared_state(vehicle)
            if st is None:
                return None
            return st.slot_long, st.goal_y - st.ego.y, vehicle.speed - t.speed
        dl, lat, _, _ = self._goal_frame(d["live"], vehicle)
        return -dl, -lat, vehicle.speed - t.speed

    def _failed(self, v):
        return bool(self._is_out_of_road(v) or v.crash_vehicle or v.crash_object or v.crash_sidewalk
                    or v.crash_building)

    def _shared_hold(self, before):
        """The HighwayEnv hold state machine (DynamicGoalHighwayEnv.step), replacing the legacy counter this tick."""
        d = self.dw
        hold, success, success_tick, overshoot = before
        failed = self._failed(self.agent)
        live_ok = d["live"].valid and d["invalid"] is None
        errors = self.goal_errors(self.agent) if live_ok else None
        ok = None if errors is None else self._shared_checks(errors)
        inside = bool(not failed and ok is not None and all(ok.values()))
        if inside:
            hold, d["gap"] = hold + 1, 0
        else:
            d["gap"] += 1
            if failed or not live_ok or d["gap"] > self.grace_ticks:  # grace keeps the count, never adds to it
                hold = 0
        if failed:  # a collision / off-road tick can never be a success
            success, success_tick = False, None
        elif inside and hold >= self.hold_required and not success:
            success, success_tick = True, d["tick"]
        d.update(hold=hold, success=success, success_tick=success_tick)
        if errors is not None:
            width = self.current_map.road_network.get_lane(d["live"].lane_index).width
            d["overshoot_ticks"] = overshoot + int(errors[0] < -SHARED_SUCCESS["long_m"] and abs(errors[1]) <= width)
            d["in_region_ever"] = d["in_region_ever"] or (ok["along"] and ok["lane"])
        else:
            d["overshoot_ticks"] = overshoot

    @staticmethod
    def _shared_checks(errors):
        es, ey, dv = errors
        return dict(along=bool(abs(es) < SHARED_SUCCESS["long_m"]), lane=bool(abs(ey) < SHARED_SUCCESS["lat_m"]),
                    speed=bool(abs(dv) <= SHARED_SUCCESS["speed_ms"]))

    # ------------------------------------------------------------------ goal: live every tick
    def _update_dw(self):
        d = self.dw
        use_shared = self.config["dw_success"] == "shared"
        before = (d["hold"], d["success"], d["success_tick"], d["overshoot_ticks"])
        super()._update_dw()
        bl = self.blocker()
        if bl is not None and bl.lane is not None:
            e_long, _ = bl.lane.local_coordinates(self.agent.position)
            b_long, _ = bl.lane.local_coordinates(bl.position)
            d["passed_blocker"] = d.get("passed_blocker", False) or e_long > b_long + 5.0
        if d["live"].valid:
            d["held"] = d["live"]
        if self.uses_frame and d["live"].valid and self.shared_state(self.agent) is None:
            d["frame_invalid_ticks"] += 1
        if use_shared:
            self._shared_hold(before)
        elif self.config["lane_check"] == "centre" and d["live"].valid and d["invalid"] is None:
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
        if self.config["dw_success"] == "shared":  # three checks, no heading / body / distance test
            errors = self.goal_errors(vehicle)
            return dict(along=False, lane=False, speed=False) if errors is None else self._shared_checks(errors)
        dl, lat, dh, width = self._goal_frame(d["live"], vehicle)
        half_w = getattr(vehicle, "WIDTH", 1.85) / 2
        lane_ok = (abs(lat) <= width / 2) if self.config["lane_check"] == "centre" else (abs(lat) + half_w <= width / 2)
        dist = float(np.hypot(dl, lat))
        return dict(along=abs(dl) <= HOLD_LONG_M and dist <= HOLD_LONG_M + width, lane=lane_ok,
                    heading=abs(dh) <= HOLD_HEADING_RAD, speed=abs(vehicle.speed - t.speed) <= HOLD_SPEED_MS)

    def goal_features(self, vehicle):
        out = super().goal_features(vehicle)
        out[6] = 0.0  # update phase: the goal is refreshed every tick now
        if self.dw is not None and self.config["dw_success"] == "shared":
            out[14] = min(1.0, self.dw["hold"] / self.hold_required)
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
        out.update(goal_type=self.goal_type, success_preset=self.config["dw_success"],
                   hold_required=self.hold_required, hold_gap=self.dw["gap"],
                   frame_invalid_ticks=self.dw["frame_invalid_ticks"])
        return out

    # ------------------------------------------------------------------ reward
    def _highway_potentials(self):
        """(straight-line distance to the goal, reference route cost), or None without a valid goal."""
        st = self.shared_state(self.agent) if self.dw["live"].valid else None
        if st is None:
            return None
        return self._dist(self.dw["live"]), shared.route_cost(st, self.goal_type)

    def _highway_reward(self, vehicle_id):
        """method HW: the reference reward, per tick. Off-road counts as a collision (it cannot happen there)."""
        v, w = self.agents[vehicle_id], HW_REWARD
        self._update_dw()
        d = self.dw
        failed = self._failed(v)
        live_ok = d["live"].valid and d["invalid"] is None
        checks = self._checks(v) if live_ok else None
        now = self._highway_potentials() if live_ok else None
        prev = d["hw_prev"]
        parts = dict(goal=w["goal"] * float(d["success"]), collision=-w["collision"] * float(failed),
                     time=-w["time"], hold=w["hold"] * float(not failed and checks is not None and all(checks.values())),
                     progress=0.0, route_progress=0.0, front_side=0.0, timeout=0.0)
        if now is not None and prev is not None:
            parts["progress"] = w["progress"] * (prev[0] - now[0])
            parts["route_progress"] = w["route_progress"] * (prev[1] - now[1])
        if self.goal_type == "FRONT" and not d["hw_side"] and not failed and live_ok:
            st = self.shared_state(v)
            if (st is not None and abs(st.ego_lane - st.anchor_lane) == 1 and abs(st.lead) < HW_SIDE_LONG_M
                    and abs(st.ego.y - st.ego_lane * st.lane_width) < HW_SIDE_LAT_M):
                d["hw_side"] = True
                parts["front_side"] = w["front_side"]
        if live_ok and not d["success"] and not failed and self.episode_lengths[vehicle_id] >= self.config["horizon"]:
            parts["timeout"] = -w["timeout"]
        d["hw_prev"] = now
        reward = float(sum(parts.values()))
        info = dict(step_reward=reward, reward_parts=parts, route_completion=v.navigation.route_completion)
        return reward, info

    def set_henry_costs(self, on):
        """method HENRY: pay the collision and time costs (False: success only)."""
        self.henry_costs = bool(on)

    def _henry_reward(self, vehicle_id):
        v, w = self.agents[vehicle_id], HENRY_REWARD
        self._update_dw()
        cost = float(self.henry_costs)
        parts = dict(goal=w["goal"] * float(self.dw["success"]),
                     collision=-w["collision"] * cost * float(self._failed(v)), time=-w["time"] * cost)
        reward = float(sum(parts.values()))
        info = dict(step_reward=reward, reward_parts=parts, route_completion=v.navigation.route_completion)
        return reward, info

    def reward_function(self, vehicle_id):
        if self.config["method"] == "R0" or self.dw is None:
            return super().reward_function(vehicle_id)
        if self.config["method"] == "HW":
            return self._highway_reward(vehicle_id)
        if self.config["method"] == "HENRY":
            return self._henry_reward(vehicle_id)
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
            near_long = H2_WINDOW_M if c["method"] == "H2" else NEAR_LONG_M
            if abs(dl) <= near_long and abs(lat) <= lane.width:
                ok = self._checks(v)
                bonus = NEAR_BONUS * sum(ok.values()) / len(ok)  # 4 checks (legacy) or 3 (shared success)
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
