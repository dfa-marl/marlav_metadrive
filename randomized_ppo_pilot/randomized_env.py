"""Randomized REACH environment for the one-seed pilot.

Same task definition as static_goal_traffic/ (MetaDriveEnv default reward, 259-dim LidarStateObservation,
continuous [steering, throttle/brake] applied by EnvInputPolicy, 300-step horizon). Only the *conditions* are
randomized at every reset:

  map          MetaDrive procedural map, 3 blocks, new procedural seed every episode. Block types are restricted
               through MetaDrive's own `block_dist_config` key: MetaDrive's v2 block weights with ramps and
               roundabouts set to 0 (straight, curve, 4-way and T intersections remain, same relative weights).
  spawn/dest   random socket road + lane + longitude, destination = a block-socket road reachable from it. Uses the
               verified helpers from expert_policy_baseline/evaluate_expert.py (road-graph BFS identical to MetaDrive
               navigation); the route MetaDrive's navigation computes is asserted to equal the sampled one.
               Routes shorter than 80 m (as before) or longer than 250 m (not drivable in the unchanged 30 s
               horizon at ~30 km/h average) are rejected.
  tolerance    arrival window +-2.5 m or +-5 m around the end of the final lane (MetaDrive's value is 5 m).
               Implemented by overriding the one method MetaDrive uses for both the success reward and the success
               termination; the reward value itself (+10) is untouched.
  traffic      density 0.0 / 0.1 / 0.2 / 0.3, traffic mode fixed to "respawn". Trigger mode (used by the fixed
               experiment) cannot be used with random spawns: its vehicles only start when the ego drives through
               the blocks in order from the map start, so a mid-map spawn leaves all traffic parked (verified in
               expert_policy_baseline). Respawn spawns can put a car on the ego, so spawns closer than 10 m to any
               vehicle are re-sampled (same rule as the expert evaluation).
"""
import os
import sys

import numpy as np

from metadrive import MetaDriveEnv
from metadrive.component.algorithm.blocks_prob_dist import PGBlockDistConfig
from metadrive.constants import DEFAULT_AGENT
from metadrive.manager.traffic_manager import TrafficMode

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "expert_policy_baseline"))
from evaluate_expert import other_vehicles, path_length, route_to, socket_roads  # noqa: E402

DENSITIES = (0.0, 0.1, 0.2, 0.3)
TOLERANCES_M = (2.5, 5.0)
MIN_ROUTE_M, MAX_ROUTE_M = 80.0, 250.0
MIN_CLEARANCE_M = 10.0
TRAIN_START_SEED, TRAIN_NUM_MAPS = 0, 5000  # training maps: procedural seeds 0..4999
TEST_START_SEED, TEST_NUM_MAPS = 100_000, 50  # held-out test maps: seeds 100000..100049 (never trained on)
DEFAULT_SPAWN = (">", ">>", 0)

_ALLOWED = ("Curve", "Straight", "StdInterSection", "StdTInterSection")
_V2 = PGBlockDistConfig.BLOCK_TYPE_DISTRIBUTION_V2
_TOTAL = sum(v for k, v in _V2.items() if k in _ALLOWED)


class StableBlockDist(PGBlockDistConfig):
    """MetaDrive's v2 block distribution with every block except S, C, X, T set to 0, renormalised
    (Curve 0.43, Straight 0.14, 4-way 0.21, T 0.21)."""
    BLOCK_TYPE_DISTRIBUTION_V2 = {k: (v / _TOTAL if k in _ALLOWED else 0.0) for k, v in _V2.items()}


class RandomizedGoalEnv(MetaDriveEnv):
    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(
            dict(
                map=3,
                block_dist_config=StableBlockDist,
                num_scenarios=TRAIN_NUM_MAPS,
                start_seed=TRAIN_START_SEED,
                traffic_density=0.0,
                traffic_mode=TrafficMode.Respawn,
                random_traffic=True,
                # MetaDrive caches every generated map by default (~5 MB each). With a new map every episode this
                # grew each Ray worker by GBs and stalled training (first run, logs/train_aborted_v1_stalls.log).
                store_map=False,
                random_spawn_lane_index=False,
                horizon=300,  # unchanged from the fixed experiment
                log_level=50,
                randomization_seed=None,  # seeds the per-episode condition sampler
                agent_configs={
                    DEFAULT_AGENT: dict(use_special_color=True, spawn_lane_index=DEFAULT_SPAWN, destination=None)
                },
            ),
            allow_add_new_key=True,
        )
        return config

    def __init__(self, config=None):
        super().__init__(config)
        self._cond_rng = np.random.default_rng(self.config["randomization_seed"])
        self.arrive_tolerance_m = 5.0
        self.spec = None
        self.spawn_resamples = 0

    # ------------------------------------------------------------------ success test (tolerance only)
    def _is_arrive_destination(self, vehicle):
        """MetaDriveEnv._is_arrive_destination with the hard-coded 5 m replaced by the episode's tolerance."""
        nav = vehicle.navigation
        tol = self.arrive_tolerance_m
        long, lat = nav.final_lane.local_coordinates(vehicle.position)
        return (nav.final_lane.length - tol < long < nav.final_lane.length + tol) and (
            nav.get_current_lane_width() / 2 >= lat >= (0.5 - nav.get_current_lane_num()) * nav.get_current_lane_width()
        )

    # ------------------------------------------------------------------ condition sampling
    def _apply(self, spec):
        agent = self.config["agent_configs"][DEFAULT_AGENT]
        agent["spawn_lane_index"] = tuple(spec["spawn_lane_index"])
        agent["spawn_longitude"] = float(spec["spawn_longitude"])
        agent["destination"] = spec["destination"]
        self.config["traffic_density"] = float(spec["traffic_density"])  # read by the traffic manager at reset
        self.arrive_tolerance_m = float(spec["tolerance_m"])

    def propose(self, rng, map_seed, density, tolerance, n=20, max_tries=200):
        """Load map `map_seed` (no traffic) and return up to n random (spawn, destination) specs with a valid route.

        Returns a list (not a generator): with store_map=False the map object is destroyed on the next reset."""
        self._apply(dict(spawn_lane_index=DEFAULT_SPAWN, spawn_longitude=0.0, destination=None,
                         traffic_density=0.0, tolerance_m=5.0))
        super().reset(seed=map_seed)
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

    def reset_to_spec(self, spec):
        """Reset into exactly this episode; checks that MetaDrive's navigation route equals the sampled route."""
        self._apply(spec)
        obs, info = super().reset(seed=spec["map_seed"])
        nav = self.agent.navigation
        assert list(nav.checkpoints) == list(spec["route"]), (nav.checkpoints, spec["route"])
        assert tuple(self.agent.lane_index) == tuple(spec["spawn_lane_index"]), self.agent.lane_index
        self.spec = spec
        info.update(self._episode_info())
        return obs, info

    def clearance(self):
        ego = np.asarray(self.agent.position)
        return min([np.linalg.norm(np.asarray(v.position) - ego) for v in other_vehicles(self)] + [np.inf])

    def reset(self, *args, seed=None, **kwargs):
        rng = self._cond_rng
        start, num = self.config["start_seed"], self.config["num_scenarios"]
        while True:
            map_seed = int(seed) if seed is not None else int(start + rng.integers(num))
            density = float(rng.choice(DENSITIES))
            tolerance = float(rng.choice(TOLERANCES_M))
            for attempt, spec in enumerate(self.propose(rng, map_seed, density, tolerance)):
                obs, info = self.reset_to_spec(spec)
                if self.clearance() >= MIN_CLEARANCE_M:
                    self.spawn_resamples = attempt
                    info.update(self._episode_info())
                    return obs, info
            seed = None  # no valid spawn on this map: draw another map

    def step(self, actions):
        obs, reward, terminated, truncated, info = super().step(actions)
        info.update(self._episode_info())
        return obs, reward, terminated, truncated, info

    def _episode_info(self):
        s = self.spec
        return dict(map_seed=s["map_seed"], blocks=s["blocks"], traffic_density_ep=s["traffic_density"],
                    tolerance_m=s["tolerance_m"], route_length_m=s["route_length_m"],
                    destination_node=s["destination"], spawn_lane="|".join(map(str, s["spawn_lane_index"])),
                    spawn_resamples=self.spawn_resamples)
