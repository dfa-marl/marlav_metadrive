"""Randomized REACH env with the full-state observation of static_goal_traffic_full_state/, made map-independent.

Same 137-value layout, same features, same scaling as FullStateObservation. Only the parts that were hard-coded to
map "X" are computed from the current map instead:

  on_approach / in_junction / on_exit   junction roads = the internal roads of every intersection block (X, T) of
        the current map; entry nodes = their start nodes, exit nodes = their end nodes. On map X this gives exactly
        the original ENTRY_NODES / EXIT_NODES (checked by validate_fullstate.py).
  route_east / north / south / west     direction of a vehicle's final route lane (heading at its end) relative to
        the ego's spawn heading, as forward / left / right / back. On map X (ego spawns heading east) this equals
        the original east / north / south / west one-hot.
  traffic slots                         still 6 slots. A vehicle keeps its slot while it is among the 6 nearest;
        freed slots go to the nearest newcomers. At reset the 6 nearest are ordered by spawn position (original
        rule). With <= 6 vehicles and no respawns (map X, trigger traffic) this is exactly the original assignment.
  ego x, y                              the only changed definition: position relative to the midpoint of spawn and
        destination, in the spawn-heading frame, same scale (80 m, 70 m). The original used map X's fixed centre.

Everything else (reward, action, horizon, randomization, PPO) is the randomized LiDAR pilot unchanged.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "static_goal_traffic_full_state"))
import full_state_env as fs  # noqa: E402
from metadrive.component.vehicle.base_vehicle import BaseVehicle  # noqa: E402
from randomized_env import RandomizedGoalEnv  # noqa: E402

INTERSECTION_IDS = ("X", "T")


def junction_nodes(current_map):
    entry, exit_ = set(), set()
    for b in current_map.blocks:
        if b.ID not in INTERSECTION_IDS:
            continue
        socks = set()
        for s in b.get_socket_list():
            for r in (s.positive_road, s.negative_road):
                socks.add((r.start_node, r.end_node))
        for a in b.block_network.graph:
            for c in b.block_network.graph[a]:
                if (a, c) not in socks:
                    entry.add(a)
                    exit_.add(c)
    return frozenset(entry), frozenset(exit_)


def direction_bin(angle):
    """Angle relative to the reference heading -> 0 forward, 1 left, 2 right, 3 back (original east/north/south/west
    order for an ego heading east)."""
    a = (angle + np.pi) % (2 * np.pi) - np.pi
    if abs(a) <= np.pi / 4:
        return 0
    if abs(a) >= 3 * np.pi / 4:
        return 3
    return 1 if a > 0 else 2


class PortableFullStateObservation(fs.FullStateObservation):
    def reset(self, env, vehicle=None):
        vehicle = vehicle if vehicle is not None else env.agent
        self._map_key = None
        self._ref_heading = float(vehicle.heading_theta)
        nav = vehicle.navigation
        self._ref_pos = (np.asarray(vehicle.position, dtype=float) + self._destination_center(nav)) / 2.0
        others = self._others(vehicle)
        others.sort(key=lambda v: np.linalg.norm(np.asarray(v.position) - np.asarray(vehicle.position)))
        keep = others[:fs.NUM_SLOTS]

        def spawn_key(v):
            lane = v.config["spawn_lane_index"]
            return (str(lane[0]), str(lane[1]), int(lane[2]), float(v.config["spawn_longitude"]))

        names = [v.name for v in sorted(keep, key=spawn_key)]
        self.slot_names = names + [None] * (fs.NUM_SLOTS - len(names))

    def _others(self, vehicle):
        return [o for o in self.engine.get_objects().values() if isinstance(o, BaseVehicle) and o is not vehicle]

    def _update_slots(self, vehicle):
        pos = np.asarray(vehicle.position, dtype=float)
        others = self._others(vehicle)
        others.sort(key=lambda v: np.linalg.norm(np.asarray(v.position) - pos))
        nearest = [v.name for v in others[:fs.NUM_SLOTS]]
        slots = [n if n in nearest else None for n in self.slot_names]
        for n in nearest:
            if n not in slots:
                slots[slots.index(None)] = n
        self.slot_names = slots

    def _junction(self):
        m = self.engine.current_map
        if self._map_key is not m:
            self._map_key = m
            self._entry, self._exit = junction_nodes(m)
        return self._entry, self._exit

    def _lane_relation(self, lane_index):
        entry, exit_ = self._junction()
        start, end = lane_index[0], lane_index[1]
        return [float(end in entry), float(start in entry and end in exit_), float(start in exit_)]

    def observe(self, vehicle):
        self._update_slots(vehicle)
        heading = vehicle.heading_theta
        pos, vel = np.asarray(vehicle.position, dtype=float), np.asarray(vehicle.velocity, dtype=float)
        lane = vehicle.lane
        long, lat = lane.local_coordinates(pos)
        nav = vehicle.navigation
        dest = self._destination_center(nav)
        rel = fs.ego_frame(pos - self._ref_pos, self._ref_heading)
        ego = [
            *(rel / fs.MAP_HALF),
            *(vel / fs.VEL_SCALE),
            vehicle.speed / fs.VEL_SCALE,
            np.sin(heading),
            np.cos(heading),
            vehicle.steering,
            long / max(lane.length, 1e-6),
            lat / lane.width,
            *self._lane_relation(lane.index),
            *(fs.ego_frame(dest - pos, heading) / fs.DIST_SCALE),
            nav.route_completion,
        ]
        slots = []
        for v in self.slot_vehicles():
            if v is None:
                slots += [0.0] * len(fs.SLOT_FEATURES)
                continue
            p, u = np.asarray(v.position, dtype=float), np.asarray(v.velocity, dtype=float)
            dh = v.heading_theta - heading
            route = [0.0] * 4
            vnav = getattr(v, "navigation", None)
            if vnav is not None and getattr(vnav, "checkpoints", None):
                fl = vnav.final_lane
                route[direction_bin(fl.heading_theta_at(fl.length) - self._ref_heading)] = 1.0
            slots += [
                1.0,
                *(fs.ego_frame(p - pos, heading) / fs.POS_SCALE),
                *(fs.ego_frame(u - vel, heading) / fs.REL_VEL_SCALE),
                v.speed / fs.VEL_SCALE,
                np.sin(dh),
                np.cos(dh),
                np.linalg.norm(p - pos) / fs.DIST_SCALE,
                *self._lane_relation(v.lane_index),
                float(v.lane_index[:2] == lane.index[:2]),
                *route,
            ]
        self.raw = np.concatenate([self.state_obs.observe(vehicle), np.asarray(ego + slots, dtype=float)])
        return np.clip(self.raw, -1.0, 1.0).astype(np.float32)


class RandomizedFullStateEnv(RandomizedGoalEnv):
    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(dict(agent_observation=PortableFullStateObservation), allow_add_new_key=True)
        return config
