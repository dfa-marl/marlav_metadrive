"""Evaluation conditions for MetaDrive's built-in PPO expert (REACH task).

Every condition is a plain ``MetaDriveEnv`` config with ``agent_policy`` set to the expert. Each condition changes
one factor relative to its parent (``parent`` field), so differences can be attributed. See README.md, section
"Evaluation design", for the reason behind every value here.
"""
import json
import os

import numpy as np

from metadrive.component.map.base_map import BaseMap
from metadrive.component.map.pg_map import MapGenerateMethod
from metadrive.examples import expert
from metadrive.manager.traffic_manager import TrafficMode
from metadrive.policy.expert_policy import ExpertPolicy

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
MEDIA = os.path.join(HERE, "media")

# ---------------------------------------------------------------- seeds
# Scenario seeds 10000..10099. _evaluate_expert.py (the script that produced the expert) trained/evaluated on
# GeneralizationRacing with num_scenarios=10000 starting at seed 0, so seeds >= 10000 avoid that range.
START_SEED = 10000
NUM_EPISODES = 100
EPISODE_SEEDS = list(range(START_SEED, START_SEED + NUM_EPISODES))
SMOKE_SEEDS = EPISODE_SEEDS[:5]

# ---------------------------------------------------------------- reference map
# Straight -> Curve -> 4-way intersection -> Straight. The last block has a single socket, so MetaDrive's default
# destination (a socket of the last block) is unique and the route goes straight through the intersection.
REF_BLOCKS = "SCXS"
REF_MAP_SEED = 0  # geometry (lengths, radius, angle) of the reference instance is generated once with this seed
REF_MAP_FILE = os.path.join(RESULTS, "ref_map_SCXS_seed0.json")

# Minimum remaining route length for sampled destinations (excludes targets reachable in a few seconds).
MIN_ROUTE_LENGTH_M = 80.0
# Random spawns closer than this (centre to centre) to a traffic vehicle at reset are re-sampled.
MIN_SPAWN_CLEARANCE_M = 10.0

# The action passed to env.step(). With agent_policy=ExpertPolicy it is ignored (see README, "Who drives?").
# Full brake is used on purpose: if MetaDrive ever applied it, the ego could not move and no episode could succeed.
DUMMY_ACTION = np.array([0.0, -1.0], dtype=np.float32)


class DeterministicExpertPolicy(ExpertPolicy):
    """Same network and weights as ExpertPolicy; returns the Gaussian mean instead of a sample.

    MetaDrive's expert() already supports ``deterministic=True`` (used by MetaDrive's own expert tests), but
    ExpertPolicy.act() calls expert(vehicle) with the default ``deterministic=False``. This subclass only changes
    that argument. No weights, std or observation are modified.
    """
    def act(self, agent_id=None):
        action = expert(self.control_object, deterministic=True)
        self.action_info["action"] = action
        return action


EXPERT_MODES = {
    "sampled": ExpertPolicy,  # MetaDrive's official ExpertPolicy, unchanged (samples from N(mean, std))
    "deterministic": DeterministicExpertPolicy,
}

# ---------------------------------------------------------------- conditions
REF = dict(map="ref_fixed", traffic_density=0.2, traffic_mode=TrafficMode.Trigger, spawn_dest="default")

CONDITIONS = {
    # A. reference
    "ref": dict(group="reference", parent=None, **REF,
                desc="Fixed SCXS map instance, default spawn/destination, density 0.2"),

    # B. maps (one factor: the map)
    "map_SCXS_geom": dict(group="maps", parent="ref", **{**REF, "map": "SCXS"},
                          desc="Same block sequence, geometry re-sampled per seed"),
    "map_CCC": dict(group="maps", parent="map_SCXS_geom", **{**REF, "map": "CCC"},
                    desc="Three curves (map of MetaDrive's expert test), geometry per seed"),
    "map_XTXTS": dict(group="maps", parent="map_SCXS_geom", **{**REF, "map": "XTXTS"},
                      desc="Intersections and T-junctions (MetaDrive's expert test map), geometry per seed"),
    "map_rORS": dict(group="maps", parent="map_SCXS_geom", **{**REF, "map": "rORS"},
                     desc="On-ramp, roundabout, off-ramp, straight; geometry per seed"),
    "map_random3": dict(group="maps", parent="map_SCXS_geom", **{**REF, "map": 3},
                        desc="MetaDrive default: 3 random blocks per seed (100 different maps)"),

    # B'. maps without traffic (one factor relative to density_0.0: the map) -> separates geometry from traffic
    **{f"{name}_d0": dict(group="maps_no_traffic", parent="density_0.0", **{**REF, "map": m, "traffic_density": 0.0},
                          desc=f"{desc}; no traffic")
       for name, m, desc in [("map_SCXS_geom", "SCXS", "SCXS, geometry per seed"),
                             ("map_CCC", "CCC", "Three curves"), ("map_XTXTS", "XTXTS", "Intersections/T-junctions"),
                             ("map_rORS", "rORS", "Ramps + roundabout"), ("map_random3", 3, "3 random blocks")]},

    # C. spawn / destination (one factor at a time)
    "dest_random": dict(group="spawn_dest", parent="ref", **{**REF, "spawn_dest": "random_dest"},
                        desc="Default spawn, destination sampled among reachable block-socket roads"),
    "ref_respawn": dict(group="spawn_dest", parent="ref", **{**REF, "traffic_mode": TrafficMode.Respawn},
                        desc="Control: reference with Respawn traffic (needed for mid-map spawns)"),
    "spawn_dest_random": dict(group="spawn_dest", parent="ref_respawn",
                              **{**REF, "traffic_mode": TrafficMode.Respawn, "spawn_dest": "random_spawn_dest"},
                              desc="Spawn and destination both sampled; destination reachable from spawn"),

    # D. traffic density (one factor: density; 0.2 is 'ref')
    "density_0.0": dict(group="density", parent="ref", **{**REF, "traffic_density": 0.0}, desc="No traffic"),
    "density_0.1": dict(group="density", parent="ref", **{**REF, "traffic_density": 0.1}, desc="Density 0.1"),
    "density_0.3": dict(group="density", parent="ref", **{**REF, "traffic_density": 0.3}, desc="Density 0.3"),
}

# Display order for tables and plots
ORDER = ["ref", "map_SCXS_geom", "map_CCC", "map_XTXTS", "map_rORS", "map_random3", "dest_random", "ref_respawn",
         "spawn_dest_random", "density_0.0", "density_0.1", "density_0.3", "map_SCXS_geom_d0", "map_CCC_d0",
         "map_XTXTS_d0", "map_rORS_d0", "map_random3_d0"]
DENSITY_LADDER = [("density_0.0", 0.0), ("density_0.1", 0.1), ("ref", 0.2), ("density_0.3", 0.3)]


def ensure_ref_map():
    """Generate the reference map instance once and store its block parameters (MetaDrive's own map meta data).

    Must be called in a process where no other MetaDrive engine is alive.
    """
    if os.path.exists(REF_MAP_FILE):
        with open(REF_MAP_FILE) as f:
            return json.load(f)
    from metadrive.envs.metadrive_env import MetaDriveEnv
    env = MetaDriveEnv(dict(map=REF_BLOCKS, num_scenarios=1, start_seed=REF_MAP_SEED, traffic_density=0.0,
                            log_level=50))
    try:
        env.reset(seed=REF_MAP_SEED)
        blocks = env.current_map.get_meta_data()[BaseMap.BLOCK_SEQUENCE]
    finally:
        env.close()
    os.makedirs(RESULTS, exist_ok=True)
    with open(REF_MAP_FILE, "w") as f:
        json.dump(blocks, f, indent=1)
    return blocks


def make_env_config(condition, mode, num_scenarios=NUM_EPISODES, start_seed=START_SEED):
    """Return the MetaDriveEnv config for a condition. Only keys that differ from MetaDrive defaults are set."""
    c = CONDITIONS[condition]
    cfg = dict(
        agent_policy=EXPERT_MODES[mode],
        num_scenarios=num_scenarios,
        start_seed=start_seed,
        traffic_density=c["traffic_density"],
        traffic_mode=c["traffic_mode"],
        log_level=50,
    )
    if c["map"] == "ref_fixed":
        # PG_MAP_FILE: MetaDrive builds the stored block parameters instead of sampling them from the seed, so the
        # geometry is identical for every episode seed while traffic and spawn lane still follow the seed.
        cfg["map_config"] = {BaseMap.GENERATE_TYPE: MapGenerateMethod.PG_MAP_FILE,
                             BaseMap.GENERATE_CONFIG: ensure_ref_map()}
    else:
        cfg["map"] = c["map"]
    if c["spawn_dest"] == "random_spawn_dest":
        # the spawn lane is chosen by our sampler, so MetaDrive must not re-randomise the lane index
        cfg["random_spawn_lane_index"] = False
    return cfg
