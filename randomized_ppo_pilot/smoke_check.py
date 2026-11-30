"""Smoke check: do maps, routes, destinations, traffic and tolerance really change between training resets?

Creates the training env with its training config (only the condition sampler is seeded, for a reproducible
listing), resets it 40 times, and writes results/smoke_randomization.csv plus counts of distinct values.

    python randomized_ppo_pilot/smoke_check.py
"""
import collections
import csv
import json
import os

from randomized_env import RandomizedGoalEnv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

if __name__ == "__main__":
    env = RandomizedGoalEnv(dict(randomization_seed=123))
    rows = []
    try:
        for ep in range(40):
            obs, info = env.reset()
            assert obs.shape == (259, ), obs.shape
            assert env.engine.get_policy(env.agent.id).__class__.__name__ == "EnvInputPolicy"
            rows.append(dict(reset=ep, map_seed=info["map_seed"], blocks=info["blocks"], spawn_lane=info["spawn_lane"],
                             destination=info["destination_node"], route_length_m=info["route_length_m"],
                             traffic_density=info["traffic_density_ep"],
                             n_traffic_vehicles=len(env.engine.traffic_manager._traffic_vehicles),
                             tolerance_m=info["tolerance_m"], spawn_resamples=info["spawn_resamples"]))
    finally:
        env.close()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "smoke_randomization.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = dict(
        resets=len(rows),
        distinct_maps=len({r["map_seed"] for r in rows}),
        distinct_block_sequences=len({r["blocks"] for r in rows}),
        distinct_spawn_destination_pairs=len({(r["map_seed"], r["spawn_lane"], r["destination"]) for r in rows}),
        route_length_m=[min(r["route_length_m"] for r in rows), max(r["route_length_m"] for r in rows)],
        density_counts=dict(collections.Counter(r["traffic_density"] for r in rows)),
        vehicles_range=[min(r["n_traffic_vehicles"] for r in rows), max(r["n_traffic_vehicles"] for r in rows)],
        tolerance_counts=dict(collections.Counter(r["tolerance_m"] for r in rows)),
        block_types_seen=sorted({c for r in rows for c in r["blocks"]}),
        consecutive_resets_with_same_map=sum(a["map_seed"] == b["map_seed"] for a, b in zip(rows, rows[1:])),
    )
    with open(os.path.join(OUT, "smoke_randomization_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
