"""Check that the portable full-state observation equals the original one on the original task (map X).

Runs static_goal_traffic_full_state's env unchanged (map X, trigger traffic 0.2), computes the original
FullStateObservation and PortableFullStateObservation on every step, and reports the largest difference per
feature. Expected: 0 everywhere except ego x, y (indices 19, 20: redefined relative to spawn/destination).
Then resets the randomized full-state env 30 times and checks shape, range and that junction/route features fire.

    python randomized_ppo_pilot/validate_fullstate.py
"""
import json
import os

import numpy as np

from fullstate_random_env import PortableFullStateObservation, RandomizedFullStateEnv
import full_state_env as fs

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    env = fs.StaticGoalTrafficFullStateEnv(dict(spawn_seed=0, traffic_seed=0))
    env.reset()
    orig = env.full_state_obs
    env.seed_spawns(0)
    env.seed_traffic(0)
    port = PortableFullStateObservation(orig.config)
    names = [n for n, _ in orig.schema()]
    maxdiff = np.zeros(len(names))
    steps = 0
    rng = np.random.default_rng(0)
    try:
        for ep in range(10):
            env.reset()
            port.reset(env, env.agent)
            while True:
                a = np.array([rng.uniform(-0.2, 0.2), rng.uniform(0.2, 1.0)])
                o, _, term, trunc, _ = env.step(a)
                p = port.observe(env.agent)
                maxdiff = np.maximum(maxdiff, np.abs(o - p))
                steps += 1
                if term or trunc:
                    break
    finally:
        env.close()
    differing = {names[i]: round(float(maxdiff[i]), 4) for i in np.nonzero(maxdiff > 1e-6)[0]}
    print("steps compared:", steps, "| features that differ:", differing)

    renv = RandomizedFullStateEnv(dict(randomization_seed=7))
    stats = dict(resets=0, junction_steps=0, steps=0, slots_filled_max=0, route_bins=[0, 0, 0, 0])
    try:
        for ep in range(30):
            obs, info = renv.reset()
            assert obs.shape == (137, ) and np.all(np.abs(obs) <= 1.0)
            stats["resets"] += 1
            for _ in range(60):
                obs, _, term, trunc, _ = renv.step(np.array([0.0, 0.6]))
                stats["steps"] += 1
                stats["junction_steps"] += int(obs[19 + 11] > 0.5)
                slots = obs[35:].reshape(6, 17)
                stats["slots_filled_max"] = max(stats["slots_filled_max"], int(slots[:, 0].sum()))
                for s in slots:
                    if s[0] > 0.5:
                        stats["route_bins"][int(np.argmax(s[13:17]))] += 1
                if term or trunc:
                    break
    finally:
        renv.close()
    print("randomized env:", stats)
    with open(os.path.join(HERE, "results", "fullstate_validation.json"), "w") as f:
        json.dump(dict(map_x_steps_compared=steps, map_x_features_that_differ=differing, randomized=stats), f, indent=1)
