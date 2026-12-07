"""Record fixtures from the REAL HighwayEnv project code, for test_reference.py.

Not run by the tests. Needs a checkout of mgvillafane/Marlav_HighwayEnv at 4d3dc1757ea8 and an unpacked
highway-env 1.12.1 wheel (neither is installed in the project venv):

    $PY -I -B gen_reference_fixtures.py --reference <repo dir> --highway-env <unpacked wheel dir> --out hw_reference.json

The reference environment is put into random states (ego, anchor, up to 9 extra cars, every goal, terminal success)
and its own observation, in-slot test and slot error are stored together with the raw state. Hold-counter sequences
are recorded by driving the reference step() with a prescribed in-slot / collision pattern.
"""
import argparse
import json
import os
import sys
import types

import numpy as np

COMMIT = "4d3dc1757ea8"
SLOTS = ("front", "back", "left", "right")


def load_reference(repo, wheel):
    sys.path[:0] = [os.path.abspath(wheel), os.path.abspath(repo)]
    try:
        import stable_baselines3  # noqa: F401
    except ImportError:  # only its feature-extractor base class is referenced at import time
        for name in ("stable_baselines3", "stable_baselines3.common", "stable_baselines3.common.torch_layers"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["stable_baselines3.common.torch_layers"].CombinedExtractor = object
    package = types.ModuleType("task_wrapper")
    package.__path__ = [os.path.join(os.path.abspath(repo), "task_wrapper")]
    sys.modules["task_wrapper"] = package
    experiment = types.ModuleType("task_wrapper.experiment")
    experiment.sampling_goal_options = None
    sys.modules["task_wrapper.experiment"] = experiment
    import task_wrapper.wrapper as wrapper
    package.RelativeTask, package.SequentialTaskWrapper = wrapper.RelativeTask, wrapper.SequentialTaskWrapper
    from baseline_dynamic_waypoint import config
    from task_wrapper.mixed_goals import MixedGoalSampledTaskEnv
    from highway_env.vehicle.controller import ControlledVehicle
    with open(os.path.join(repo, "task_wrapper", "mixed_tasks.json")) as f:
        distribution = json.load(f)
    goal = dict(config.SINGLE_CAR_GOAL_CONFIG, **config.REWARD_GOAL_OVERRIDES["maneuver10"],
                task_distribution=distribution)
    env = MixedGoalSampledTaskEnv(dict(env_config=config.SINGLE_CAR_ENV_CONFIG, goal_config=goal,
                                       reward_weights=config.REWARD_PROFILES["maneuver10"]), fast_observation=False)
    return env, wrapper.RelativeTask, ControlledVehicle


def car(v):
    return dict(x=float(v.position[0]), y=float(v.position[1]), vx=float(v.velocity[0]), vy=float(v.velocity[1]),
                speed=float(v.speed), length=float(v.LENGTH), width=float(v.WIDTH), lane=int(v.lane_index[2]))


def place(v, x, y, speed, heading):
    v.position = np.array([x, y], dtype=np.float64)
    v.speed, v.heading = float(speed), float(heading)
    v.on_state_update()


def state_cases(env, RelativeTask, ControlledVehicle, n):
    rng = np.random.default_rng(5)
    env.reset(seed=3)
    out = []
    for i in range(n):
        base, hw = env.base, env.base.highway
        ego, anchor = hw.vehicle, base.anchor
        slot = SLOTS[i % 4]
        lane = int(rng.integers(1, 3) if slot == "left" else rng.integers(0, 2) if slot == "right" else rng.integers(3))
        ax = float(rng.uniform(400, 900))
        place(anchor, ax, 4.0 * lane, rng.uniform(5, 20), rng.uniform(-0.1, 0.1) if i % 3 == 0 else 0.0)
        close_behind = i % 5 == 0  # time-to-collision region
        merging = i % 7 == 0       # FRONT merge blend region
        if close_behind:
            ex, ey = ax - rng.uniform(1, 40), 4.0 * lane + rng.uniform(-2.5, 2.5)
        elif merging:
            ex, ey = ax + rng.uniform(5, 25), rng.uniform(0, 8)
        elif i % 11 == 0:
            ex, ey = ax - rng.uniform(200, 320), rng.uniform(-1, 9)  # anchor beyond perception range
        else:
            ex, ey = ax + rng.uniform(-60, 60), rng.uniform(-1, 9)
        place(ego, ex, ey, rng.uniform(5, 25), rng.uniform(-0.3, 0.3))
        ego.target_lane_index = ("0", "1", int(rng.integers(3)))
        extra = []
        for _ in range(int(rng.integers(0, 10)) if i % 2 else 0):
            v = ControlledVehicle(hw.road, np.array([ex + rng.uniform(-320, 320), 4.0 * int(rng.integers(3))]),
                                  0.0, float(rng.uniform(5, 25)))
            v.on_state_update()
            extra.append(v)
        hw.road.vehicles.extend(extra)
        env.task_index = 0
        env._activate(RelativeTask(1, slot))
        if i % 6 in (2, 3):  # around the slot, to exercise the success box and the speed tolerance
            gx, gy = base.goal_position
            ex = float(gx + rng.uniform(-6.5, 6.5))
            place(ego, ex, gy + rng.uniform(-2.2, 2.2), anchor.speed + rng.uniform(-2.8, 2.8), rng.uniform(-0.05, 0.05))
        base.episode_origin = np.array([ex - rng.uniform(0, 400), 0.0])
        base.hold_steps = int(rng.integers(0, base.hold_required + 1))
        hw.time = float(rng.uniform(0, 25))
        env.task_started_at = 0.0
        done = i % 13 == 12
        if done:
            env._current_task, env.task_index = None, env.task_count
        obs = env._observation()
        along, across = base.slot_error()
        out.append(dict(
            slot=slot.upper(), done=done, hold_steps=base.hold_steps, hold_required=base.hold_required,
            time_remaining=max(0.0, 1.0 - hw.time / env.timeout), ego=car(ego), anchor=car(anchor),
            requested_lane=int(ego.target_lane_index[2]), goal=[float(x) for x in base.goal_position],
            goal_lane=int(base.goal_lane), origin_x=float(base.episode_origin[0]),
            others=[car(v) for v in hw.road.vehicles if v is not ego],
            in_slot=bool(base.in_slot()), slot_error=[float(along), float(across)],
            route_cost=float(base.navigation_state()["route_cost"]),
            observation={k: np.asarray(v, dtype=np.float64).reshape(-1).tolist() for k, v in obs.items()}))
        for v in extra:
            hw.road.vehicles.remove(v)
    return out


def hold_cases(env, n):
    """Reference DynamicGoalHighwayEnv.step with a prescribed in-slot / collision pattern."""
    from baseline_dynamic_waypoint.environment import DynamicGoalHighwayEnv
    rng = np.random.default_rng(9)
    base = env.base
    fixed = [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 1, 1, 1], [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1],
             [0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1], [1, 1, 1, 1, "c"], [1, 1, "c0"]]
    out = []
    from task_wrapper import RelativeTask
    for i in range(n):
        env.reset(seed=100 + i)
        env._activate(RelativeTask(1, "back"))  # the default 0.5 s hold, 0.3 s grace
        if i < len(fixed):
            pattern = fixed[i]
        else:
            pattern = [int(rng.random() < 0.7) for _ in range(40)]
            if i % 4 == 0:
                pattern[int(rng.integers(3, 12))] = "c"
        place(base.anchor, base.highway.vehicle.position[0] + 300.0, base.anchor.position[1], 12.0, 0.0)
        base.anchor.target_speed = 12.0
        base.hold_steps = base.hold_gap_steps = 0
        steps = []
        for p in pattern:
            crash = isinstance(p, str)
            inside = p in (1, "c")
            base.highway.vehicle.crashed = crash
            base.in_slot = lambda value=inside: value
            _, _, terminated, truncated, info = DynamicGoalHighwayEnv.step(base, 1)
            steps.append(dict(inside=bool(inside), collision=crash, hold=int(base.hold_steps),
                              success=bool(info["is_success"])))
            if terminated or truncated:
                break
        del base.in_slot
        out.append(dict(required=int(base.hold_required), grace=int(base.hold_grace_steps), steps=steps))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--highway-env", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", type=int, default=156)
    a = ap.parse_args()
    env, RelativeTask, ControlledVehicle = load_reference(a.reference, a.highway_env)
    holds = hold_cases(env, 25)  # first: they run on the reference's own default hold (0.5 s)
    cases = state_cases(env, RelativeTask, ControlledVehicle, a.cases)
    with open(a.out, "w") as f:
        json.dump(dict(reference="mgvillafane/Marlav_HighwayEnv", commit=COMMIT, highway_env="1.12.1",
                       states=cases, holds=holds), f)
    print(len(cases), "states,", len(holds), "hold sequences ->", a.out)
