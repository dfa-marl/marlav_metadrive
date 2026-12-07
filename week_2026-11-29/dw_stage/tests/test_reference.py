"""Differential test against fixtures recorded from the real HighwayEnv project code (gen_reference_fixtures.py)."""
import json
import os
import sys
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from stage_env import StageEnv  # noqa: E402
import shared_observation as so  # noqa: E402

with open(os.path.join(HERE, "hw_reference.json")) as f:
    REF = json.load(f)


def to_state(c):
    def car(d):
        return so.Car(d["x"], d["y"], d["vx"], d["vy"], d["speed"], d["length"], d["width"])

    ego, anchor = car(c["ego"]), car(c["anchor"])
    return so.State(ego=ego, anchor=anchor, goal_s=c["goal"][0], goal_y=c["goal"][1], ego_lane=c["ego"]["lane"],
                    anchor_lane=c["anchor"]["lane"], goal_lane=c["goal_lane"], requested_lane=c["requested_lane"],
                    lanes=3, lane_width=4.0, lead=ego.s - anchor.s, slot_long=c["slot_error"][0],
                    origin_s=c["origin_x"], others=[car(d) for d in c["others"]])


class ReferenceObservation(unittest.TestCase):
    def test_every_field_matches_the_reference(self):
        self.assertEqual(sorted(REF["states"][0]["observation"]), [k for k, _ in so.LAYOUT])
        for i, c in enumerate(REF["states"]):
            task = so.TaskContext(c["slot"], c["done"], c["hold_steps"] / c["hold_required"], c["time_remaining"])
            ours = so.split(so.encode(to_state(c), task))
            for key, expected in c["observation"].items():
                np.testing.assert_allclose(ours[key], expected, atol=2e-5, err_msg=f"state {i} ({c['slot']}) {key}")

    def test_route_cost_matches_the_reference(self):
        for i, c in enumerate(REF["states"]):
            if not c["done"]:
                self.assertAlmostEqual(so.route_cost(to_state(c), c["slot"]), c["route_cost"], places=4, msg=f"state {i}")

    def test_fixtures_cover_the_branches(self):
        states = REF["states"]
        self.assertEqual({c["slot"] for c in states}, {"FRONT", "BACK", "LEFT", "RIGHT"})
        self.assertGreaterEqual(sum(c["done"] for c in states), 5)
        self.assertGreaterEqual(sum(c["in_slot"] for c in states), 10)
        nav = np.array([c["observation"]["navigation"] for c in states])
        self.assertTrue((nav[:, 15] > 0).any(), "no time-to-collision risk case")
        self.assertTrue(((nav[:, 10] > 0) & (nav[:, 10] < 1)).any(), "no FRONT merge blend case")
        rows = [sum(c["observation"]["vehicles"][::5]) for c in states]
        self.assertEqual((min(rows) <= 1, max(rows)), (True, 7))


class ReferenceSuccess(unittest.TestCase):
    def test_in_slot_matches(self):
        for i, c in enumerate(REF["states"]):
            errors = (c["slot_error"][0], c["slot_error"][1], c["ego"]["speed"] - c["anchor"]["speed"])
            self.assertEqual(all(StageEnv._shared_checks(errors).values()), c["in_slot"], f"state {i}: {errors}")

    def test_hold_state_machine_matches(self):
        for n, case in enumerate(REF["holds"]):
            self.assertEqual((case["required"], case["grace"]), (5, 3))
            env = hold_stub()
            for k, step in enumerate(case["steps"]):
                env.step(step["inside"] and not step["collision"], failed=step["collision"])
                self.assertEqual((env.dw["hold"], env.dw["success"]), (step["hold"], step["success"]),
                                 f"sequence {n}, tick {k}: {case['steps'][:k + 1]}")


def hold_stub(required=5, grace=3):
    """The parts of StageEnv that _shared_hold uses, with a prescribed in-slot / failure / goal-valid signal."""
    lane = types.SimpleNamespace(width=3.5)
    env = types.SimpleNamespace(
        hold_required=required, grace_ticks=grace, agent=None, now=(True, False),
        dw=dict(tick=0, hold=0, gap=0, success=False, success_tick=None, overshoot_ticks=0, in_region_ever=False,
                invalid=None, live=types.SimpleNamespace(valid=True, lane_index=("a", "b", 0))),
        current_map=types.SimpleNamespace(road_network=types.SimpleNamespace(get_lane=lambda i: lane)))
    env._failed = lambda v: env.now[1]
    env.goal_errors = lambda v: (0.0, 0.0, 0.0) if env.now[0] else (30.0, 0.0, 0.0)
    env._shared_checks = StageEnv._shared_checks

    def step(inside, failed=False, invalid=None):
        d = env.dw
        before = (d["hold"], d["success"], d["success_tick"], d["overshoot_ticks"])
        d["tick"] += 1
        env.now = (inside, failed)
        d["invalid"] = invalid
        d["live"].valid = invalid is None
        StageEnv._shared_hold(env, before)

    env.step = step
    return env


if __name__ == "__main__":
    unittest.main()
