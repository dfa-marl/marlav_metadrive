"""The shared observation without a simulator: layout and a hand-calculated straight-road case."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import shared_observation as so  # noqa: E402


def fixture(goal_s=140.0, goal_y=3.5, goal_lane=1, others=None):
    ego = so.Car(s=100.0, y=3.5, vx=15.0, vy=0.0, speed=15.0)
    anchor = so.Car(s=120.0, y=3.5, vx=10.0, vy=0.0, speed=10.0)
    return so.State(ego=ego, anchor=anchor, goal_s=goal_s, goal_y=goal_y, ego_lane=1, anchor_lane=1,
                    goal_lane=goal_lane, requested_lane=1, lanes=3, lane_width=3.5, lead=-20.0, slot_long=goal_s - 100.0,
                    origin_s=80.0, others=[anchor] if others is None else others)


TASK = so.TaskContext("FRONT", False, 0.4, 0.75)


class Layout(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual((so.RAW_DIM, so.FEATURE_DIM, so.TOKEN_INDEX), (81, 88, 2))
        low, high = so.space_bounds()
        self.assertEqual((low.shape, high.shape), ((81,), (81,)))
        self.assertTrue((low <= high).all())
        self.assertEqual(list(low[so.SLICES["vehicles"]][::5]), [0.0] * 7)


class HandCalculated(unittest.TestCase):
    def check(self, got, key, expected):
        np.testing.assert_allclose(got[key], expected, atol=1e-5, err_msg=key)

    def test_front(self):
        o = so.split(so.encode(fixture(), TASK))
        self.check(o, "achieved_goal", [20 / 200, 3.5 / 12])
        self.check(o, "desired_goal", [60 / 200, 3.5 / 12])
        self.check(o, "goal_delta", [0.2, 0.0])
        self.check(o, "active_task_token", [1])
        self.check(o, "anchor", [20 / 200, 0, -5 / 30, 0])
        self.check(o, "hold_progress", [0.4])
        # bumper gap 20 - 4.515 = 15.485 m closing at 5 m/s
        risk = 1 - (15.485 / 5) / 5
        self.check(o, "navigation", [0, 0, 0, 0, 20 / 60, -0.5, 40 / 60,
                                     -3.5 / 8,                       # FRONT: pass beside first; tie goes left
                                     0.0, 15 / 25,                   # preferred = 10 + clip(0.25 * 40, 5) = 15
                                     0, 1, (-20 - 10) / 60, 1, 1, risk])
        self.check(o, "passing_route", [0, 0])
        self.check(o, "slot", [1, 0, 0, 0, 0])
        self.check(o, "slot_error", [1.0, 0.0, -0.5])
        self.check(o, "task_budget", [0, 0.75])
        self.check(o, "task_progress", [0, 0, 0, 1, 0, 0])
        rows = np.zeros((7, 5))
        rows[0] = [1, 20 / 200, 3.5 / 12, 15 / 30, 0]
        rows[1] = [1, 20 / 200, 0, -5 / 30, 0]
        self.check(o, "vehicles", rows.reshape(-1))

    def test_left_and_right_signs(self):
        for goal, y, lane, sign, token in (("LEFT", 0.0, 0, -1, 3), ("RIGHT", 7.0, 2, 1, 4)):
            o = so.split(so.encode(fixture(goal_s=120.0, goal_y=y, goal_lane=lane), so.TaskContext(goal, False, 0, 1)))
            self.assertEqual(o["active_task_token"][0], token)
            self.check(o, "passing_route", [goal == "LEFT", goal == "RIGHT"])
            self.check(o, "task_progress", [0, 1, 0, 0, 0, 0])
            self.assertAlmostEqual(float(o["slot_error"][1]), sign * 3.5 / 4, places=5)
            self.assertAlmostEqual(float(o["navigation"][1]), sign * 0.5, places=5)
            self.assertAlmostEqual(float(o["navigation"][7]), sign * 3.5 / 8, places=5)
            self.check({"x": o["navigation"][10:13]}, "x", [0, 0, 0])  # merge fields are FRONT only

    def test_terminal(self):
        o = so.split(so.encode(fixture(), so.TaskContext("FRONT", True, 1.0, 0.3)))
        self.check(o, "active_task_token", [0])
        self.check(o, "task_budget", [1, 0])
        self.check(o, "task_progress", [0, 0, 0, 0, 1, 0])
        self.check(o, "slot", [1, 0, 0, 0, 0])

    def test_mask_removes_navigation_only(self):
        full, masked = so.encode(fixture(), TASK), so.encode(fixture(), TASK, mask_navigation=True)
        nav = so.SLICES["navigation"]
        self.assertTrue((masked[nav] == 0).all())
        self.assertTrue((full[nav] != 0).any())
        rest = np.ones(so.RAW_DIM, bool)
        rest[nav] = False
        np.testing.assert_array_equal(full[rest], masked[rest])

    def test_vehicle_rows_order_range_and_padding(self):
        ego_s = 100.0
        offsets = [150, -2, 30, -60, 9, 250, 90, -120, 45]  # 250 m is beyond perception; 9 candidates remain 8
        cars = [so.Car(ego_s + d, 3.5, 10.0, 0.0, 10.0) for d in offsets]
        rows = so.vehicle_rows(fixture(others=cars))
        np.testing.assert_allclose(rows[1:, 1] * 200, [-2, 9, 30, 45, -60, 90], atol=1e-4)
        empty = so.vehicle_rows(fixture(others=[]))
        self.assertTrue((empty[1:] == 0).all())

    def test_clipping_and_invalid_state(self):
        far = fixture(goal_s=900.0, others=[so.Car(105.0, 40.0, 90.0, 40.0, 99.0)])
        v = so.encode(far, TASK)
        low, high = so.space_bounds()
        self.assertTrue(np.isfinite(v).all() and (v >= low).all() and (v <= high).all())
        self.assertAlmostEqual(float(so.split(v)["desired_goal"][0]), 820 / 200, places=4)  # goal fields are unbounded
        o = so.split(so.encode(None, TASK))
        for key in ("achieved_goal", "desired_goal", "goal_delta", "anchor", "navigation", "slot_error", "vehicles"):
            self.assertTrue((o[key] == 0).all(), key)
        self.assertEqual(o["active_task_token"][0], 1)


if __name__ == "__main__":
    unittest.main()
