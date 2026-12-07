"""Goal geometry on hand-built road networks and on real procedural maps."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from stage_env import StageEnv  # noqa: E402  (puts the dynamic_waypoint module on sys.path)
from dynamic_waypoint import GOALS, goal_waypoint  # noqa: E402
from metadrive.component.lane.circular_lane import CircularLane  # noqa: E402
from metadrive.component.lane.straight_lane import StraightLane  # noqa: E402

W = 3.5


class Net:
    def __init__(self):
        self.graph = {}

    def add(self, a, b, lanes):
        for i, lane in enumerate(lanes):
            lane.index = (a, b, i)
        self.graph.setdefault(a, {})[b] = lanes
        self.graph.setdefault(b, {})
        return lanes

    def get_lane(self, index):
        return self.graph[index[0]][index[1]][index[2]]


def straight(x0, x1, y=0.0, n=3):
    """n parallel lanes; lane k sits k widths towards positive lane-local lateral (the right, as on MetaDrive maps)."""
    first = StraightLane([x0, y], [x1, y], width=W)
    out = [first]
    for k in range(1, n):
        out.append(StraightLane(first.position(0, k * W), first.position(first.length, k * W), width=W))
    return out


def curved(clockwise, radius=40.0, angle=np.pi / 2, n=3):
    first = CircularLane([0.0, 0.0], radius, 0.0, angle, clockwise, width=W)
    out = [first]
    for k in range(1, n):
        r = float(np.linalg.norm(np.asarray(first.position(0, k * W))))
        out.append(CircularLane([0.0, 0.0], r, 0.0, angle, clockwise, width=W))
    return out


def side_of(lane, long, point):
    """> 0 if `point` is physically left of the lane's driving direction (counter-clockwise of the heading)."""
    h = lane.heading_theta_at(long)
    d = np.asarray(point, float) - np.asarray(lane.position(long, 0.0), float)
    return float(np.cos(h) * d[1] - np.sin(h) * d[0])


def three_roads(length=30.0):
    net = Net()
    for i, (a, b) in enumerate((("a", "b"), ("b", "c"), ("c", "d"))):
        net.add(a, b, straight(i * length, (i + 1) * length))
    return net


def wp_at(net, road, lane, long, goal, route=None, geometry="shared"):
    L = net.graph[road[0]][road[1]][lane]
    return goal_waypoint(net, L, L.position(long, 0.0), goal, route, geometry)


class StraightGeometry(unittest.TestCase):
    def setUp(self):
        self.net = Net()
        self.net.add("a", "b", straight(0.0, 200.0))

    def test_offsets_and_lanes(self):
        expected = dict(FRONT=(1, 120.0), BACK=(1, 85.0), LEFT=(0, 100.0), RIGHT=(2, 100.0))
        target = self.net.get_lane(("a", "b", 1))
        for goal, (lane, long) in expected.items():
            wp = wp_at(self.net, "ab", 1, 100.0, goal)
            self.assertTrue(wp.valid, wp.reason)
            self.assertEqual(wp.lane_index, ("a", "b", lane), goal)
            self.assertAlmostEqual(wp.longitudinal, long, places=6)
            across = abs(target.local_coordinates(wp.position)[1])
            self.assertAlmostEqual(across, W if goal in ("LEFT", "RIGHT") else 0.0, places=6)
        self.assertGreater(side_of(target, 100.0, wp_at(self.net, "ab", 1, 100.0, "LEFT").position), 0)
        self.assertLess(side_of(target, 100.0, wp_at(self.net, "ab", 1, 100.0, "RIGHT").position), 0)

    def test_legacy_default_is_10_m_behind(self):
        wp = wp_at(self.net, "ab", 1, 100.0, "BACK", geometry="legacy")
        self.assertAlmostEqual(wp.longitudinal, 90.0)
        L = self.net.get_lane(("a", "b", 1))
        self.assertEqual(goal_waypoint(self.net, L, L.position(100.0, 0.0)), wp)

    def test_impossible_goals_are_reported_not_substituted(self):
        for lane, goal, reason in ((0, "LEFT", "no_left_lane"), (2, "RIGHT", "no_right_lane")):
            wp = wp_at(self.net, "ab", lane, 100.0, goal)
            self.assertEqual((wp.valid, wp.reason, wp.position), (False, reason, None))
        self.assertEqual(wp_at(self.net, "ab", 1, 190.0, "FRONT").reason, "no_successor_lane")
        self.assertEqual(wp_at(self.net, "ab", 1, 5.0, "BACK").reason, "no_same_lane_point_behind")
        L = self.net.get_lane(("a", "b", 1))
        self.assertEqual(goal_waypoint(self.net, L, (260.0, L.position(0, 0)[1]), "FRONT", geometry="shared").reason,
                         "invalid_longitudinal")

    def test_bad_requests_raise(self):
        with self.assertRaises(ValueError):
            wp_at(self.net, "ab", 1, 100.0, "FRONT", geometry="legacy")
        with self.assertRaises(ValueError):
            wp_at(self.net, "ab", 1, 100.0, "PASS")


class SegmentTransitions(unittest.TestCase):
    def test_front_and_back_cross_roads(self):
        net = three_roads()
        front = wp_at(net, "ab", 1, 25.0, "FRONT")
        self.assertEqual((front.lane_index, round(front.longitudinal, 6), front.roads_walked_back),
                         (("b", "c", 1), 15.0, -1))
        back = wp_at(net, "bc", 2, 5.0, "BACK")
        self.assertEqual((back.lane_index, round(back.longitudinal, 6), back.roads_walked_back), (("a", "b", 2), 20.0, 1))

    def test_ambiguity_needs_the_route(self):
        net = three_roads()
        net.add("b", "x", straight(30.0, 60.0, y=50.0))
        # make the branch continuous with a->b
        net.graph["b"]["x"] = straight(30.0, 60.0)
        for i, lane in enumerate(net.graph["b"]["x"]):
            lane.index = ("b", "x", i)
        self.assertEqual(wp_at(net, "ab", 1, 25.0, "FRONT").reason, "ambiguous_successor_lane")
        for end in ("c", "x"):
            self.assertEqual(wp_at(net, "ab", 1, 25.0, "FRONT", route=["a", "b", end]).lane_index, ("b", end, 1))
        self.assertEqual(wp_at(net, "ab", 1, 25.0, "FRONT", route=["a", "b", "zzz"]).reason,
                         "no_successor_lane_on_route")

    def test_ambiguous_predecessor(self):
        net = three_roads()
        net.add("y", "b", straight(0.0, 30.0))
        self.assertFalse(wp_at(net, "bc", 1, 5.0, "BACK").valid)
        self.assertTrue(wp_at(net, "bc", 1, 5.0, "BACK", route=["a", "b", "c"]).valid)

    def test_gap_between_roads(self):
        net = Net()
        net.add("a", "b", straight(0.0, 30.0))
        net.add("b", "c", straight(35.0, 65.0))
        self.assertEqual(wp_at(net, "ab", 1, 25.0, "FRONT").reason, "discontinuous_successor_lane")

    def test_traversal_is_bounded(self):
        net = Net()
        for i in range(15):
            net.add(str(i), str(i + 1), straight(float(i), float(i + 1)))
        self.assertEqual(wp_at(net, ("0", "1"), 1, 0.5, "FRONT").reason, "traversal_limit")


class CurvedGeometry(unittest.TestCase):
    def test_both_turn_directions(self):
        for clockwise in (True, False):
            net = Net()
            lanes = net.add("a", "b", curved(clockwise))
            target = lanes[1]
            s = target.length / 2
            for goal, sign, k in (("LEFT", 1, 0), ("RIGHT", -1, 2)):
                wp = wp_at(net, "ab", 1, s, goal)
                self.assertTrue(wp.valid, wp.reason)
                self.assertEqual(wp.lane_index[2], k)
                self.assertGreater(sign * side_of(target, s, wp.position), 0, f"{goal} clockwise={clockwise}")
                # level with the target: on the same radius line, one lane width away
                self.assertAlmostEqual(np.linalg.norm(np.asarray(wp.position) - np.asarray(target.position(s, 0))), W,
                                       places=4)
            for goal, offset in (("FRONT", 20.0), ("BACK", -15.0)):
                wp = wp_at(net, "ab", 1, s, goal)
                self.assertAlmostEqual(wp.longitudinal - s, offset, places=4)  # arc length along the target's lane
                self.assertAlmostEqual(abs(target.local_coordinates(wp.position)[1]), 0.0, places=4)

    def test_straight_into_curve(self):
        arc = curved(False)
        entry = np.asarray(arc[0].position(0, 0), float)
        h = arc[0].heading_theta_at(0)
        lead = StraightLane(entry - 30 * np.array([np.cos(h), np.sin(h)]), entry, width=W)
        net = Net()
        net.add("a", "b", [lead])
        net.add("b", "c", [arc[0]])
        wp = wp_at(net, "ab", 0, 25.0, "FRONT")
        self.assertTrue(wp.valid, wp.reason)
        self.assertEqual(wp.lane_index, ("b", "c", 0))
        self.assertAlmostEqual(wp.longitudinal, 15.0, places=4)


class ProceduralMaps(unittest.TestCase):
    """Real MetaDrive maps (curves, junctions): every valid goal is on the physically correct side and distance."""

    def test_all_lanes_of_several_maps(self):
        env = StageEnv(dict(stage="S5", randomization_seed=2, start_seed=0, num_scenarios=500))
        counts = {g: 0 for g in GOALS}
        try:
            for seed in range(6):
                env.reset(seed=seed)
                net = env.current_map.road_network
                for start, ends in net.graph.items():
                    for end, lanes in ends.items():
                        for i, lane in enumerate(lanes):
                            s = lane.length / 2
                            for goal in GOALS:
                                wp = goal_waypoint(net, lane, lane.position(s, 0), goal, None, "shared")
                                if goal == "LEFT" and i == 0 or goal == "RIGHT" and i == len(lanes) - 1:
                                    self.assertFalse(wp.valid)
                                    continue
                                if not wp.valid:
                                    self.assertIn(goal, ("FRONT", "BACK"), f"{lane.index} {goal} {wp.reason}")
                                    continue
                                counts[goal] += 1
                                if goal in ("LEFT", "RIGHT"):
                                    sign = 1 if goal == "LEFT" else -1
                                    self.assertGreater(sign * side_of(lane, s, wp.position), 2.5, f"{lane.index} {goal}")
                                else:
                                    got = np.linalg.norm(np.asarray(wp.position) - np.asarray(lane.position(s, 0)))
                                    limit = 20.0 if goal == "FRONT" else 15.0
                                    self.assertLessEqual(got, limit + 0.5)
                                    self.assertGreater(got, 0.75 * limit)
        finally:
            env.close()
        self.assertTrue(all(c > 20 for c in counts.values()), counts)


if __name__ == "__main__":
    unittest.main()
