"""Stage and method HW: the HighwayEnv-matched start conditions, reward and PPO preset."""
import collections
import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from stage_env import GOALS, HW_REWARD, HW_START_SLOTS, StageEnv, outcome  # noqa: E402
import train_stage as tr  # noqa: E402
sys.path.insert(0, HERE)
from test_env import put_in_goal  # noqa: E402

CFG = dict(stage="HW", method="HW", dw_goal="random", dw_geometry="shared", dw_obs="shared", dw_success="shared")


class StartConditions(unittest.TestCase):
    def test_start_states(self):
        env = StageEnv(dict(CFG, randomization_seed=4, start_seed=0, num_scenarios=1000))
        lanes = collections.defaultdict(set)
        try:
            for _ in range(80):
                obs, _ = env.reset()
                s, t = env.spec, env.target()
                self.assertEqual(env.agent.lane.width, 4.0)
                self.assertAlmostEqual(env.agent.speed, 20.0, delta=0.1)
                self.assertTrue(12.0 <= t.speed <= 18.0 + 1e-3, t.speed)
                along = s["target"]["long"] - s["spawn_longitude"]
                self.assertGreater(s["route_length_m"], 35 + 18 * 30 + 20)
                self.assertEqual(s["target"]["gap_m"], 35.0)
                lanes[env.goal_type].add(s["target"]["lane"])
                lanes["ego"].add(s["spawn_lane_index"][2])
                self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual({k: sorted(v) for k, v in lanes.items()},
                             dict(FRONT=[0, 1, 2], BACK=[0, 1, 2], LEFT=[1, 2], RIGHT=[0, 1], ego=[0, 1, 2]), along)
        finally:
            env.close()

    def test_target_keeps_its_speed_and_lane(self):
        env = StageEnv(dict(CFG, dw_goal="BACK", randomization_seed=1, start_seed=0, num_scenarios=1000))
        try:
            env.reset()
            if env.spec["target"]["lane"] == env.spec["spawn_lane_index"][2]:
                env.agent.set_position(env.current_map.road_network.get_lane(
                    (">", ">>", (env.spec["target"]["lane"] + 1) % 3)).position(1.0, 0.0))
            want = env.spec["target"]["speed_kmh"] / 3.6
            for _ in range(100):
                env.step([0.0, -0.2])
                t = env.target()
                self.assertAlmostEqual(t.speed, want, delta=0.1)
                self.assertLess(abs(t.lane.local_coordinates(t.position)[1]), 0.1)
        finally:
            env.close()


class Reward(unittest.TestCase):
    def run_env(self, goal, **extra):
        env = StageEnv(dict(CFG, dw_goal=goal, randomization_seed=2, start_seed=0, num_scenarios=1000, **extra))
        self.addCleanup(env.close)
        env.reset()
        return env

    def test_parts_add_up_and_timeout_is_paid_once_at_the_horizon(self):
        env = self.run_env("BACK", horizon=15)
        paid = []
        while True:
            _, r, term, trunc, info = env.step([0.0, -0.3])
            self.assertAlmostEqual(r, sum(info["reward_parts"].values()), places=6)
            self.assertAlmostEqual(info["reward_parts"]["time"], -HW_REWARD["time"])
            paid.append(info["reward_parts"]["timeout"])
            if term or trunc:
                break
        self.assertEqual((len(paid), paid[-1], sum(paid)), (15, -10.0, -10.0))

    def test_progress_and_route_terms_telescope(self):
        env = self.run_env("LEFT")
        first = env.dw["hw_prev"]
        total = np.zeros(2)
        for _ in range(20):
            *_, info = env.step([0.0, 0.0])
            total += [info["reward_parts"]["progress"], info["reward_parts"]["route_progress"]]
        last = env.dw["hw_prev"]
        np.testing.assert_allclose(total, [0.1 * (first[0] - last[0]), 0.5 * (first[1] - last[1])], atol=1e-6)

    def test_success_and_collision_values(self):
        from test_env import put_in_goal
        env = self.run_env("RIGHT")
        for _ in range(5):
            put_in_goal(env)
            _, _, term, _, info = env.step([0.0, 0.0])
        self.assertEqual((term, outcome(info), info["reward_parts"]["goal"], info["reward_parts"]["hold"]),
                         (True, "success", 50.0, 0.2))
        env.reset()
        env.agent.set_position(env.target().position)
        _, _, term, _, info = env.step([0.0, 0.0])
        self.assertEqual((term, info["reward_parts"]["collision"], info["reward_parts"]["goal"]), (True, -50.0, 0.0))

    def test_front_side_milestone_once_and_only_for_front(self):
        for goal, expected in (("FRONT", 10.0), ("BACK", 0.0)):
            env = self.run_env(goal)
            got = []
            for _ in range(3):
                t = env.target()
                net = env.current_map.road_network
                a, b, k = t.lane_index
                side = net.get_lane((a, b, k - 1 if k > 0 else k + 1))
                env.agent.set_position(side.position(side.local_coordinates(t.position)[0] + t.speed * env.dt, 0.0))
                env.agent.set_heading_theta(t.heading_theta)
                env.agent.set_velocity([np.cos(t.heading_theta), np.sin(t.heading_theta)], t.speed)
                got.append(env.step([0.0, 0.0])[4]["reward_parts"]["front_side"])
            self.assertEqual((got[0], sum(got)), (expected, expected), goal)
            env.close()  # one MetaDrive engine at a time


class HenryReward(unittest.TestCase):
    """method HENRY: +1 success, -1 collision / off-road, -0.004 per tick; optionally success only at first."""

    def make(self, **extra):
        env = StageEnv(dict(CFG, method="HENRY", randomization_seed=2, start_seed=0, num_scenarios=1000, **extra))
        self.addCleanup(env.close)
        env.reset()
        return env

    def drive_off(self, env):
        for _ in range(100):
            _, r, term, trunc, info = env.step([1.0, 0.5])
            if term or trunc:
                return r, info
        self.fail("never left the road")

    def reach_goal(self, env):
        for _ in range(10):
            put_in_goal(env)
            _, r, term, _, info = env.step([0.0, 0.0])
            if term:
                return r, info
            self.assertAlmostEqual(r, -0.004 if env.henry_costs else 0.0)
        self.fail("goal never completed")

    def test_costs_from_the_start(self):
        env = self.make()
        r, info = self.reach_goal(env)
        self.assertEqual((outcome(info), round(r, 6)), ("success", 0.996))
        env.reset()
        r, info = self.drive_off(env)
        self.assertEqual((outcome(info), round(r, 6)), ("off_road", -1.004))

    def test_success_only_until_switched(self):
        env = self.make(henry_cost_after=1000)
        r, info = self.reach_goal(env)
        self.assertEqual((outcome(info), r), ("success", 1.0))
        env.reset()
        self.assertEqual(self.drive_off(env)[0], 0.0)
        env.set_henry_costs(True)
        env.reset()  # the switch survives a reset
        self.assertAlmostEqual(self.drive_off(env)[0], -1.004)


class AnyStart(unittest.TestCase):
    """hw_start="any": one goal per episode, the ego starting behind the car or in one of its slots."""

    def test_start_mix_and_positions(self):
        env = StageEnv(dict(CFG, hw_start="any", randomization_seed=5, start_seed=0, num_scenarios=1000))
        self.addCleanup(env.close)
        seen = collections.Counter()
        for _ in range(150):
            obs, _ = env.reset()
            start = (env.spec.get("start") or {}).get("slot", "behind")
            seen[start] += 1
            self.assertTrue(env.observation_space.contains(obs))
            st = env.shared_state(env.agent)
            lead, side = st.lead, st.ego_lane - st.anchor_lane
            t = env.target()
            if start == "behind":
                self.assertAlmostEqual(lead, -35.0, delta=0.5)
                self.assertAlmostEqual(env.agent.speed, 20.0, delta=0.1)
            else:
                ahead, k = HW_START_SLOTS[start]
                self.assertAlmostEqual(lead, ahead, delta=5.2)
                self.assertEqual(side, k)
                self.assertLessEqual(abs(env.agent.speed - t.speed), 2.1)
            self.assertEqual((env.dw["tick"], env.dw["hold"]), (0, 0))
            self.assertEqual(env.dw["hw_side"], start in ("LEFT", "RIGHT"))
        self.assertEqual(set(seen), {"behind", "FRONT", "BACK", "LEFT", "RIGHT"})
        self.assertTrue(all(15 <= v <= 45 for v in seen.values()), seen)  # about 30 each

    def test_default_is_unchanged_and_a_slot_start_steps_cleanly(self):
        env = StageEnv(dict(CFG, randomization_seed=5, start_seed=0, num_scenarios=1000))
        env.reset()
        self.assertNotIn("start", env.spec)
        env.close()
        env = StageEnv(dict(CFG, dw_goal="RIGHT", hw_start="any", randomization_seed=1, start_seed=0,
                            num_scenarios=1000))
        self.addCleanup(env.close)
        while (env.reset(), (env.spec.get("start") or {}).get("slot"))[1] != "LEFT":
            pass
        _, r, term, trunc, info = env.step([0.0, 0.0])
        self.assertEqual((term, trunc, info["reward_parts"]["collision"], info["reward_parts"]["front_side"]),
                         (False, False, 0.0, 0.0))
        self.assertLess(abs(r), 3.0)  # no jump in the progress terms from having been moved


class Preset(unittest.TestCase):
    def test_highway_ppo(self):
        a = tr.build_parser().parse_args(["--stage", "HW", "--method", "HW", "--goal", "random", "--geometry", "shared",
                                          "--obs", "shared", "--success", "shared", "--ppo", "highway", "--tag", "base"])
        name, c = tr.config_from_args(a)
        self.assertEqual(name, "HW_HW_cap0.5_base_ppohighway_random-gshared-oshared-sshared_s0")
        self.assertEqual((c["train_batch_size"], c["num_workers"], c["sgd_minibatch_size"], c["num_sgd_iter"], c["lr"],
                          c["gamma"], c["clip_param"], c["entropy_coeff"]), (1000, 4, 250, 5, 1e-4, 0.99, 0.2, 0.01))
        _, c = tr.config_from_args(tr.build_parser().parse_args(["--stage", "S2"]))
        self.assertEqual((c["train_batch_size"], c["num_workers"], c["lr"]), (20000, 5, 3e-4))
        self.assertNotIn("gamma", c)


if __name__ == "__main__":
    unittest.main()
