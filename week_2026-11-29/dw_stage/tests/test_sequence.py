"""Goal chains (sequence_env.py): handoff, per-goal deadline, endings and the two observation switches."""
import collections
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import shared_observation as shared  # noqa: E402
from sequence_env import HARD_HANDOFFS, SequenceEnv, draw_goals, sequence_config  # noqa: E402
from stage_env import GOALS, outcome  # noqa: E402
from test_env import put_in_goal  # noqa: E402


class Sampling(unittest.TestCase):
    def test_forward_chains_never_draw_a_hard_handoff(self):
        seen = {}
        for chain in ("any", "forward"):
            rng = np.random.default_rng(0)
            seen[chain] = collections.Counter()
            for i in range(2000):
                goals = draw_goals(rng, GOALS[i % 4], 6, chain)
                self.assertEqual((len(goals), goals[0]), (6, GOALS[i % 4]))
                seen[chain].update(zip(goals[:-1], goals[1:]))
        self.assertEqual(len(seen["any"]), 16)
        self.assertEqual(set(seen["forward"]), set(seen["any"]) - set(HARD_HANDOFFS))


class Chain(unittest.TestCase):
    def make(self, **kwargs):
        env = SequenceEnv(sequence_config(randomization_seed=3, start_seed=0, num_scenarios=1000, **kwargs))
        self.addCleanup(env.close)
        obs, info = env.reset()
        return env, obs, info

    def finish_goal(self, env):
        """Hold the ego in the current goal until it counts; returns the last step."""
        index = env.seq["index"]
        for tick in range(1, 20):
            put_in_goal(env)
            out = env.step([0.0, 0.0])
            if out[2] or out[3] or env.seq["index"] != index:
                return tick, out
        self.fail("goal never completed")

    def test_goal_list_and_start(self):
        env, obs, info = self.make()
        lanes, firsts = set(), collections.Counter()
        for _ in range(30):
            obs, info = env.reset()
            goals = env.seq["goals"]
            self.assertEqual((len(goals), goals[0], env.goal_type, info["completed_tasks"]), (6, env.goal_type, goals[0], 0))
            self.assertTrue(set(goals) <= set(GOALS))
            lanes.add(env.spec["target"]["lane"])
            firsts[goals[0]] += 1
            self.assertEqual(list(shared.split(obs)["task_budget"]), [0.0, 1.0])
        self.assertEqual(lanes, {1})  # the car is always in the middle lane
        self.assertEqual(set(firsts), set(GOALS))
        self.assertGreater(env.spec["route_length_m"], 6 * 20 * 25)

    def test_six_goals_without_reset(self):
        env, _, _ = self.make()
        goals = list(env.seq["goals"])
        car = env.target().id
        for k in range(6):
            before = np.array(env.target().position)
            ticks, (obs, reward, term, trunc, info) = self.finish_goal(env)
            self.assertEqual((ticks, info["completed_goal"], info["completed_tasks"]), (5, goals[k], k + 1))
            self.assertEqual((info["reward_parts"]["goal"], info["reward_parts"]["timeout"]), (50.0, 0.0))
            self.assertEqual(env.target().id, car)
            self.assertLess(np.linalg.norm(np.array(env.target().position) - before), 5 * 18 * 0.1 + 0.5)
            parts = shared.split(obs)
            if k < 5:
                self.assertEqual((term, trunc), (False, False), k)
                # the same tick's observation already describes the next goal, with a fresh hold and deadline
                self.assertEqual(int(parts["active_task_token"][0]), shared.TOKENS.index(goals[k + 1]))
                self.assertEqual(list(parts["slot"]), [float(s == goals[k + 1]) for s in shared.SLOT_ORDER])
                np.testing.assert_allclose(parts["task_budget"], [(k + 1) / 6, 1.0], atol=1e-6)
                self.assertEqual((parts["hold_progress"][0], env.dw["hold"], env.dw["tick"], env.dw["success"]),
                                 (0.0, 0, 0, False))
        self.assertEqual((term, info["sequence_success"], info["arrive_dest"], outcome(info)),
                         (True, True, True, "success"))
        self.assertEqual(int(shared.split(obs)["active_task_token"][0]), shared.TOKENS.index("DONE"))

    def test_handoff_earns_no_progress(self):
        env, _, _ = self.make()
        self.finish_goal(env)
        first = env.dw["hw_prev"]
        total = np.zeros(2)
        for _ in range(5):
            *_, info = env.step([0.0, 0.0])
            total += [info["reward_parts"]["progress"], info["reward_parts"]["route_progress"]]
        last = env.dw["hw_prev"]
        np.testing.assert_allclose(total, [0.1 * (first[0] - last[0]), 0.5 * (first[1] - last[1])], atol=1e-6)

    def test_deadline_is_per_goal(self):
        env, _, _ = self.make(task_timeout=1.5)
        for _ in range(8):  # 0.8 s on the first goal
            _, _, term, trunc, _ = env.step([0.0, -0.1])
            self.assertFalse(term or trunc)
        self.finish_goal(env)  # 0.5 s more
        paid = []
        while True:
            _, r, term, trunc, info = env.step([0.0, -0.3])
            paid.append(info["reward_parts"]["timeout"])
            self.assertAlmostEqual(r, sum(info["reward_parts"].values()), places=6)
            if term or trunc:
                break
        self.assertEqual((len(paid), paid[-1], sum(paid)), (15, -10.0, -10.0))  # a full 1.5 s for the second goal
        self.assertEqual((trunc, info["task_timeout"], info["sequence_success"], info["completed_tasks"], outcome(info)),
                         (True, True, False, 1, "timeout"))

    def test_success_on_the_deadline_counts(self):
        env, _, _ = self.make(task_timeout=0.5)
        ticks, (_, _, term, trunc, info) = self.finish_goal(env)
        self.assertEqual((ticks, term, trunc, info["completed_tasks"], info["task_timeout"]), (5, False, False, 1, False))

    def test_collision_ends_the_chain(self):
        env, _, _ = self.make()
        self.finish_goal(env)
        env.agent.set_position(env.target().position)
        _, _, term, _, info = env.step([0.0, 0.0])
        self.assertEqual((term, info["completed_tasks"], info["sequence_success"], outcome(info)),
                         (True, 1, False, "crash_vehicle"))

    def test_observation_switches(self):
        seen = {}
        for count, rebase in ((True, False), (False, True)):
            env, _, _ = self.make(count_input=count, rebase_origin=rebase)
            for _ in range(20):
                env.step([0.0, 0.0])
            _, (obs, *_rest) = self.finish_goal(env)
            parts = shared.split(obs)
            seen[count] = (float(parts["task_budget"][0]), float(parts["achieved_goal"][0]) * 200.0)
            env.close()
        self.assertAlmostEqual(seen[True][0], 1 / 6, places=6)
        self.assertGreater(seen[True][1], 30.0)  # metres since reset
        self.assertEqual(seen[False][0], 0.0)
        self.assertAlmostEqual(seen[False][1], 0.0, delta=0.01)  # metres since the handoff


if __name__ == "__main__":
    unittest.main()
