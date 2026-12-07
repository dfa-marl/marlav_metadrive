"""StageEnv in the simulator: goals, specs, observations, success rules and rewards."""
import os
import sys
import unittest
from contextlib import contextmanager
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stage_env  # noqa: E402
from stage_env import GOALS, StageEnv, outcome  # noqa: E402
import shared_observation as so  # noqa: E402

SHARED = dict(dw_geometry="shared", dw_obs="shared", dw_success="shared")


@contextmanager
def make(**cfg):
    base = dict(stage="S2", method="H", randomization_seed=7, start_seed=0, num_scenarios=500)
    env = StageEnv(dict(base, **cfg))
    try:
        yield env
    finally:
        env.close()


def put_in_goal(env, dv=0.0):
    """Teleport the ego onto the live goal with the target's velocity (before the next physics step)."""
    wp, t = env.dw["live"], env.target()
    v = env.agent
    ahead = t.speed * env.dt  # the goal moves with the target during the step
    h = wp.heading
    v.set_position([wp.position[0] + ahead * np.cos(h), wp.position[1] + ahead * np.sin(h)])
    v.set_heading_theta(h)
    v.set_velocity([np.cos(h), np.sin(h)], t.speed + dv)


def side_of_target(env):
    t, wp = env.target(), env.dw["live"]
    h = t.heading_theta
    d = np.asarray(wp.position) - np.asarray(t.position)
    return float(np.cos(h) * d[1] - np.sin(h) * d[0])


class GoalsAndSpecs(unittest.TestCase):
    def test_every_goal_spawns_a_valid_goal_on_the_right_side(self):
        for goal in GOALS:
            with make(dw_goal=goal, **SHARED) as env:
                for _ in range(3):
                    obs, info = env.reset()
                    self.assertEqual((info["goal_type"], env.spec["goal_type"]), (goal, goal))
                    es, ey, _ = env.goal_errors(env.agent)
                    t = env.target()
                    lead = so.split(obs)["anchor"][0] * 200
                    offset = dict(FRONT=20.0, BACK=-15.0).get(goal, 0.0)
                    self.assertAlmostEqual(es, lead + offset, delta=0.6, msg=goal)
                    if goal in ("LEFT", "RIGHT"):
                        sign = 1 if goal == "LEFT" else -1
                        self.assertAlmostEqual(sign * side_of_target(env), 3.5, delta=0.3)
                        self.assertEqual(abs(env.dw["live"].lane_index[2] - t.lane_index[2]), 1)

    def test_random_goals_are_sampled_once_cover_all_four_and_repeat_with_the_seed(self):
        def run():
            with make(dw_goal="random", **SHARED) as env:
                out = []
                for _ in range(24):
                    _, info = env.reset()
                    first = env.goal_type
                    for _ in range(3):
                        env.step([0.0, 0.2])
                    self.assertEqual((env.goal_type, env.spec["goal_type"], info["goal_type"]), (first,) * 3)
                    out.append(first)
                stats = {g: dict(env.goal_stats[g]) for g in GOALS}
            return out, stats

        a, stats = run()
        self.assertEqual(set(a), set(GOALS))
        self.assertEqual(a, run()[0])
        self.assertEqual(sum(s.get("sampled", 0) for s in stats.values()), 24)
        self.assertTrue(all(s.get("sampled", 0) == s.get("accepted", 0) for s in stats.values()))

    def test_infeasible_scenarios_are_bounded_and_the_goal_is_never_relabelled(self):
        with make(dw_goal="random", **SHARED) as env:
            asked = []
            original = env.propose_dw

            def spy(*args, **kwargs):
                asked.append(kwargs["goal"])
                return original(*args, **kwargs)

            with mock.patch.object(env, "propose_dw", spy), \
                    mock.patch.object(env, "episode_problem", lambda: "forced_infeasible"), \
                    mock.patch.object(stage_env, "MAX_MAP_DRAWS", 3):
                with self.assertRaisesRegex(RuntimeError, "forced_infeasible"):
                    env.reset()
            self.assertEqual((len(asked), len(set(asked))), (3, 1))
            self.assertEqual(env.goal_stats[asked[0]]["accepted"], 0)

    def test_replay_and_legacy_spec_rules(self):
        with make(dw_goal="LEFT", **SHARED) as env:
            env.reset()
            spec = dict(env.spec)
            first = env.reset_to_spec(spec)[0]
            second = env.reset_to_spec(spec)[0]
            np.testing.assert_allclose(first, second, atol=1e-6)
            old = {k: v for k, v in spec.items() if k != "goal_type"}
            with self.assertRaisesRegex(ValueError, "no goal_type"):
                env.reset_to_spec(old)
            with self.assertRaisesRegex(ValueError, "does not match"):
                env.reset_to_spec(dict(spec, goal_type="RIGHT"))
        with make() as env:  # historical task: specs carry no goal_type and replay as BACK
            env.reset()
            self.assertNotIn("goal_type", env.spec)
            _, info = env.reset_to_spec(dict(env.spec))
            self.assertEqual(info["goal_type"], "BACK")

    def test_target_loss_ends_the_episode_as_goal_invalid(self):
        with make(dw_goal="FRONT", **SHARED) as env:
            env.reset()
            env.dw["hold"] = 4
            with mock.patch.object(env, "target", lambda: None):
                obs, r, term, trunc, info = env.step([0.0, 0.0])
            self.assertTrue(term)
            self.assertEqual((info["goal_invalid_reason"], info["hold_ticks"], info["wp_success"]),
                             ("target_missing", 0, False))
            self.assertEqual(outcome(info), "goal_invalid")
            self.assertTrue(np.isfinite(r) and np.isfinite(obs).all() and env.observation_space.contains(obs))
            self.assertTrue((so.split(obs)["slot_error"] == 0).all())


class Observations(unittest.TestCase):
    def test_shapes_flags_and_identical_physics(self):
        seen = {}
        spec = None
        for mode, size in (("native", 157), ("native_task", 161), ("shared", 81), ("shared_masked", 81)):
            with make(dw_goal="RIGHT", dw_geometry="shared", dw_obs=mode) as env:
                if spec is None:
                    env.reset()
                    spec = dict(env.spec)
                obs, _ = env.reset_to_spec(spec)
                self.assertEqual(env.observation_space.shape, (size,))
                trace = [obs]
                for k in range(25):
                    obs, *_ = env.step([0.05 * np.sin(k / 5), 0.4])
                    self.assertTrue(np.isfinite(obs).all() and env.observation_space.contains(obs), mode)
                    trace.append(obs)
                seen[mode] = (np.array(trace), np.array(env.agent.position), np.array(env.dw["live"].position))
        for mode in seen:
            np.testing.assert_allclose(seen[mode][1], seen["native"][1], atol=1e-6)
            np.testing.assert_allclose(seen[mode][2], seen["native"][2], atol=1e-6)
        native, task = seen["native"][0], seen["native_task"][0]
        np.testing.assert_allclose(task[:, :157], native, atol=1e-6)
        np.testing.assert_array_equal(task[:, 157:], np.tile([0, 0, 0, 1], (len(task), 1)))
        full, masked = seen["shared"][0], seen["shared_masked"][0]
        nav = so.SLICES["navigation"]
        self.assertTrue((masked[:, nav] == 0).all() and (full[:, nav] != 0).any())
        rest = np.delete(np.arange(81), np.arange(81)[nav])
        np.testing.assert_allclose(full[:, rest], masked[:, rest], atol=1e-6)
        first = so.split(full[0])  # the reset observation is real, not the pre-target placeholder
        self.assertEqual(first["active_task_token"][0], 4)
        self.assertNotEqual(first["anchor"][0], 0.0)

    def test_observing_never_advances_the_hold(self):
        with make(dw_goal="BACK", **SHARED) as env:
            env.reset()
            put_in_goal(env)
            env.step([0.0, 0.0])
            before = dict(env.dw)
            o = env.observations[next(iter(env.agents))]
            for _ in range(10):
                o.observe(env.agent)
                env.fine_features(env.agent)
            self.assertEqual({k: env.dw[k] for k in ("tick", "hold", "gap", "success")},
                             {k: before[k] for k in ("tick", "hold", "gap", "success")})


class SharedSuccess(unittest.TestCase):
    def test_each_goal_succeeds_after_five_ticks_in_the_slot(self):
        for goal in GOALS:
            with make(dw_goal=goal, **SHARED) as env:
                env.reset()
                for k in range(1, 12):
                    put_in_goal(env)
                    obs, r, term, trunc, info = env.step([0.0, 0.0])
                    if term or trunc:
                        break
                    self.assertEqual(info["hold_ticks"], k, goal)
                    self.assertAlmostEqual(info["near_bonus"], 0.3, msg=goal)  # all three checks met
                    self.assertAlmostEqual(float(so.split(obs)["hold_progress"][0]), k / 5, places=5)
                self.assertEqual((k, info["wp_success"], info["hold_ticks"], outcome(info)),
                                 (5, True, 5, "success"), goal)
                self.assertEqual(so.split(obs)["active_task_token"][0], 0)
                remaining = env.config["horizon"] - 5
                self.assertAlmostEqual(info["success_follow_value"], env.target().speed * 0.1 * remaining, delta=0.5)
                self.assertGreater(r, info["success_follow_value"] + 0.3 * remaining)

    def test_grace_keeps_the_count_but_does_not_add_to_it(self):
        with make(dw_goal="BACK", **SHARED) as env:
            env.reset()
            holds = []
            for inside in (1, 1, 0, 0, 0, 1):
                put_in_goal(env, dv=0.0 if inside else 4.0)  # speed mismatch = outside
                holds.append(env.step([0.0, 0.0])[4]["hold_ticks"])
            self.assertEqual(holds, [1, 2, 2, 2, 2, 3])
            for _ in range(4):  # one tick beyond the 0.3 s grace
                put_in_goal(env, dv=4.0)
                last = env.step([0.0, 0.0])[4]["hold_ticks"]
            self.assertEqual(last, 0)

    def test_partial_bonus_is_scaled_by_the_three_checks(self):
        with make(dw_goal="BACK", **SHARED) as env:
            env.reset()
            put_in_goal(env, dv=4.0)
            info = env.step([0.0, 0.0])[4]
            self.assertAlmostEqual(info["near_bonus"], 0.2)

    def test_failure_on_the_final_tick_beats_success(self):
        for flag, label in (("crash_vehicle", "crash_vehicle"), ("crash_sidewalk", "off_road")):
            with make(dw_goal="BACK", **SHARED) as env:
                env.reset()
                for _ in range(4):
                    put_in_goal(env)
                    env.step([0.0, 0.0])
                put_in_goal(env)
                with mock.patch.object(env, "_failed", lambda v: True):
                    original = env._shared_hold

                    def failing(before):
                        setattr(env.agent, flag, True)
                        original(before)

                    with mock.patch.object(env, "_shared_hold", failing):
                        _, r, term, _, info = env.step([0.0, 0.0])
                self.assertEqual((term, info["wp_success"], info["hold_ticks"], outcome(info)), (True, False, 0, label))
                self.assertLess(r, 5.0)

    def test_success_on_the_deadline_tick_counts(self):
        with make(dw_goal="BACK", horizon=6, **SHARED) as env:
            env.reset()
            for _ in range(5):
                put_in_goal(env, dv=4.0 if env.dw["tick"] == 0 else 0.0)
                env.step([0.0, 0.0])
            put_in_goal(env)
            _, _, term, trunc, info = env.step([0.0, 0.0])
            self.assertTrue(term or trunc)
            self.assertEqual((info["wp_tick"], outcome(info)), (6, "success"))

    def test_legacy_success_preset_is_unchanged_for_new_goals(self):
        with make(dw_goal="LEFT", dw_geometry="shared") as env:
            env.reset()
            for k in range(1, 30):
                put_in_goal(env)
                _, _, term, trunc, info = env.step([0.0, 0.0])
                if term or trunc:
                    break
            self.assertEqual((k, info["wp_success"], info["hold_required"]), (20, True, 20))


class InvalidConfigurations(unittest.TestCase):
    def test_rejected_combinations(self):
        for bad in (dict(dw_goal="FRONT"), dict(dw_goal="random"), dict(dw_goal="UP", dw_geometry="shared"),
                    dict(dw_success="shared", lane_check="centre"), dict(dw_target_lane="middle", stage="OT"),
                    dict(dw_obs="images")):
            with self.assertRaises(ValueError, msg=str(bad)):
                StageEnv(dict(bad))


if __name__ == "__main__":
    unittest.main()
