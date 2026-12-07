"""Passing sequence on car 1 (dw_rl's scripted target): BACK -> SIDE -> PASS_SIDE -> FRONT.

MetaDrive port of the friend's PassingSequenceEnv. The side is drawn at reset among the target's on-road sides
(the friend's base env samples base.passing_side); an episode whose target has no adjacent lane is resampled.
The observation gets `passing_route` = [side is left, side is right] after the stage one-hot.
The PASS rules themselves (lead >= clearance, stay in the pass lane, 0.1 s hold) live in relative_goal_env.

    env = make_passing_env(dict(num_scenarios=5000, start_seed=0), seed=0)
"""
import numpy as np

from relative_goal_env import RelativeGoalEnv
from sequence_wrapper import RelativeTask, SequentialTaskWrapper


class PassingSequenceEnv(SequentialTaskWrapper):
    def __init__(self, env, *, clearance=15.0, side_seed=None, include_task_context=True, **kwargs):
        self.clearance = float(clearance)
        self.passing_side = "left"
        self._side_rng = np.random.default_rng(side_seed)
        super().__init__(env, self._plan("left"), include_task_context=include_task_context, **kwargs)

    def _plan(self, side):
        return (RelativeTask(1, "back"), RelativeTask(1, side),
                RelativeTask(1, "pass_" + side, pass_clearance=self.clearance), RelativeTask(1, "front"))

    def _plan_after_reset(self):
        target = self.base.check_anchor(self._anchor_id(RelativeTask(1, "back")))
        sides = [s for s in ("left", "right") if s in self.base.valid_slots(target)]
        if not sides:
            raise ValueError("the target car has no adjacent lane to pass in")
        self.passing_side = str(self._side_rng.choice(sides))
        self.tasks = self._plan(self.passing_side)

    def _extra_dims(self):
        return 2

    def _extra_context(self):
        return np.array([self.passing_side == "left", self.passing_side == "right"], dtype=np.float32)

    def _info(self, info, **kwargs):
        info = super()._info(info, **kwargs)
        info["planned_side"] = self.passing_side
        return info


def make_passing_env(config=None, *, seed=None, **kwargs):
    return PassingSequenceEnv(RelativeGoalEnv(config), side_seed=seed, **kwargs)


class PassingSequenceTrainEnv(PassingSequenceEnv):
    """Entry point for RLlib / metadrive.envs.gym_wrapper.createGymWrapper: built from ONE config dict.
    Keys for the wrapper (removed before the dict reaches MetaDrive): include_task_context, pass_clearance,
    side_seed. Everything else is RelativeGoalEnv / dw_env config (e.g. reward_variant)."""

    @classmethod
    def default_config(cls):
        return RelativeGoalEnv.default_config()

    def __init__(self, config=None):
        config = dict(config or {})
        include = bool(config.pop("include_task_context", True))
        clearance = float(config.pop("pass_clearance", 15.0))
        side_seed = config.pop("side_seed", None)
        super().__init__(RelativeGoalEnv(config), clearance=clearance, side_seed=side_seed,
                         include_task_context=include)
