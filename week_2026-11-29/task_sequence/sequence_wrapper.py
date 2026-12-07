"""Advance moving-car goals without resetting the map between stages (MetaDrive port of the friend's
task_wrapper.SequentialTaskWrapper for highway-env).

Same contract as the original:
  * a fixed ordered plan of RelativeTask(car_id, slot, hold_seconds, pass_clearance); only the last stage ends the
    episode with is_success=True; every completed stage keeps its own reward, including its success bonus
  * when a stage completes, the next one starts on the SAME tick, and the returned observation describes the new
    goal; the reward still belongs to the completed step; the switch earns no progress reward
  * a stage completed at the time limit does not grant extra time: the episode ends as a timeout
  * a target that is gone / crashed / without the slot when its stage starts ends the episode (TASK UNAVAILABLE);
    one lost during a stage ends it too (the env returns truncated, as the friend's env does)
  * include_task_context appends a stage one-hot (plus a "finished" position) for training; switch it off to run an
    existing dw_rl policy (152-value observation) unchanged

Differences from the highway-env original (MetaDrive has no road.vehicles list, and maps are random):
  * car_id: 0 = ego, 1 = dw_rl's scripted target car, 2.. = every other car, nearest to the ego first, captured at
    reset. MetaDrive's Respawn traffic removes a car at the end of its route; a removed target ends the episode.
  * a plan that is invalid for the sampled episode (car missing, slot off the road) makes reset sample another
    episode (up to max_plan_resamples) instead of raising, because maps and traffic are random
  * the observation is a flat Box (152 + len(tasks) + 1 values), not a Dict
  * no timeout penalty (dw_rl has none) and no custom viewer (MetaDrive's own render() is passed through)
  * time limit = the env's `horizon` (300 ticks = 30 s by default)
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from relative_goal_env import ALL_SLOTS, PASS_SLOTS, RelativeGoalEnv

TICK_S = 0.1  # one env.step() = decision_repeat 5 x 0.02 s


@dataclass(frozen=True)
class RelativeTask:
    """Reach a slot of car_id (IDs captured at reset, see the module docstring).

    left_or_right chooses the nearest on-road side at activation (ties go left).
    hold_seconds=None: 0.5 s for ordinary slots, 0.1 s for pass slots (the env's defaults, from the friend's config).
    """

    car_id: int
    slot: str
    hold_seconds: float | None = None
    pass_clearance: float = 15.0

    @property
    def is_pass(self):
        return self.slot in PASS_SLOTS

    def __post_init__(self):
        if isinstance(self.car_id, bool) or not isinstance(self.car_id, Integral) or self.car_id < 0:
            raise ValueError("car_id must be a nonnegative integer from the reset vehicle registry.")
        if self.slot not in ALL_SLOTS:
            raise ValueError("slot must be front, back, left, right, left_or_right, pass_left or pass_right.")
        for name in ("hold_seconds", "pass_clearance"):
            value = getattr(self, name)
            if value is None and name == "hold_seconds":
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
            object.__setattr__(self, name, float(value))
        object.__setattr__(self, "car_id", int(self.car_id))

    @property
    def hold_ticks(self):
        return None if self.hold_seconds is None else max(1, round(self.hold_seconds / TICK_S))


class SequentialTaskWrapper(gym.Wrapper):
    """A fixed ordered plan; only the final stage terminates with is_success=True.

    Wrap a RelativeGoalEnv directly; put Monitor / vector / RLlib wrappers outside this one."""

    def __init__(self, env, tasks, *, include_task_context=True, max_plan_resamples=50):
        if not isinstance(env, RelativeGoalEnv):
            raise TypeError("Wrap a RelativeGoalEnv directly, before Monitor or vector wrappers.")
        super().__init__(env)
        self.base = env
        self.tasks = self._as_tasks(tasks)
        self.include_task_context = include_task_context
        self.max_plan_resamples = max_plan_resamples
        self.task_index, self.history, self.vehicle_registry, self.resolved_slot = 0, [], {}, None
        self._finished = True
        if include_task_context:
            base = env.observation_space
            n = len(self.tasks) + 1 + self._extra_dims()
            self.observation_space = spaces.Box(np.concatenate([base.low, np.zeros(n, np.float32)]),
                                                np.concatenate([base.high, np.ones(n, np.float32)]), dtype=np.float32)

    @staticmethod
    def _as_tasks(tasks):
        tasks = tuple(t if isinstance(t, RelativeTask) else RelativeTask(**t) for t in tasks)
        if not tasks:
            raise ValueError("A task sequence must contain at least one task.")
        return tasks

    def _extra_dims(self):
        """Subclasses may append more context after the stage one-hot."""
        return 0

    def _extra_context(self):
        return np.zeros(0, np.float32)

    @property
    def current_task(self):
        return self.tasks[self.task_index] if self.task_index < len(self.tasks) else None

    # ------------------------------------------------------------------ vehicles and plan
    def _build_registry(self):
        base, ego = self.base, self.base.agent
        scripted = base.vehicle(base.target_id)
        pos = np.asarray(ego.position)
        others = [v for v in base.traffic_vehicles() if v is not scripted]
        others.sort(key=lambda v: np.linalg.norm(np.asarray(v.position) - pos))
        cars = [ego] + ([scripted] if scripted is not None else []) + others
        self.vehicle_registry = {i: v.id for i, v in enumerate(cars)}

    def _anchor_id(self, task):
        if task.car_id not in self.vehicle_registry:
            raise ValueError(f"Unknown car_id {task.car_id}; available IDs: {list(self.vehicle_registry)}.")
        if task.car_id == 0:
            raise ValueError("A relative goal must target a traffic car, not ego.")
        return self.vehicle_registry[task.car_id]

    def _check_plan(self):
        for task in self.tasks:
            self.base.resolve_slot(task.slot, self.base.check_anchor(self._anchor_id(task)))

    def _activate(self):
        task = self.current_task
        last = self.task_index == len(self.tasks) - 1
        self.resolved_slot = self.base.set_goal(self._anchor_id(task), task.slot, hold_ticks=task.hold_ticks,
                                                pass_clearance=task.pass_clearance, terminate_on_success=last)

    # ------------------------------------------------------------------ observation and info
    def _observation(self, observation=None):
        if observation is None:
            agent_id = next(iter(self.base.agents))
            observation = self.base.observations[agent_id].observe(self.base.agent)
        if not self.include_task_context:
            return observation
        stage = np.eye(len(self.tasks) + 1, dtype=np.float32)[self.task_index]
        return np.concatenate([observation, stage, self._extra_context()]).astype(np.float32)

    def _info(self, info, *, completed=None, success=False):
        info = dict(info)
        task = self.current_task
        info.update(
            is_success=bool(success), sequence_success=bool(success),
            task_index=self.task_index, task_count=len(self.tasks),
            completed_tasks=len(self.history), task_completed=completed is not None,
            completed_task=deepcopy(completed), task_history=deepcopy(self.history),
            active_task=None if task is None else {**asdict(task), "resolved_slot": self.resolved_slot},
            task_kind=self.resolved_slot,
        )
        return info

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        self._finished = True
        self.task_index, self.history, self.resolved_slot = 0, [], None
        last_error = None
        for attempt in range(self.max_plan_resamples):
            observation, info = self.env.reset(seed=seed if attempt == 0 else None, options=options)
            self._build_registry()
            try:
                self._plan_after_reset()
                self._check_plan()  # fail invalid plans now, not halfway through a run
                self._activate()
            except ValueError as exc:
                last_error = exc
                continue
            break
        else:
            raise ValueError(f"No episode fits the plan after {self.max_plan_resamples} resets: {last_error}")
        self._finished = False
        info.update(self.base._dw_info())
        info = self._info(info)
        info["plan_resamples"] = attempt
        info["vehicle_registry"] = [
            {"car_id": i, "vehicle_id": vid, "is_ego": i == 0,
             "lane": list(self.base.vehicle(vid).lane_index) if self.base.vehicle(vid).lane is not None else None,
             "position": list(map(float, self.base.vehicle(vid).position)), "speed": float(self.base.vehicle(vid).speed)}
            for i, vid in self.vehicle_registry.items()]
        return self._observation(), info

    def _plan_after_reset(self):
        """Hook: subclasses may fix the plan once the episode (and its cars) are known."""

    def step(self, action):
        if self._finished:
            raise gym.error.ResetNeeded("Call reset before stepping a new or finished task sequence.")
        observation, reward, terminated, truncated, info = self.env.step(action)
        failed = bool(info.get("crash_vehicle") or info.get("out_of_road") or info.get("route_violation")
                      or info.get("goal_invalid"))
        completed, success = None, False
        if info.get("wp_success") and not failed:
            ego, anchor = self.base.agent, self.base.target()
            completed = {
                "task_index": self.task_index, "car_id": int(self.current_task.car_id),
                "slot": self.resolved_slot, "requested_slot": self.current_task.slot,
                "tick": int(self.base.episode_lengths[next(iter(self.base.agents))]),
                "hold_steps": int(info["hold_ticks"]), "hold_required": int(info["hold_required"]),
                "ego_position": list(map(float, ego.position)),
                "anchor_position": None if anchor is None else list(map(float, anchor.position)),
                "goal_position": None if not self.base.dw["live"].valid else list(self.base.dw["live"].position),
                "distance_to_goal": info.get("wp_dist"),
            }
            if self.resolved_slot in PASS_SLOTS:
                ps = self.base.pass_state()
                completed["ego_lead"] = None if ps is None else ps[0]
            self.history.append(completed)
            self.task_index += 1
            success = self.task_index == len(self.tasks)
            if success:
                terminated, truncated = True, False
                info["termination_reason"] = "SEQUENCE COMPLETE"
            elif truncated:  # completed on the last tick: no extra time for the next stage
                terminated, truncated = False, True
                info["termination_reason"] = "TIMED OUT"
            elif terminated:  # MetaDrive ended it on the same tick (e.g. ego reached its route end)
                info["termination_reason"] = "ENDED"
            else:
                self.resolved_slot = None
                try:
                    self._activate()
                except ValueError as exc:
                    terminated, truncated = False, True
                    info.update(termination_reason="TASK UNAVAILABLE", task_failure=str(exc), goal_invalid=True)
                else:
                    # the returned state describes the NEW goal at the SAME physical instant
                    observation = self._observation()
                    info.update(self.base._dw_info())
                    self._finished = False
                    return observation, float(reward), False, False, self._info(info, completed=completed)
        self._finished = bool(terminated or truncated)
        info = self._info(info, completed=completed, success=success)
        if self.include_task_context:
            observation = self._observation(observation)
        return observation, float(reward), bool(terminated), bool(truncated), info
