"""Goal chains in one episode: the MetaDrive counterpart of the HighwayEnv task_wrapper, four goals only (step 1:
no PASS, no STATIC).

An episode is `seq_goals` (6) goals drawn from FRONT / BACK / LEFT / RIGHT, uniformly with replacement. When a goal
succeeds the next one starts on the same tick, with no reset: the reward of that tick still belongs to the finished
goal, the returned observation already describes the new one, and the hold counter and progress terms start again.
Each goal has `seq_task_timeout` seconds. The episode ends in success after the last goal, or at the first collision,
off-road or goal timeout. A success on the deadline tick counts.

Scene (stage TW): the HW stage on a straight road long enough for six goals, with the car in the middle lane so that
every goal exists, as in the HighwayEnv random-task runs.

Two observation switches, because a single-goal policy never saw these inputs change:
  seq_count_input    task_budget[0] = goals completed / seq_goals (HighwayEnv); False = always 0 (single-goal training)
  seq_rebase_origin  measure the distance-travelled inputs from the latest handoff; False = from reset (HighwayEnv)

The per-tick reward is still the HW (single-goal) reward plus the goal timeout; the task_wrapper's reward differs
(tracking penalty, no FRONT side bonus) and only matters once chains are trained.
"""
import numpy as np

import shared_observation as shared
import stage_env as se

GOALS = se.GOALS
# 56 straight blocks are about 3.5 km: six goals x 20 s at the 25 m/s speed cap is 3 km
se.STAGES.setdefault("TW", dict(se.STAGES["HW"], map="S" * 56))
CHAINS = ("any", "forward")  # "any sensible chain" and the "forward-centric" regime
# Handoffs where moving straight into the new goal's lane would hit the car (beside it: BACK or the other side;
# ahead of it in its own lane: BACK). Forward-centric chains never draw them. All are drivable by going around.
HARD_HANDOFFS = (("FRONT", "BACK"), ("LEFT", "BACK"), ("RIGHT", "BACK"), ("LEFT", "RIGHT"), ("RIGHT", "LEFT"))


def draw_goals(rng, first, n, chain="any"):
    """The episode's goal list. any: every later goal uniform over four (HighwayEnv's sampling).
    forward: uniform over the goals that do not make a hard handoff from the previous one."""
    if chain == "any":
        return [first] + [GOALS[int(i)] for i in rng.integers(len(GOALS), size=n - 1)]
    assert chain == "forward", chain
    goals = [first]
    while len(goals) < n:
        options = [g for g in GOALS if (goals[-1], g) not in HARD_HANDOFFS]
        goals.append(options[int(rng.integers(len(options)))])
    return goals


def sequence_config(count_input=True, rebase_origin=False, goals=6, task_timeout=20.0, **extra):
    """Env config for goal chains (extra key seq_chain = any | forward); extra keys (start_seed, num_scenarios, ...) pass through."""
    steps = int(round(task_timeout / 0.1))
    return dict(dict(stage="TW", method="HW", dw_goal="random", dw_geometry="shared", dw_obs="shared",
                     dw_success="shared", dw_target_lane="middle", seq_goals=int(goals),
                     seq_task_timeout=float(task_timeout), seq_count_input=bool(count_input),
                     seq_rebase_origin=bool(rebase_origin), horizon=goals * steps + 1), **extra)


class SequenceEnv(se.StageEnv):
    @classmethod
    def default_config(cls):
        config = super().default_config()
        config.update(dict(seq_goals=6, seq_task_timeout=20.0, seq_count_input=True, seq_rebase_origin=False,
                           seq_chain="any"),
                      allow_add_new_key=True)
        return config

    def __init__(self, config=None):
        config = dict(sequence_config(), **(config or {}))
        super().__init__(config)
        assert self.config["dw_obs"].startswith("shared"), "goal chains need the shared observation"
        assert self.config["seq_chain"] in CHAINS, self.config["seq_chain"]
        self.seq = None

    @property
    def task_ticks(self):
        return int(round(self.config["seq_task_timeout"] / self.dt))

    # ------------------------------------------------------------------ episodes
    def propose_dw(self, rng, map_seed, density, n=20, goal=None):
        """HW-road specs for the first goal, each with the episode's whole goal list."""
        self.goal_type = goal or GOALS[int(rng.integers(len(GOALS)))]
        out = []
        for spec in self._propose_highway(rng, n):
            goals = draw_goals(rng, self.goal_type, self.config["seq_goals"], self.config["seq_chain"])
            out.append(dict(spec, goal_type=self.goal_type, goals=goals))
        return out

    def reset_to_spec(self, spec):
        goals = spec["goals"]
        assert len(goals) == self.config["seq_goals"] and goals[0] == spec["goal_type"]
        self.seq = None  # MetaDrive's reset runs before the goal exists
        obs, info = super().reset_to_spec(spec)
        self.seq = dict(goals=list(goals), index=0, history=[], ticks=0)
        obs = self.observations[next(iter(self.agents))].observe(self.agent)
        info.update(self._seq_info())
        return obs, info

    # ------------------------------------------------------------------ observation, reward, handoff
    def shared_vector(self, vehicle):
        if self.seq is None:
            return super().shared_vector(vehicle)
        d, n = self.dw, self.config["seq_goals"]
        completed = len(self.seq["history"])
        count = completed / n if self.config["seq_count_input"] else 0.0
        task = shared.TaskContext(self.goal_type, completed == n, d["hold"] / self.hold_required,
                                  1.0 - d["tick"] / self.task_ticks, count)
        st = self.shared_state(vehicle) if d["invalid"] is None else None
        return shared.encode(st, task, mask_navigation=self.config["dw_obs"] == "shared_masked")

    def reward_function(self, vehicle_id):
        reward, info = super().reward_function(vehicle_id)
        if self.seq is None or self.dw is None:
            return reward, info
        self.seq["ticks"] += 1
        if self._goal_timed_out():  # StageEnv's own timeout only fires at the episode horizon, which is never reached
            parts = info["reward_parts"]
            parts["timeout"] -= se.HW_REWARD["timeout"]
            reward -= se.HW_REWARD["timeout"]
            info["step_reward"] = reward
        return reward, info

    def _goal_timed_out(self):
        d = self.dw
        return bool(d["tick"] >= self.task_ticks and not d["success"] and d["invalid"] is None
                    and not self._failed(self.agent))

    def done_function(self, vehicle_id):
        """Runs after the reward and before the observation, so a handoff here is seen by this tick's observation."""
        done, info = super().done_function(vehicle_id)
        if self.seq is None or self.dw is None:
            return done, info
        seq, d = self.seq, self.dw
        seq_success, task_timeout, completed_goal = False, self._goal_timed_out(), None
        failed = self._failed(self.agent)
        if d["success"] and not failed:
            completed_goal = self.goal_type
            seq["history"].append(dict(index=seq["index"], goal=self.goal_type, ticks=d["tick"],
                                       episode_ticks=seq["ticks"]))
            if len(seq["history"]) == self.config["seq_goals"]:
                seq_success, done = True, True
            elif info.get("route_end") or info.get("max_step"):  # no time or road left for another goal
                done = True
            else:
                self._next_goal()
                done = self.dw["invalid"] is not None
        elif task_timeout:
            done = True
            info["max_step"] = True  # MetaDrive reports it as truncated
        info.update(self._dw_info(), **self._seq_info())
        info.update(sequence_success=seq_success, arrive_dest=seq_success, task_timeout=task_timeout,
                    completed_goal=completed_goal)
        return bool(done), info

    def _next_goal(self):
        seq = self.seq
        seq["index"] += 1
        self.goal_type = seq["goals"][seq["index"]]
        origin = self.origin_s
        self._init_dw()  # new goal geometry; hold, grace, tick and progress baselines start again
        if not self.config["seq_rebase_origin"]:
            self.origin_s = origin
        if not self.dw["live"].valid:
            self.dw["invalid"] = self.dw["live"].reason
        self.dw.update(hw_prev=self._highway_potentials() if self.dw["invalid"] is None else None, hw_side=False)

    def _seq_info(self):
        if self.seq is None:
            return {}
        return dict(task_index=self.seq["index"], completed_tasks=len(self.seq["history"]),
                    task_count=self.config["seq_goals"], task_history=[dict(h) for h in self.seq["history"]])
