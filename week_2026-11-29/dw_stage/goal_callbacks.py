"""MilestoneCallbacks plus per-goal training metrics (used only for opt-in goal modes)."""
import collections

from milestone_callbacks import MilestoneCallbacks

GOALS = ("FRONT", "BACK", "LEFT", "RIGHT")


def start_henry_costs(algorithm):
    """Second half of HighwayEnv's henry_success_first: every env pays the costs from now on, and the policy keeps its
    weights but gets a fresh optimizer."""
    algorithm.workers.foreach_worker(lambda w: w.foreach_env(lambda e: e.set_henry_costs(True)))
    for optimizer in algorithm.get_policy()._optimizers:
        optimizer.state = collections.defaultdict(dict)


class GoalCallbacks(MilestoneCallbacks):
    _henry_switched = False

    def on_train_result(self, *, algorithm, result, **kwargs):
        super().on_train_result(algorithm=algorithm, result=result, **kwargs)
        after = algorithm.config["env_config"].get("henry_cost_after")
        if after and not self._henry_switched and result["timesteps_total"] >= after:
            start_henry_costs(algorithm)
            self._henry_switched = True
            print(f"{result['timesteps_total']}: collision and time costs on, optimizer reset", flush=True)

    def on_episode_end(self, *, worker, base_env, policies, episode, **kwargs):
        super().on_episode_end(worker=worker, base_env=base_env, policies=policies, episode=episode, **kwargs)
        info = episode.last_info_for()
        goal = (info or {}).get("goal_type")
        if goal is None:
            return
        # episodes_<goal>_mean = share of episodes with that goal; success_<goal>_mean is conditional on the goal
        for g in GOALS:
            episode.custom_metrics[f"episodes_{g}"] = float(g == goal)
        episode.custom_metrics[f"success_{goal}"] = float(bool(info.get("wp_success")))
        episode.custom_metrics[f"goal_invalid_{goal}"] = float(bool(info.get("goal_invalid")))
