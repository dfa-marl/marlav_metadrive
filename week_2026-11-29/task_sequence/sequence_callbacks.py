"""MilestoneCallbacks (MetaDrive's DrivingCallbacks + step-milestone checkpoints) with sequence metrics.

DrivingCallbacks' success_rate reads info["arrive_dest"], which in this env is a STAGE success; it is replaced by
the full-sequence success. Extra per-episode metrics (RLlib reports their _mean in custom_metrics):
  success_rate          all stages completed
  stages_completed      0..len(tasks)
  stage_<k>_reached     completed at least k stages (k = 1..4)
  target_lost_rate, route_violation_rate, route_end_rate, timeout_rate (horizon reached)
"""
from milestone_callbacks import MilestoneCallbacks


class SequenceCallbacks(MilestoneCallbacks):
    def on_episode_end(self, worker, base_env, policies, episode, **kwargs):
        super().on_episode_end(worker, base_env, policies, episode, **kwargs)
        info = episode.last_info_for()
        m = episode.custom_metrics
        done_stages = int(info.get("completed_tasks", 0))
        m["success_rate"] = float(info.get("sequence_success", False))
        m["stages_completed"] = float(done_stages)
        for k in range(1, int(info.get("task_count", 4)) + 1):
            m[f"stage_{k}_reached"] = float(done_stages >= k)
        m["target_lost_rate"] = float(bool(info.get("target_lost") or info.get("task_failure")))
        m["route_violation_rate"] = float(bool(info.get("route_violation")))
        m["route_end_rate"] = float(bool(info.get("route_end")))
        m["timeout_rate"] = float(bool(info.get("max_step")) and not info.get("sequence_success", False))
