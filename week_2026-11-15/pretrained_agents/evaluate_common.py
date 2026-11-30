"""Task 1: small common evaluation of the runnable non-expert policies on the ExpertPolicy baseline's protocol.

Protocol (identical to expert_policy_baseline/, so the 3,400-episode ExpertPolicy evaluation is reused, not rerun):
  * map        the fixed SCXS reference instance (PG_MAP_FILE, expert_policy_baseline/results/ref_map_SCXS_seed0.json)
  * traffic    density 0.0 and 0.2, Trigger mode (MetaDrive defaults otherwise)
  * episodes   the first 50 held-out seeds, 10000-10049, one fresh env per episode
  * success    MetaDrive's arrive_dest (REACH); outcome classes as in evaluate_expert.classify
  * horizon    MetaDrive default 1000 steps

Policies run here:
  idm            metadrive.policy.idm_policy.IDMPolicy as the ego's agent_policy (scripted, NOT learned / NOT RL)
  rand_ppo_det   our randomized-map LiDAR PPO (randomized_ppo_pilot/checkpoint_final), mean action  [ours, context]
  rand_ppo_stoch the same checkpoint, sampled action (torch seeded per episode)                    [ours, context]
ExpertPolicy rows for the same 50 seeds are read from expert_policy_baseline/results/episode_results.csv.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/pretrained_agents/evaluate_common.py run --workers 3
    $PY week_2026-11-15/pretrained_agents/evaluate_common.py report
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXPERT_DIR = os.path.join(ROOT, "expert_policy_baseline")
sys.path.insert(0, EXPERT_DIR)
for _p in ("randomized_ppo_pilot", "static_goal_traffic", "static_goal"):  # modules the pickled PPO config refers to
    sys.path.append(os.path.join(ROOT, _p))
RESULTS = os.path.join(HERE, "results")
SEEDS = list(range(10000, 10050))
CONDITIONS = {"density_0.0": 0.0, "density_0.2": 0.2}  # expert_policy_baseline names: density_0.0 and ref
EXPERT_CONDITION = {"density_0.0": "density_0.0", "density_0.2": "ref"}
RAND_PPO = os.path.join(ROOT, "randomized_ppo_pilot", "checkpoint_final", "policies", "default_policy")
POLICIES = ("idm", "rand_ppo_det", "rand_ppo_stoch")
OUTCOMES = ["success", "crash_vehicle", "crash_object_building", "out_of_road", "timeout", "other"]


def make_env(condition, policy_name):
    from configs import make_env_config
    from metadrive.envs.metadrive_env import MetaDriveEnv
    from metadrive.policy.env_input_policy import EnvInputPolicy
    from metadrive.policy.idm_policy import IDMPolicy
    cfg = make_env_config(EXPERT_CONDITION[condition], "sampled")  # same map / traffic / seeds as the expert
    cfg["agent_policy"] = IDMPolicy if policy_name == "idm" else EnvInputPolicy
    assert cfg["traffic_density"] == CONDITIONS[condition]
    return MetaDriveEnv(cfg)


def run_episode(condition, policy_name, seed, rl_policy=None):
    import torch
    from evaluate_expert import block_type, classify, other_vehicles, stuck_behind_stopped_traffic
    env = make_env(condition, policy_name)
    try:
        obs, info = env.reset(seed=seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        pol = env.engine.get_policy(env.agent.id)
        nav = env.agent.navigation
        row = dict(condition=condition, policy=policy_name, seed=seed, policy_class=type(pol).__name__,
                   route_length_m=round(float(nav.total_length), 1), n_traffic_vehicles=len(other_vehicles(env)))
        total, speeds, lane_changes, last_lane = 0.0, [], 0, env.agent.lane_index
        while True:
            if rl_policy is None:
                action = np.array([0.0, -1.0], dtype=np.float32)  # ignored: IDMPolicy drives (agent_policy)
            else:
                a, _, _ = rl_policy.compute_single_action(obs, explore=policy_name.endswith("stoch"))
                action = np.clip(a, -1.0, 1.0)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            speeds.append(env.agent.speed_km_h)
            li = env.agent.lane_index
            if li[:2] == last_lane[:2] and li[2] != last_lane[2]:
                lane_changes += 1
            last_lane = li
            if terminated or truncated:
                break
        outcome = classify(info)
        row.update(outcome=outcome, success=int(info["arrive_dest"]), crash_vehicle=int(outcome == "crash_vehicle"),
                   crash_object_building=int(outcome == "crash_object_building"),
                   out_of_road=int(outcome == "out_of_road"), timeout=int(outcome == "timeout"),
                   episode_reward=round(float(total), 2), episode_length=len(speeds),
                   time_to_destination_s=round(len(speeds) * 0.1, 1) if info["arrive_dest"] else "",
                   route_completion=round(float(info["route_completion"]), 3),
                   mean_speed_kmh=round(float(np.mean(speeds)), 1), stationary_frac=round(float(np.mean(np.array(speeds) < 1)), 3),
                   end_block=block_type(env.agent.lane_index[1]), same_road_lane_changes=lane_changes,
                   timeout_stuck_behind_stopped_traffic=int(outcome == "timeout" and stuck_behind_stopped_traffic(env)))
        return row
    finally:
        env.close()


def run_task(task):
    condition, policy_name = task
    import torch
    torch.set_num_threads(1)
    from configs import ensure_ref_map
    ensure_ref_map()
    rl = None
    if policy_name.startswith("rand_ppo"):
        from ray.rllib.policy.policy import Policy
        rl = Policy.from_checkpoint(RAND_PPO)
    t0 = time.time()
    rows = [run_episode(condition, policy_name, s, rl) for s in SEEDS]
    os.makedirs(os.path.join(RESULTS, "raw"), exist_ok=True)
    with open(os.path.join(RESULTS, "raw", f"{policy_name}__{condition}.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print(f"{policy_name:15s} {condition:12s} success {sum(r['success'] for r in rows):2d}/50 "
          f"veh {sum(r['crash_vehicle'] for r in rows):2d} off {sum(r['out_of_road'] for r in rows):2d} "
          f"timeout {sum(r['timeout'] for r in rows):2d}  [{time.time() - t0:.0f}s]", flush=True)


def expert_rows():
    rows = []
    with open(os.path.join(EXPERT_DIR, "results", "episode_results.csv")) as f:
        for r in csv.DictReader(f):
            for cond, ecs in EXPERT_CONDITION.items():
                if r["condition"] == ecs and int(r["seed"]) in SEEDS:
                    rows.append(dict(condition=cond, policy=f"expert_{r['mode']}", seed=int(r["seed"]),
                                     outcome=r["outcome"], success=int(r["success"]),
                                     crash_vehicle=int(r["outcome"] == "crash_vehicle"),
                                     crash_object_building=int(r["outcome"] == "crash_object_building"),
                                     out_of_road=int(r["outcome"] == "out_of_road"), timeout=int(r["outcome"] == "timeout"),
                                     episode_reward=float(r["episode_reward"]), episode_length=int(r["episode_length"]),
                                     route_completion=float(r["route_completion"]), mean_speed_kmh=float(r["mean_speed_kmh"]),
                                     end_block=r["end_block"],
                                     timeout_stuck_behind_stopped_traffic=int(r["timeout_stuck_behind_stopped_traffic"]),
                                     time_to_destination_s=r["time_to_destination_s"], source="reused 3,400-episode run"))
    return rows


def report():
    rows = expert_rows()
    for p in POLICIES:
        for c in CONDITIONS:
            path = os.path.join(RESULTS, "raw", f"{p}__{c}.json")
            if os.path.exists(path):
                rows += [dict(r, source="run this week") for r in json.load(open(path))]
    fields = ["policy", "condition", "seed", "outcome", "success", "crash_vehicle", "crash_object_building",
              "out_of_road", "timeout", "episode_reward", "episode_length", "time_to_destination_s", "route_completion",
              "mean_speed_kmh", "end_block", "timeout_stuck_behind_stopped_traffic", "same_road_lane_changes", "source"]
    with open(os.path.join(RESULTS, "common_eval_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["policy"], r["condition"]), []).append(r)
    summary = []
    for (p, c), rs in sorted(groups.items()):
        n = len(rs)
        ends = {}
        for r in rs:
            if not r["success"]:
                ends[r["end_block"]] = ends.get(r["end_block"], 0) + 1
        t = [float(r["time_to_destination_s"]) for r in rs if r["success"] and r["time_to_destination_s"] != ""]
        summary.append(dict(policy=p, condition=c, episodes=n, **{k: int(sum(r[k] for r in rs)) for k in
                                                                 ("success", "crash_vehicle", "crash_object_building",
                                                                  "out_of_road", "timeout",
                                                                  "timeout_stuck_behind_stopped_traffic")},
                            mean_route_completion=round(float(np.mean([r["route_completion"] for r in rs])), 3),
                            mean_speed_kmh=round(float(np.mean([r["mean_speed_kmh"] for r in rs])), 1),
                            mean_time_to_destination_s=round(float(np.mean(t)), 1) if t else None,
                            failure_end_block=ends, source=rs[0]["source"]))
    with open(os.path.join(RESULTS, "common_eval_summary.json"), "w") as f:
        json.dump(dict(protocol="fixed SCXS reference map, Trigger traffic, seeds 10000-10049, fresh env per episode, "
                                "success = arrive_dest, horizon 1000", summary=summary), f, indent=1)
    with open(os.path.join(RESULTS, "common_eval_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in summary[0] if k != "failure_end_block"] + ["failure_end_block"])
        w.writeheader()
        for s in summary:
            w.writerow(dict(s, failure_end_block=json.dumps(s["failure_end_block"])))
    for s in summary:
        print(f"{s['policy']:20s} {s['condition']:12s} succ {s['success']:2d}/{s['episodes']} veh {s['crash_vehicle']:2d} "
              f"off {s['out_of_road']:2d} tout {s['timeout']:2d} (stuck {s['timeout_stuck_behind_stopped_traffic']}) "
              f"RC {s['mean_route_completion']:.2f} v {s['mean_speed_kmh']:.0f} km/h  fail@ {s['failure_end_block']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "report"])
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.command == "run":
        tasks = [(c, p) for p in args.policies.split(",") for c in CONDITIONS]
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run_task, tasks))
    report()
