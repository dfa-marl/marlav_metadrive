"""Train PPO on the passing sequence (back -> side -> pass -> front of car 1), full state, random 5-block maps.

Same trainer as week_2026-11-22/dw_rl/train_dw.py: MetaDrive's official example PPO values (lr 3e-4, lambda 0.95,
sgd minibatch 256, 10 SGD iterations, rollout fragment 200), TRAIN BATCH 20000, 5 workers, RLlib 2.2 defaults,
MetaDrive's official train(); --reward picks dw_rl's reward variant (R0-R6), --std the action noise
(learned = RLlib default; a number = fixed Gaussian std, dw_rl/fixed_std_model.py).
Observation: 152 dw_rl values + 5 stage one-hot + 2 passing side = 159. Horizon 300 ticks (set in the env).
Logged per iteration (custom_metrics, *_mean): success_rate (whole sequence), stages_completed, stage_<k>_reached,
target_lost_rate, route_violation_rate, route_end_rate, timeout_rate, plus MetaDrive's crash / out_of_road rates.

    PY=~/.venvs/metadrive-static-goal/bin/python
    PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local $PY week_2026-11-29/task_sequence/train_sequence.py --reward R0 --seed 0
    # smoke test (a few minutes):
    ... train_sequence.py --timesteps 4000 --workers 2 --batch 2000 --milestones 4000 --exp-name smoke
Runs go to week_2026-11-29/task_sequence/runs/<exp>/ (git-ignored).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
ROOT = os.path.dirname(WEEK)
DW = os.path.join(ROOT, "week_2026-11-22", "dw_rl")
RUNS = os.path.join(HERE, "runs")
for _p in (os.path.join(ROOT, "static_goal_traffic_full_state"), os.path.join(ROOT, "static_goal"), DW, HERE):
    sys.path.insert(0, _p)
from train_static_goal import ppo_config  # noqa: E402  (official PPO values)
from dw_env import REWARDS  # noqa: E402
import fixed_std_model  # noqa: E402,F401  (registers "fixed_std_fc")
from passing import PassingSequenceTrainEnv  # noqa: E402
from sequence_callbacks import SequenceCallbacks  # noqa: E402
from metadrive.envs.gym_wrapper import createGymWrapper  # noqa: E402
from metadrive.examples.train_generalization_experiment import train  # noqa: E402

# Ray workers must import the env, the model and every module they use
os.environ["PYTHONPATH"] = os.pathsep.join(
    [HERE, DW] + [os.path.join(ROOT, p) for p in ("randomized_ppo_pilot", "expert_policy_baseline",
                                                  "static_goal_traffic_full_state", "static_goal_traffic", "static_goal",
                                                  os.path.join("week_2026-11-15", "dynamic_waypoint"))]
    + [os.environ.get("PYTHONPATH", "")])


def sequence_ppo_config(reward="R0", std="learned", seed=0, workers=5, batch=20000):
    config = ppo_config(workers, batch)
    config.update(env=createGymWrapper(PassingSequenceTrainEnv), env_config=dict(reward_variant=reward), seed=seed)
    if std != "learned":
        config["model"] = {"custom_model": "fixed_std_fc", "custom_model_config": {"fixed_std": float(std)}}
    return config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", choices=list(REWARDS), default="R0")
    ap.add_argument("--std", default="learned")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--milestones", default="500000,1000000,1500000,2000000,2500000,3000000")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--exp-name", default=None)
    a = ap.parse_args()
    from ray.rllib.algorithms.ppo import PPO

    exp = a.exp_name or f"seq_{a.reward}_std-{a.std}_s{a.seed}"
    config = sequence_ppo_config(a.reward, a.std, a.seed, a.workers, a.batch)
    print("experiment", exp, "| reward", a.reward, REWARDS[a.reward], "| std", a.std, "| seed", a.seed,
          "| batch", config["train_batch_size"], "| workers", config["num_workers"], flush=True)
    os.environ["FULL_STATE_MILESTONES"] = a.milestones
    os.makedirs(RUNS, exist_ok=True)
    os.chdir(RUNS)
    train(PPO, config, stop={"timesteps_total": a.timesteps}, exp_name=exp, checkpoint_freq=0,
          custom_callback=SequenceCallbacks)
