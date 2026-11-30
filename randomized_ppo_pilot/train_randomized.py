"""Train PPO on the randomized REACH env (one seed, pilot).

Identical to static_goal_traffic/train_traffic.py except for the env: ppo_config() is imported unchanged from
static_goal/train_static_goal.py (torch, seed 0, official PPO hyper-parameters, train batch 4000, default RLlib
network), and MetaDrive's official train() / DrivingCallbacks are used. The only non-env difference is
--workers 10 instead of 4: more parallel samplers for the time budget. Each iteration still trains on exactly 4000
steps (20 fragments of 200, i.e. 2 rounds of 10 workers instead of 5 rounds of 4).

    python randomized_ppo_pilot/train_randomized.py --timesteps 20000 --exp-name smoke --checkpoint-freq 2
    python randomized_ppo_pilot/train_randomized.py --timesteps 6000000 --time-limit 4800
"""
import argparse
import glob
import os
import sys

from metadrive.envs.gym_wrapper import createGymWrapper
from metadrive.examples.train_generalization_experiment import train

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "static_goal"))
from train_static_goal import ppo_config  # noqa: E402  (sets PYTHONPATH for static_goal/)
# so Ray workers can import randomized_env and the verified spawn/destination helpers
os.environ["PYTHONPATH"] = os.pathsep.join([HERE, os.path.join(ROOT, "expert_policy_baseline"),
                                            os.path.join(ROOT, "static_goal_traffic_full_state"),
                                            os.path.join(ROOT, "static_goal_traffic"), os.environ["PYTHONPATH"]])
sys.path.insert(0, os.path.join(ROOT, "static_goal_traffic_full_state"))
from randomized_env import RandomizedGoalEnv  # noqa: E402
from fullstate_random_env import RandomizedFullStateEnv  # noqa: E402

ENVS = {"lidar": RandomizedGoalEnv, "fullstate": RandomizedFullStateEnv}

RUNS = os.path.join(HERE, "runs")
EXP = "randomized_ppo"


def randomized_ppo_config(num_workers=10, train_batch_size=4000, obs="lidar"):
    config = ppo_config(num_workers, train_batch_size)
    config["env"] = createGymWrapper(ENVS[obs])
    return config


def latest_checkpoint(exp=EXP):
    ckpts = glob.glob(os.path.join(RUNS, exp, "*", "checkpoint_*"))
    return max(ckpts, key=os.path.getmtime) if ckpts else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=6_000_000)
    parser.add_argument("--time-limit", type=int, default=None, help="stop after this many seconds of training")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4000)
    parser.add_argument("--checkpoint-freq", type=int, default=25, help="save every N PPO iterations")
    parser.add_argument("--exp-name", type=str, default=None, help="default: randomized_ppo / randomized_ppo_fullstate")
    parser.add_argument("--obs", choices=list(ENVS), default="lidar",
                        help="lidar: 259-dim LiDAR-state (static_goal_traffic); fullstate: 137-dim full state "
                             "(static_goal_traffic_full_state), made map-independent")
    args = parser.parse_args()
    args.exp_name = args.exp_name or (EXP if args.obs == "lidar" else EXP + "_fullstate")

    from ray.rllib.algorithms.ppo import PPO  # class instead of "PPO": avoids RLlib importing TF-only algorithms

    stop = {"timesteps_total": args.timesteps}
    if args.time_limit:
        stop["time_total_s"] = args.time_limit
    os.makedirs(RUNS, exist_ok=True)
    os.chdir(RUNS)  # the official train() writes to local_dir="."
    train(PPO, randomized_ppo_config(args.workers, args.batch, args.obs), stop=stop, exp_name=args.exp_name,
          checkpoint_freq=args.checkpoint_freq, checkpoint_at_end=True)
    print("Latest checkpoint:", latest_checkpoint(args.exp_name))
