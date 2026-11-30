# Randomized PPO pilot (LiDAR observation, one seed)

**One-seed pilot, not a final statistical result.** One new PPO policy was trained for 60 min (4.3M steps) on
randomized MetaDrive conditions with the reward, observation, action space, PPO implementation, network,
hyperparameters and horizon of `static_goal_traffic/` unchanged. Compared with that experiment's checkpoint (not
retrained) and, as a reference only, MetaDrive's `ExpertPolicy` (never used for training).

## Results

Held-out randomized test, 50 episodes on unseen maps (same episodes and traffic for every policy):

| Policy | Success | Vehicle collision | Off-road | Timeout | Mean route completion |
|---|---|---|---|---|---|
| Fixed PPO, deterministic | 19/50 | 9 | 22 | 0 | 0.66 |
| Fixed PPO, sampled | 9/50 | 6 | 35 | 0 | 0.54 |
| **Randomized PPO, deterministic** | **25/50** | 7 | 18 | 0 | 0.78 |
| **Randomized PPO, sampled** | **32/50** | 9 | 6 | 3 | 0.85 |
| MetaDrive ExpertPolicy (reference) | 40/50 | 6 | 1 | 3 | 0.91 |

Original fixed task (map X, trigger traffic 0.2), 20 episodes:

| Policy | Success | Vehicle collision | Off-road | Timeout | Mean route completion |
|---|---|---|---|---|---|
| Fixed PPO, deterministic | 15/20 | 3 | 2 | 0 | 0.87 |
| Fixed PPO, sampled | 7/20 | 1 | 12 | 0 | 0.77 |
| **Randomized PPO, deterministic** | **14/20** | 5 | 1 | 0 | 0.84 |
| **Randomized PPO, sampled** | **8/20** | 12 | 0 | 0 | 0.69 |
| MetaDrive ExpertPolicy (reference) | 13/20 | 7 | 0 | 0 | 0.80 |

1. **Did it learn?** Yes: training success 7% at 100k steps → ~70% at 3–4M steps; reward 50 → 128
   (`media/training_curve.png`).
2. **Better than the fixed PPO on randomized episodes?** Sampled 32/50 vs 9/50 (paired McNemar p < 0.001);
   deterministic 25/50 vs 19/50 (p = 0.15, not significant). The expert is still better (40/50).
3. **Still works on the fixed task?** Deterministic 14/20 vs 15/20 (p = 1.0); sampled 8/20 vs 7/20.
4. **Most obvious failures:** long routes (150–250 m) through intersections (sampled 10/22 vs 22/28 on 80–150 m);
   deterministic also at density 0.3 (2/12). Goal-window size made no visible difference.
5. **Rewards unchanged?** Yes. MetaDrive's reward code and coefficients are untouched; only the arrival-window
   size (2.5 m / 5 m) varies, the +10 success reward is the same.

Per-condition counts, paired tests: `results/summary.json`; per episode: `results/episodes_random.csv`,
`results/episodes_fixed.csv`.

## Randomized training configuration (`randomized_env.py`)

| Factor | Setting |
|---|---|
| Map | MetaDrive procedural, `map=3` blocks, new seed every episode (training seeds 0–4999; test 100000–100049). `block_dist_config`: MetaDrive v2 weights with ramps/roundabouts/forks set to 0 → Curve 0.43, Straight 0.14, X 0.21, T 0.21 |
| Spawn / destination | Random socket road, lane, position; destination = reachable socket road; route 80–250 m (250 m: drivable in 30 s). Sampler and BFS from `expert_policy_baseline/evaluate_expert.py`; MetaDrive's route asserted equal. Spawns < 10 m from a car re-sampled |
| Goal window | ±2.5 m or ±5 m (MetaDrive default 5 m), via one override of `_is_arrive_destination` (used by both the success reward and termination) |
| Traffic | Density 0.0 / 0.1 / 0.2 / 0.3; mode fixed to `respawn` (trigger traffic never starts for mid-map spawns) |
| Unchanged | Reward, 259-dim `LidarStateObservation`, continuous action, horizon 300, `ppo_config()` imported from `static_goal/train_static_goal.py` (seed 0, batch 4000, official PPO values) |
| Only other change | 10 rollout workers instead of 4 (same 4000-step batches); `store_map=False` (map caching filled memory and stalled training in the first attempt, `logs/train_aborted_v1_stalls.log`) |

Smoke check (`results/smoke_randomization_summary.json`): 40 resets → 40 distinct maps, 40 spawn/destination pairs,
routes 80–246 m, all four densities (0–21 cars), both windows, block types S/C/X/T only.

## Reproduce (from `metadrive/`)

```bash
PY=~/.venvs/metadrive-static-goal/bin/python
$PY randomized_ppo_pilot/smoke_check.py
$PY randomized_ppo_pilot/evaluate.py testset
$PY randomized_ppo_pilot/train_randomized.py --timesteps 10000000 --time-limit 3600
$PY randomized_ppo_pilot/evaluate.py run --groups fixed_ppo_det,fixed_ppo_sampled,expert
./randomized_ppo_pilot/finish.sh        # copies checkpoint_final, curve, evaluates, tables, GIFs
```

## Files

`checkpoint_final/` (final checkpoint, iteration 1086), `media/` (training curve, `side_by_side.gif`, success/failure
GIFs for each policy, `media_index.json`), `results/`, `logs/`.

## Next time

- 2 more training seeds; a full-state version: `fullstate_random_env.py` (map-independent 137-dim full state,
  identical to the original on map X except ego x/y; `validate_fullstate.py`) and `train_randomized.py --obs fullstate`
  are ready but untrained. The existing fixed full-state PPO scores 1–2/50 on the randomized test set.
