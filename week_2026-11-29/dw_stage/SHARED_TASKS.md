# Four dynamic-waypoint goals and the shared HighwayEnv observation

Opt-in additions to the `dw_stage` experiments. With no new options, the task, observation (157), reward, success
test, model and run names are the historical ones.

MetaDrive keeps its own continuous steering/throttle actions, vehicle physics, procedural maps, reward functions and
RLlib PPO. This matches **goals and observations**, not the simulators.

## Options

| `train_stage.py` | env key | values (first = default) |
|---|---|---|
| `--goal` | `dw_goal` | `BACK`, `FRONT`, `LEFT`, `RIGHT`, `random` (uniform, drawn once per episode) |
| `--geometry` | `dw_geometry` | `legacy` (BACK 10 m only), `shared` |
| `--obs` | `dw_obs` | `native` (157), `native_task` (161), `shared` (81 raw, 88 features), `shared_masked` |
| `--success` | `dw_success` | `legacy`, `shared` |
| `--target-lane` | `dw_target_lane` | `stage` (the stage's rule), `middle` |

Rejected: `legacy` geometry with any goal but BACK; shared success with `lane_check=centre`; `middle` on stage OT;
any `dw_*` key through `--env-extra`.

### Goals (`geometry=shared`)

| goal | along the lane, from the target | lane | token |
|---|---|---|---|
| FRONT | +20 m | target's | 1 |
| BACK | -15 m | target's | 2 |
| LEFT | level | physically adjacent, left | 3 |
| RIGHT | level | physically adjacent, right | 4 |

MetaDrive lane 0 is the leftmost lane. FRONT/BACK walk successor/predecessor roads along the target's route. An
impossible goal is reported invalid with a reason (`no_left_lane`, `no_right_lane`, `no_successor_lane`,
`ambiguous_successor_lane`, `no_same_lane_point_behind`, `target_missing`, ...). Another goal is never substituted.
At reset an infeasible scenario is redrawn with the same goal (at most 50 maps, then an error). During an episode an
invalid goal ends it as `goal_invalid`.

### Success

| | along | across | other | hold | grace |
|---|---|---|---|---|---|
| `legacy` | <= 2.5 m | whole body in lane | heading <= 15 deg, speed <= 2 m/s, distance bound | 20 ticks | none |
| `shared` | < 5 m | < 1.8 m | speed <= 2 m/s | 5 ticks (0.5 s) | 3 ticks (0.3 s) |

Grace ticks keep the count but do not add to it. Under `shared`, a collision or off-road tick can never succeed and
clears the hold, and so does an invalid goal. A success on the last tick of the horizon counts.

### Observation modes

* `native_task`: the 157 native values + flags FRONT, BACK, LEFT, RIGHT.
* `shared`: one flat float32 vector in the order below. The task token (index 2) is replaced inside the model
  (`shared_embed_fc`) by `nn.Embedding(8, 8)`, so policy and value branches read 88 features. `--noise` applies as before.
* `shared_masked`: the same vector and model with the 16 `navigation` values set to zero.

| field | raw indices | field | raw indices |
|---|---|---|---|
| achieved_goal | 0-1 | passing_route | 28-29 |
| active_task_token | 2 | slot | 30-34 |
| anchor | 3-6 | slot_error | 35-37 |
| desired_goal | 7-8 | task_budget | 38-39 |
| goal_delta | 9-10 | task_progress | 40-45 |
| hold_progress | 11 | vehicles (7 x 5) | 46-80 |
| navigation | 12-27 | | |

## Training

```bash
cd week_2026-11-29/dw_stage
export PY=~/.venvs/metadrive-static-goal/bin/python PYTHONDONTWRITEBYTECODE=1 RAY_ADDRESS=local

# short pilot
$PY train_stage.py --stage S2 --method H --noise cap0.5 --goal FRONT --geometry shared --obs native_task \
    --success legacy --timesteps 20000 --milestones 20000 --tag smokefront
```

Experiment matrix (add `--timesteps`, `--milestones`, `--seed` as needed; all `--stage S2 --method H --noise cap0.5`):

| id | arguments after the common ones |
|---|---|
| M0 | `--tag m0` |
| M1 | `--tag m1 --goal BACK --geometry shared` |
| M2 | `--tag m2 --goal BACK --geometry shared --success shared` |
| M3 / M4 / M5 | `--tag m3 --goal FRONT --geometry shared --obs native_task --success shared` (M4: `LEFT`, M5: `RIGHT`) |
| M6 | `--tag m6 --goal random --geometry shared --obs native_task --success shared` |
| M7 | `--tag m7 --goal random --geometry shared --obs shared --success shared` |
| M8 | `--tag m8 --goal random --geometry shared --obs shared_masked --success shared` |

Run names add one token for non-default modes, e.g. `S2_H_cap0.5_m7_random-gshared-oshared-sshared_s0`. Each run writes
`run_config.json` (schema, resolved env, model, trainer settings, deadline, hold and grace ticks, git commit).

**Resuming.** `--restore <checkpoint>` needs the same goal, geometry, observation, success, target lane and model, and
a new `--tag`. `resume.sh` does not pass the new options, so call `train_stage.py` directly for these runs.

**`--env-extra`** changes do not alter the run name: add a `--tag`.

## Evaluation

```bash
$PY evaluate_stage.py build --stages S2                                      # M0
$PY evaluate_stage.py build --stages S2 --goal BACK --geometry shared        # M1, M2
$PY evaluate_stage.py build --stages S2 --goal FRONT --geometry shared       # M3 (likewise LEFT, RIGHT)
$PY evaluate_stage.py build --stages S2 --goal random --geometry shared      # M6, M7, M8: 25 episodes per goal
$PY evaluate_stage.py run --runs <run>,<run> --set validation --modes det,stoch --tag m678
```

The evaluator rebuilds each run from its `run_config.json` (older runs: the historical task). Manifests depend on goal,
geometry and target lane only, so observation and success ablations replay identical physical episodes. M0 and M1 use
different manifests. Results include per-goal outcomes, longest valid hold, final errors and `runtime_error` episodes
(which stay in the denominator). As before, checkpoints are labelled by step count rounded to the nearest 250k, so
very short runs all show as `0k`.

## Adaptations and differences from HighwayEnv

Reference: `mgvillafane/Marlav_HighwayEnv` @ `4d3dc1757ea8`, highway-env 1.12.1.

| topic | HighwayEnv | here |
|---|---|---|
| requested lane (navigation 2, 3) | lane commanded by the discrete lane actions | no equivalent with continuous control: the ego's current lane, so feature 2 is always 0 and feature 3 is the offset to the own lane centre |
| deadline in `task_budget` | 20 s per task | the MetaDrive horizon, 30 s. `--env-extra horizon=200` gives 20 s |
| task_budget count | completed / 6 | single goal: 0, terminal success 1 |
| lane width | 4 m | 3.5 m in physical metres, reference normalisers kept |
| coordinates | straight road x, y | route distance s and offset right of lane 0 along the target's route |
| car without route coordinates | cannot happen | placed in the road-tangent frame at the ego (exact on straight roads only) |
| ego/target/goal without coordinates, or invalid goal | cannot happen / see next row | all geometric fields zero; task fields kept |
| target lost | episode truncated, not an ego failure | episode terminates as `goal_invalid` |
| vehicle rows | within 200 m (Euclidean), nearest by longitudinal distance | the same (the report says only "distance-sorted") |
| observation container | Dict, int64 token | flat float32 Box; token holds an integer value and is cast in the model |

Differences from the handoff:

* The new logic lives in `stage_env.py`. `week_2026-11-22/dw_rl/dw_env.py` is unchanged because other experiments
  import it.
* The handoff's example `--tag smoke_front` works, but underscores in tags are best avoided in new run names.

## Read before interpreting results

1. **Goals do not stay valid equally long.** The target drives off the end of its route, and FRONT needs 20 m of road
   beyond it. Measured with a waiting ego, 40 episodes per cell:

   | | S2 median / 10th percentile | S5 median / 10th percentile | S5 still valid at 30 s |
   |---|---|---|---|
   | FRONT | 30.0 / 22.1 s | 25.6 / 15.8 s | 13/40 |
   | BACK | 30.0 / 25.1 s | 29.5 / 17.7 s | 19/40 |
   | LEFT | 30.0 / 25.7 s | 30.0 / 18.5 s | 22/40 |
   | RIGHT | 30.0 / 25.3 s | 28.6 / 17.3 s | 17/40 |

2. **Side goals change the scenario mix.** LEFT never has its target in lane 0, RIGHT never in lane 2. The goal draw is
   uniform; the scenarios given a goal are not. `--target-lane middle` removes this. On stages with target lane changes
   (S3/S4 rules) a side lane can also disappear mid-episode.
3. **`success=shared` changes the reward too.** H's partial bonus is divided by 3 checks instead of 4, and a 5-tick
   hold ends the episode earlier, which changes the terminal bonus. M2 vs M1 is not an observation-only comparison.
   H2's reward window stays 2.5 m under both presets.
4. **FRONT requires passing.** H's progress reward is unchanged and may penalise the detour.
5. **M7 vs M6** changes information and network input together. **M8 vs M7** removes only the 16 guidance values;
   `slot_error` and the other task fields remain.
6. **S6 traffic is not exactly reproducible** between two runs of identical code (true before this change as well).
7. Cross-simulator comparisons also differ in actions, dynamics, traffic, speeds, maps and PPO library. The HighwayEnv
   counterpart runs (H7/H8) belong to that repository and are not provided here.

## Tests

```bash
cd week_2026-11-29/dw_stage
$PY -m unittest discover -s tests -p 'test_*.py'
```

| file | covers |
|---|---|
| `test_legacy_regression.py` | historical configurations against rollouts recorded from commit `aadaca0` (S6 traffic episode 1 compared loosely) |
| `test_geometry.py` | offsets, sides, road transitions, curves, invalid and ambiguous cases, real procedural maps |
| `test_observation.py` | layout and a hand-calculated case |
| `test_reference.py` | every field, the in-slot test and the hold counter against fixtures recorded from the real reference code |
| `test_env.py` | goal sampling and replay, observation modes, success rules and precedence, target loss |
| `test_training.py` | embedding model, run names, sidecar, restore rules, manifests, per-goal summary |

`tests/gen_reference_fixtures.py` regenerates `hw_reference.json`; it needs a reference checkout and an unpacked
highway-env wheel (see its docstring).
