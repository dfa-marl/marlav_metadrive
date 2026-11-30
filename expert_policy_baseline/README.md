# MetaDrive's built-in PPO expert as a REACH baseline

This folder takes the pretrained "PPO expert" that ships with MetaDrive and evaluates it, without retraining, on
the **REACH** task. REACH succeeds when the ego enters MetaDrive's destination region (`info["arrive_dest"]`); it
does not have to stay there. Nothing in `static_goal*/` or `upstream/` was modified.

![success](media/expert_success.gif) ![failure](media/expert_failure.gif)

*Left: reference condition, seed 10000. The expert succeeds in 644 steps. Right: seed 10001. It hits a vehicle at
the intersection after 653 steps. The green box is MetaDrive's exact arrival region. Both GIFs were re-simulated
from their seeds and reproduce the evaluation rows step for step.*

## Answer in one paragraph

MetaDrive 0.4.3 (commit `fe54b03`) contains
`from metadrive.policy.expert_policy import ExpertPolicy`. It is one frozen RLlib-PPO actor network: a
275→256→256→4 tanh MLP. It outputs a **continuous** 2-D Gaussian action and, by default, **samples** from it.
There is **no built-in discrete expert**. With `agent_policy=ExpertPolicy`, the ego is driven internally, and the
action passed to `env.step()` is ignored (verified to 0.000000 m). The expert is a strong **route follower**: with
no traffic it reaches the destination in 88–100% of episodes on every procedural map family we tried. It is a
weak **traffic driver**. On the reference map, success falls from 100% (no traffic) to 86% at density 0.1, 51% at
0.2, and 1% at 0.3. Almost all failures are vehicle collisions at intersections and curves, or timeouts behind
stopped traffic. It is a good **demonstration generator and sanity-check ceiling for traffic-free REACH**, but not
a strong benchmark in dense traffic.

---

## 1. What `ExpertPolicy` actually is (confirmed from the installed source)

Everything below was read from `upstream/metadrive/` (installed editable, `metadrive.__file__` points there) and
checked by running [inspect_expert.py](inspect_expert.py). Its full output is
[results/expert_inspection.json](results/expert_inspection.json) and [logs/inspect_expert.log](logs/inspect_expert.log).

```python
# upstream/metadrive/policy/expert_policy.py  (the whole class)
from metadrive.examples import expert
class ExpertPolicy(BasePolicy):
    def act(self, agent_id=None):
        action = expert(self.control_object)        # deterministic=False by default -> sampled
        self.action_info["action"] = action
        return action
```

| Item | Finding | Source |
|---|---|---|
| Import works? | Yes, in 0.4.3 / `fe54b03` | `policy/expert_policy.py` |
| Backend | `examples/ppo_expert/__init__.py` uses `torch_expert` if `import torch` succeeds, otherwise `numpy_expert` (bare `except`). In our venv this is **torch**. Both give the same mean action (max diff 1.4e-6). | `examples/ppo_expert/` |
| Weights | `upstream/metadrive/examples/ppo_expert/expert_weights.npz` (511,659 bytes, sha256 `ed66fed9…`). The value head was stripped (`remove_useless_state.py`). | |
| Architecture | `Linear(275,256) → tanh → Linear(256,256) → tanh → Linear(256,4)`, 137,476 parameters. Layer names `default_policy/fc_1`, `fc_2`, `fc_out` are RLlib's default fully-connected model. | `numpy_expert.py` docstring + npz shapes |
| Output | 4 numbers = `[mean_steer, mean_throttle, log_std_steer, log_std_throttle]`. The std depends on the state (it is a network output, not a free parameter). | `torch_expert.py` |
| Sampled or deterministic | `expert(vehicle, deterministic=False, need_obs=False)`, and `ExpertPolicy` calls it with the default, so it **samples** `N(mean, exp(log_std))`. `deterministic=True` returns the mean (MetaDrive's own tests use it). | signature check |
| Action space | **Continuous**, 2-D `[steering, throttle/brake]`. The expert does **not** clip. `BaseVehicle._preprocess_action` clips to [-1, 1]. The mean throttle exceeds 1 on about 5% of steps (always clipped). | `base_vehicle.py` |
| Steering range | [-1, 1] × `max_steering`. That is ±40° at the front wheels for the default vehicle. | `_set_action` |
| Throttle/brake range | [-1, 1]. Values > 0 give engine force (`max_engine_force` = 759.5 for the default vehicle); values < 0 give brake force (`max_brake_force` = 89.5). The speed cap is 80 km/h. | `_apply_throttle_brake` |
| Observed action statistics | Over one reference episode, mean steering was in [-0.17, 0.10] and mean throttle in [-0.79, 1.38]. Std was about 0.012 (steering) and 0.14 (throttle), with a maximum of 0.36. | inspect_expert.py |

### Why it is called a "PPO expert"

The weights are the actor of an **RLlib `PPOTrainer` checkpoint** (`checkpoint_417`). Two scripts shipped beside
them show this. `_evaluate_expert.py` builds a `PPOTrainer` on `GeneralizationRacing` with
`num_scenarios=10000` and restores `checkpoint_417/checkpoint-417`. `remove_useless_state.py` converts that
checkpoint into the `.npz` file (it removes the optimizer and value-network variables). The repository does not
record training details (MetaDrive version, steps, seeds, reward). "Expert" only means "a well-trained policy";
it is not a planner or a privileged controller.

### Observation it requires (275-dim, built by the expert itself)

The expert does **not** use the env's observation. On every call it builds its own `LidarStateObservation`. It
temporarily overrides the vehicle config with `lidar=dict(num_lasers=240, distance=50, num_others=4, noise 0)`,
`side_detector.num_lasers=0`, `lane_line_detector.num_lasers=0`, `random_agent_model=False`, then restores the
config. The env's own observation stays at MetaDrive's default of 259 dims (240 rays, `num_others=0`) and is unused.

| Indices | Group | Features (all normalised to [0, 1]) |
|---|---|---|
| 0–8 | ego (9) | distance to left and right road border; heading difference to the reference lane; speed; current steering; last throttle; last steering; yaw rate; lateral offset in the lane |
| 9–18 | navigation (2 checkpoints × 5) | checkpoint forward distance, right-hand distance (both clipped at 50 m), bend radius, bend direction, bend angle of the lane ending at that checkpoint. **`obs_correction` replaces indices 10 and 15 with `1 - x`**, which adapts the training run's old coordinate convention. |
| 19–34 | 4 nearest vehicles × 4 | relative x, relative y (÷ 50 m), relative vx, relative vy (÷ max speed), taken from LiDAR-detected vehicles |
| 35–274 | LiDAR | 240 rays, 50 m, dynamic-world objects (vehicles, traffic objects). Road edges enter only through indices 0–1. |

The destination enters **only through the navigation features**. These are the next two checkpoints of the route
that `NodeNetworkNavigation` computes to `vehicle_config["destination"]`. The expert never sees the goal itself.

### Supported maps and road networks

- **PG (procedural) maps with `NodeRoadNetwork` and `NodeNetworkNavigation`.** That is `MetaDriveEnv` and the
  envs built on it: SafeMetaDrive, MARL, top-down. The docs say the same.
- **Not ScenarioEnv (real-world nuScenes/Waymo maps).** Its `TrajectoryNavigation` has 22 navigation features, so
  the expert's observation would be 287-dim. Verified on the bundled nuScenes data: in a fresh process the expert
  raises `AssertionError: Observation not match`; after another env in the same process it fails with
  `mat1 and mat2 shapes cannot be multiplied (1x287 and 275x256)`.

### Hard-coded assumptions and limitations found in the source

1. The observation is fixed at 275 dims. `random_agent_model=True` (global config) adds 2 dims and breaks it.
2. The observation object is a **module-level cache** built from the first env's config in the process. The
   `== 275` assertion runs only on first use.
3. The env must register a `"lidar"` sensor. `MetaDriveEnv` does by default.
4. The sampling noise comes from the **global torch (or numpy) RNG, which MetaDrive does not seed**, so the
   official `ExpertPolicy` is not reproducible unless you seed it. We seed it per episode.
5. The training-era coordinate fix (`obs_correction`) and vehicle dynamics are frozen. MetaDrive's own
   `tests/test_policy/test_expert_performance.py` says *"We change the ego vehicle dynamics! So the expert is not
   reliable anymore!"*, and its success-rate assert in traffic is commented out.
6. `ExpertPolicy` ignores the env's action space. `discrete_action=True` has no effect on it (checked: 0% of
   applied actions fell on the 5×5 grid).

## 2. Who drives? (`env.step()` input vs `agent_policy`)

`env.step(a)` stores `a` in `engine.external_actions`. `AgentManager.try_actuate_agent` then calls
`policy.act(agent_id)` for the ego and passes the result to `vehicle.before_step()`. `EnvInputPolicy`, MetaDrive's
default, reads `external_actions`. `ExpertPolicy.act` never reads it. **So with `agent_policy=ExpertPolicy`, the
action passed to `env.step()` is ignored.** `info["action"]` and `info["raw_action"]` hold what the expert applied.

We checked this three ways. The first is from [inspect_expert.py](inspect_expert.py), seed 10003; the other two
ran in every evaluation episode.

| Policy | Input A = [1, 1] vs input B = [-1, -1] |
|---|---|
| `ExpertPolicy` (official, sampled; torch seeded) | same 711 steps, success/success, max position difference **0.000000 m** |
| `DeterministicExpertPolicy` | same 716 steps, success/success, **0.000000 m** |
| `EnvInputPolicy` (control) | 8 vs 1000 steps, off-road vs timeout: here the input *is* the action |

- In all 3,400 evaluation episodes, the input to `env.step()` was a **constant full brake** `[0, -1]`. Episodes
  still reached the destination, and the applied action differed from the input every time
  (`input_action_ignored = 1` for every row).
- Every episode asserts that the ego's policy object is the expected expert class.

## 3. Continuous or discrete?

- **Built-in continuous expert: yes.** It is the only learned driving policy shipped with MetaDrive 0.4.3.
  `expert_weights.npz` is the only weight file in the package outside `assets/`.
- **Built-in discrete expert: no.**
  - `discrete_action` / `use_multi_discrete` only change `EnvInputPolicy`'s input space. They do not discretise
    the expert.
  - `LaneChangePolicy` takes discrete *commands* (left, keep, right × throttle levels) and turns them into
    continuous control with PID controllers. It is an action interface, not a learned expert.
  - `IDMPolicy` is the rule-based traffic model, not an RL expert.
  - The SAC "expert" mentioned in `documentation/source/multigoal_intersection.ipynb` has no weights in the package.
- **Not implemented, to keep it separate:** a *quantised* expert. It would be a policy subclass that snaps the
  expert's mean action to the nearest point of MetaDrive's discrete grid (`discrete_steering_dim` ×
  `discrete_throttle_dim`, default 5×5, the same mapping as `EnvInputPolicy.convert_to_continuous_action`). It
  would be a new, non-official baseline, reported under its own name. Its gap to the continuous expert would
  measure the cost of discretisation.

## 4. How this differs from training our own PPO

| | MetaDrive `ExpertPolicy` | Our PPO (e.g. `static_goal/`) |
|---|---|---|
| Training | none here; frozen RLlib checkpoint from MetaDrive's authors | trained by us with RLlib 2.2 |
| Observation | its own 275-dim vector (4 nearest vehicles + 240 LiDAR rays), independent of the env's observation | the env's observation (259-dim default) |
| Action | sampled from N(mean, state-dependent std), not clipped | our network; MetaDrive clips |
| Task knowledge | the destination only through MetaDrive's route checkpoints | the same navigation features, plus anything we add (for example DFA state) |
| Control path | `agent_policy` (inside the engine) | `env.step(action)` via `EnvInputPolicy` |
| Changing it | not possible without retraining; we may only choose mean or sample | everything is ours |

## 5. Evaluation design (and the reason for every setting)

Every condition is a plain `MetaDriveEnv` with `agent_policy` set to the expert. Each condition changes **one
factor relative to its parent** ([configs.py](configs.py)). We ran 100 episodes per condition and per expert mode,
with scenario seeds 10000–10099. That is 17 conditions × 2 modes × 100 = 3,400 episodes.

| Setting | Value | Why |
|---|---|---|
| `agent_policy` | `ExpertPolicy` (official, unchanged) or `DeterministicExpertPolicy` | The subclass only calls `expert(vehicle, deterministic=True)`. Weights, std and observation are untouched. |
| Episode seeds | 10000–10099 (`num_scenarios=100, start_seed=10000`) | The expert's reference script used `GeneralizationRacing` seeds 0–9999, so we use seeds above that range. The same seeds are used for every condition and mode, so episodes are paired. |
| Success | MetaDrive's `arrive_dest`, unchanged | `_is_arrive_destination`: within ±5 m of the end of `navigation.final_lane`, laterally inside the final road |
| Reward, termination, horizon | MetaDrive defaults (horizon 1000 steps = 100 s, `dt` = 0.1 s) | Not tuned for the expert. A timeout is `max_step` without arrival. |
| Reference map | `map_config = {type: PG_MAP_FILE, config: results/ref_map_SCXS_seed0.json}` | `SCXS` = Straight → Curve → 4-way intersection → Straight, generated once with seed 0. With MetaDrive's `PG_MAP_FILE` method the geometry is **identical for every seed**, while traffic and spawn lane still follow the seed. The last block has one socket, so the default destination is unique (456 m route through the intersection). |
| Traffic | `traffic_density` 0.2, `traffic_mode="trigger"` (MetaDrive defaults except density) | The density was specified in the task. |
| Spawn | MetaDrive default: first road, `random_spawn_lane_index=True`, 5 m in | |
| Expert RNG | `torch.manual_seed(seed); np.random.seed(seed)` after reset | Makes sampled episodes reproducible and paired. MetaDrive does not seed this RNG. |
| One fresh env per episode | create, `reset(seed)`, run, close | Needed for exact reproducibility (see §8.3). |
| `env.step()` input | constant full brake `[0, -1]` | Ignored by design (§2). If it were used, nothing could reach the goal. |
| `log_level=50` | silence MetaDrive's INFO lines | |

**Ablation ladder.** Each condition's parent is the reference unless noted in parentheses.

- **Maps** (`map_SCXS_geom`, `map_CCC`, `map_XTXTS`, `map_rORS`, `map_random3`).
  - `map_SCXS_geom` keeps the block sequence but samples the geometry per seed. This is MetaDrive's normal
    `map="SCXS"` behaviour.
  - The others then change the composition (parent: `map_SCXS_geom`): `CCC` and `XTXTS` (the maps in MetaDrive's
    own expert tests), `rORS` (on-ramp, roundabout, off-ramp), and `map=3` (MetaDrive's default of 3 random
    blocks, so 100 different maps).
  - **The same five maps without traffic** (parent: `density_0.0`) separate geometry from traffic.
- **Random reachable destination** (`dest_random`).
  - Spawn as in the reference. The destination is drawn uniformly from the block-socket roads (the same kind of
    road MetaDrive's `auto_assign_task` picks the default from).
  - A destination counts as reachable if `NodeRoadNetwork.bfs_paths` finds a route from the spawn road, the route
    starts on the spawn road and ends on that destination road, and the route is at least 80 m long (this
    excludes trivial targets).
  - We check after reset that `navigation.checkpoints` equals that route exactly.
  - Reachability must be checked explicitly: if no route exists, `set_route` silently falls back to the spawn
    road.
- **Random spawn and destination** (`spawn_dest_random`, parent `ref_respawn`).
  - The spawn road is uniform over socket roads in both directions, the lane is uniform, and the position along
    the lane is uniform in [5, L - 10] m. The destination is drawn uniformly from the reachable ones as above.
  - A spawn closer than 10 m to a traffic vehicle is re-drawn (0.46 re-draws per episode on average).
  - Overrides go through `agent_configs` (`spawn_lane_index`, `spawn_longitude`, `destination`) in the
    constructor config.
  - **Why the `ref_respawn` control is needed.** In Trigger mode, a block's traffic starts only when the ego drives
    onto that block's entry road, in order from the first block. An ego spawned mid-map never triggers it, so all
    traffic would stay parked. So the random-spawn condition uses MetaDrive's `traffic_mode="respawn"`, and
    `ref_respawn` (the reference with Respawn traffic) is its parent. Note that the same `traffic_density=0.2`
    gives **9 vehicles in Respawn mode but 23 in Trigger mode** on this map. The two modes interpret density
    differently.
- **Traffic density** 0.0, 0.1, 0.2 (= `ref`), 0.3, giving 0, 11, 23 and 34 vehicles.

## 6. Reproduce

```bash
cd "Capstone/metadrive/expert_policy_baseline"
PY=~/.venvs/metadrive-static-goal/bin/python      # venv from ../setup.sh (MetaDrive 0.4.3 @ fe54b03, torch)

$PY inspect_expert.py                             # Part 1/2/3 checks  -> results/expert_inspection.json
$PY evaluate_expert.py --smoke                    # 5 episodes x 2 modes, reference -> results/smoke/, media/smoke_ref_seed10000.gif
$PY evaluate_expert.py --conditions all --workers 12   # 3,400 episodes (~15 min on 12 CPU workers)
                                                  #   -> results/raw/, episode_results.csv/.json, summary.json, comparison.png
$PY evaluate_expert.py --media                    # re-simulates one success + one failure -> media/*.gif
$PY evaluate_expert.py --record dest_random sampled 10007 media/x.gif   # any single episode
```

Any episode is exactly reproducible from (condition, mode, seed), independent of worker or order.

## 7. Results

Smoke test (reference, seeds 10000–10004): the sampled expert had 4/5 successes and 1 vehicle collision. The
deterministic expert had 3/5, 1 collision and 1 timeout. The input was ignored in all 10 episodes
([results/smoke/smoke_episodes.csv](results/smoke/smoke_episodes.csv)).

![comparison](results/comparison.png)

How to read the table:
- **Veh.** = traffic vehicles at reset (mean). **Route m** = mean route length.
- **Timeout (stuck)** = timeout rate, and in brackets how many of those timeouts ended with the ego stopped behind
  a stopped vehicle less than 30 m ahead.
- Reward and length are mean ± sd. Time to destination is the mean over successful episodes only.
- 95% CIs are Wilson intervals. Object/building collisions and "other" outcomes never occurred (0 of 3,400).

### Official `ExpertPolicy` (sampled)

| Condition | Changed vs parent | Veh. | Route m | **Success** (95% CI) | Veh. coll. | Obj./bldg coll. | Off-road | Timeout (stuck) | Reward | Length (steps) | Time to dest. s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *Reference* |||||||||||| 
| `ref` | Fixed SCXS map instance, default spawn/destination, density 0.2 | 23 | 456 | **51%** (41–61) | 25% | 0% | 9% | 15% (14) | 409 ± 66 | 717 ± 176 | 73.5 |
| *Maps (density 0.2)* |||||||||||| 
| `map_SCXS_geom` | Same block sequence, geometry re-sampled per seed | 18 | 373 | **58%** (48–67) | 30% | 0% | 6% | 6% (5) | 327 ± 86 | 532 ± 189 | 58.5 |
| `map_CCC` | Three curves, geometry per seed | 22 | 444 | **58%** (48–67) | 27% | 0% | 11% | 4% (2) | 370 ± 121 | 596 ± 219 | 70.8 |
| `map_XTXTS` | Intersections + T-junctions, geometry per seed | 15 | 380 | **32%** (24–42) | 65% | 0% | 3% | 0% (0) | 203 ± 147 | 300 ± 201 | 54.7 |
| `map_rORS` | On-ramp, roundabout, off-ramp, straight | 30 | 505 | **0%** (0–4) | 53% | 0% | 20% | 27% (18) | 249 ± 84 | 591 ± 300 | – |
| `map_random3` | MetaDrive default: 3 random blocks per seed | 20 | 374 | **49%** (39–59) | 36% | 0% | 8% | 7% (5) | 278 ± 129 | 474 ± 260 | 57.1 |
| *Spawn / destination* |||||||||||| 
| `dest_random` | Destination sampled among reachable socket roads | 23 | 324 | **84%** (76–90) | 6% | 0% | 6% | 4% (4) | 319 ± 120 | 484 ± 237 | 45.9 |
| `ref_respawn` | Reference with Respawn traffic (control) | 9 | 456 | **90%** (83–94) | 1% | 0% | 9% | 0% (0) | 431 ± 117 | 518 ± 135 | 56.1 |
| `spawn_dest_random` | Spawn and destination sampled (parent: `ref_respawn`) | 9 | 241 | **73%** (64–81) | 17% | 0% | 10% | 0% (0) | 182 ± 126 | 225 ± 131 | 26.8 |
| *Traffic density* |||||||||||| 
| `density_0.0` | No traffic | 0 | 456 | **100%** (96–100) | 0% | 0% | 0% | 0% (0) | 469 ± 6 | 424 ± 9 | 42.4 |
| `density_0.1` | Density 0.1 | 11 | 456 | **86%** (78–91) | 6% | 0% | 8% | 0% (0) | 437 ± 91 | 508 ± 108 | 54.4 |
| `ref` | Density 0.2 | 23 | 456 | **51%** (41–61) | 25% | 0% | 9% | 15% (14) | 409 ± 66 | 717 ± 176 | 73.5 |
| `density_0.3` | Density 0.3 | 34 | 456 | **1%** (0–5) | 57% | 0% | 16% | 26% (18) | 294 ± 84 | 626 ± 302 | 93.2 |
| *Maps without traffic (parent: `density_0.0`)* |||||||||||| 
| `map_SCXS_geom_d0` | SCXS, geometry per seed | 0 | 373 | **100%** (96–100) | 0% | 0% | 0% | 0% (0) | 387 ± 55 | 391 ± 42 | 39.1 |
| `map_CCC_d0` | Three curves | 0 | 444 | **100%** (96–100) | 0% | 0% | 0% | 0% (0) | 459 ± 75 | 439 ± 52 | 44.0 |
| `map_XTXTS_d0` | Intersections + T-junctions | 0 | 380 | **98%** (93–99) | 0% | 0% | 2% | 0% (0) | 388 ± 59 | 451 ± 74 | 46.0 |
| `map_rORS_d0` | Ramps + roundabout | 0 | 505 | **88%** (80–93) | 0% | 0% | 12% | 0% (0) | 487 ± 112 | 520 ± 115 | 55.8 |
| `map_random3_d0` | 3 random blocks | 0 | 374 | **97%** (92–99) | 0% | 0% | 3% | 0% (0) | 380 ± 97 | 394 ± 81 | 40.1 |

### Deterministic (mean action) vs sampled, on the same seeds

The per-condition deterministic metrics are in [results/summary.json](results/summary.json) and the CSV. The paired
comparison:

| Condition | Sampled | Deterministic | Both succeed | Only sampled | Only det. | Neither | McNemar exact p |
|---|---|---|---|---|---|---|---|
| `ref` | 51% | 35% | 31 | 20 | 4 | 45 | 0.002 |
| `map_SCXS_geom` | 58% | 54% | 43 | 15 | 11 | 31 | 0.56 |
| `map_CCC` | 58% | 45% | 35 | 23 | 10 | 32 | 0.035 |
| `map_XTXTS` | 32% | 26% | 24 | 8 | 2 | 66 | 0.11 |
| `map_rORS` | 0% | 0% | 0 | 0 | 0 | 100 | 1 |
| `map_random3` | 49% | 39% | 32 | 17 | 7 | 44 | 0.064 |
| `dest_random` | 84% | 74% | 70 | 14 | 4 | 12 | 0.031 |
| `ref_respawn` | 90% | 83% | 82 | 8 | 1 | 9 | 0.039 |
| `spawn_dest_random` | 73% | 76% | 73 | 0 | 3 | 24 | 0.25 |
| `density_0.0` | 100% | 100% | 100 | 0 | 0 | 0 | 1 |
| `density_0.1` | 86% | 83% | 76 | 10 | 7 | 7 | 0.63 |
| `density_0.3` | 1% | 0% | 0 | 1 | 0 | 99 | 1 |
| maps without traffic (5) | 88–100% | 88–100% | identical except 2 vs 2 discordant on `rORS` | | | | 1 |

- **Over all conditions, the sampled expert wins 118 discordant seeds and the deterministic expert wins 51.** The
  difference appears only with traffic. Without traffic both modes agree on almost every seed.
- The deterministic expert is faster: 40.0 s vs 42.4 s to the destination at density 0, and fewer steps overall.
- **One possible mechanism, not tested:** the mean throttle is often at or above 1, where it is clipped, so noise
  can only *lower* the effective throttle. The sampled expert therefore drives a little slower, which helps in
  traffic.
- **Recommendation:** report the official sampled `ExpertPolicy` as *the* MetaDrive expert, and the deterministic
  one as a variant.

### What the ablations show

- **Traffic, not geometry, is what breaks the expert.**
  - On the reference map, success falls monotonically with density: 100% → 86% → 51% → 1%.
  - With no traffic, every map family reaches 88–100%, with 0 collisions. The only failures are off-road on
    roundabout blocks (12 in `rORS`, 3 in `random3`) and 2 on the first block of `XTXTS`.
  - At density 0.2 the same maps fall to 0–58%.
- **Where it fails.** Pooled over both modes:
  - 44% of vehicle collisions happen inside or entering 4-way intersections (X), 26% on curves (C), and 14% in
    roundabouts (O).
  - 53% of off-road failures happen on curves.
  - `XTXTS` mostly fails at its first intersection (median route completion at collision 0.18–0.19).
  - `rORS` fails in the roundabout. It reached 0/100 with traffic and 88/100 without.
- **Timeouts are mostly a traffic artefact, not hesitation.** 14 of 15 reference timeouts (and 18 of 26 at
  density 0.3) end with the ego stopped behind stopped traffic. We traced one (§8.1): a **Trigger-mode deadlock**.
- **Destinations.** `dest_random` (84%) beats `ref` (51%) mostly because many sampled routes are shorter and avoid
  the straight-through intersection. Success by destination:

  | Destination | Success | Route length |
  |---|---|---|
  | end of first straight | 25/25 | 121 m |
  | curve exit | 16/17 | 332 m |
  | intersection turn exit (socket 0, −90°) | 10/13 | 394 m |
  | intersection turn exit (socket 2, +90°) | 15/19 | 400 m |
  | intersection straight exit | 10/17 | 405 m |
  | final straight | 8/9 | 456 m |

  The 9 episodes that drew the default destination are identical to the matching `ref` episodes, as they should
  be.
- **Spawn.** With the same Respawn traffic, a random spawn and destination drops success from 90% to 73%. Spawns
  on reverse-direction roads succeed less often (61% vs 84%).
- **Respawn vs Trigger** at the same nominal density is mainly a vehicle-count difference: 9 vs 23 vehicles.
  `ref_respawn` at 90% is close to Trigger `density_0.1` (11 vehicles, 86%).

## 8. Failures and limitations

1. **Trigger-mode traffic deadlock** (MetaDrive traffic manager, not the expert).
   - Traced on seed 57 during development: the last block's vehicles stay parked across all three lanes until the
     ego reaches that block's trigger road. Earlier blocks' IDM vehicles queue behind them, stopped on exactly
     that trigger road. The ego waits behind the queue, correctly avoiding a collision, until the horizon.
   - These episodes count as timeouts, as MetaDrive scores them. `timeout_stuck_behind_stopped_traffic` flags them.
2. **Density is not comparable across traffic modes.** At `traffic_density=0.2` there are 23 vehicles (Trigger)
   vs 9 (Respawn). Compare conditions within a mode, or by vehicle count.
3. **Reproducibility needs a fresh env per episode.**
   - Replaying a seed in an env that has already run episodes diverges after about 30–90 steps, even with the
     deterministic expert and identical traffic at reset (see MetaDrive issue #758; MetaDrive's own determinism
     tests check only ≤ 50 steps at `rtol=1e-3`). Over 500–1000 steps with traffic, the divergence changes outcomes.
   - A fresh env replays bit-exactly, so we create one per episode. A first run that reused one env per condition
     got `ref` 41% instead of 51% ([logs/evaluate_full_v1_reused_env.log](logs/evaluate_full_v1_reused_env.log)).
     That 10-point gap is an honest measure of how sensitive single numbers are. It is also why we report CIs.
4. **The expert is only as good as its training distribution.** It was trained on an older MetaDrive with
   different vehicle dynamics (MetaDrive's own comment), and it has never seen goals other than route
   checkpoints.
5. **The horizon is the MetaDrive default (100 s).** The reference route takes 42 s without traffic and 73 s
   with it. Slow but safe driving in dense traffic can time out. This is part of the default task.
6. **Things not tested:** other vehicle models (`random_agent_model=True` breaks the expert), lane-count or
   lane-width randomisation, pedestrians, accidents or traffic objects (`accident_prob=0`), ScenarioEnv (not
   supported), and the multi-agent envs.

## 9. Using it for the DFA-conditioned work

- **As a benchmark:**
  - It is an upper reference for *traffic-free* REACH. 100% on the reference map and 97% on random 3-block maps
    with no traffic. A learned goal-conditioned policy should match it there.
  - It is a *weak* reference with traffic (51% at density 0.2). Beating it there is easy, so report both.
  - Use the same seeds (10000–10099), the same fixed map file, and the same `arrive_dest` success test, so results
    are paired seed by seed.
- **As a demonstration generator:**
  - Set any reachable destination (the `dest_random` sampler already guarantees reachability) and the expert
    drives the route to it.
  - For multi-stage DFA tasks, swap the destination when a sub-goal is reached. For example: reach A, then
    `navigation.set_route(current_lane, B)`. This has **not been tested yet.**
  - Record the env observation, the expert's 275-dim observation, `info["action"]`, and the DFA state. Keep only
    successful episodes: success is 84–100% in light or no traffic.
  - Because `expert(vehicle)` can be queried in any state, it can also label states visited by our own policy
    (DAgger), not only provide offline behaviour cloning data.
- **Caveats for imitation:**
  - The expert's actions are continuous. A discrete-action student needs an explicit, separately reported
    quantisation (§3).
  - Its observation (4 nearest vehicles, no side or lane-line detectors) differs from MetaDrive's default env
    observation.

## Files

| Path | What |
|---|---|
| [inspect_expert.py](inspect_expert.py) | Parts 1–3 checks: source, weights, observation, action head, who drives, discrete flag, ScenarioEnv, other experts |
| [evaluate_expert.py](evaluate_expert.py) | Smoke test, parallel evaluation, spawn/destination sampler, aggregation, GIF recording |
| [configs.py](configs.py) | Seeds, reference map, all 17 conditions, `DeterministicExpertPolicy` |
| [plot_results.py](plot_results.py) | `results/comparison.png` |
| `results/episode_results.csv`, `.json` | One row per episode (3,400): outcome flags, reward, length, time to destination, spawn, destination, route, vehicles, diagnostics |
| `results/summary.json` | Per condition and mode: rates with Wilson CIs, means ± sd, paired McNemar comparison |
| `results/expert_inspection.json` | Everything inspect_expert.py found |
| `results/ref_map_SCXS_seed0.json` | Block parameters of the fixed reference map |
| `results/raw/`, `results/smoke/` | Per-task raw rows; smoke-test rows |
| `media/expert_success.gif`, `expert_failure.gif`, `smoke_ref_seed10000.gif` | Top-down replays; `media_index.json` lists their seeds |
| `logs/` | Console logs of every run, including the discarded reused-env run |
