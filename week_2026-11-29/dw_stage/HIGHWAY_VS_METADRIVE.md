# HighwayEnv run vs. our MetaDrive runs

A side-by-side of the HighwayEnv single-goal run and our five MetaDrive runs (baseline and four ablations): what is
different in the task, observation, reward, training, and above all what each was **evaluated on**.
Setup and commands are in [HIGHWAY_BASELINE.md](HIGHWAY_BASELINE.md); the raw tables are in `results/highway_report.md`.

All MetaDrive numbers are **one training seed (0), 1.5M steps**. The HighwayEnv number is one seed (7).

## 1. Summary

1. **The baseline (`base`) lands close to HighwayEnv, but the two are not statistically separable.** Test success 91%
   (95% interval 84-95) against 96% (90-98), Fisher exact test p = 0.25 on 100 episodes each. Mean time to success is the
   same (4.82 s vs 4.84 s).
2. **The failure patterns are different.** HighwayEnv fails only on FRONT (14/18), all four failures being collisions with
   the car in the rightmost lane. `base` is strong on FRONT (24/25) and loses episodes on BACK and RIGHT, all by leaving
   the road (a failure HighwayEnv cannot have).
3. **The MetaDrive PPO settings beat the HighwayEnv-matched ones: `mdppo` 100/100 vs `base` 91/100 (p = 0.003).**
   `mdppo` is also not distinguishable from HighwayEnv's 96 (p = 0.12). It learns more slowly at first (0% at 250k) and
   is at 100% from 1M.
4. **With the HighwayEnv-matched PPO, observation and reward changes show up on FRONT only:** 24/25 (`base`), 11/25
   (`nonav`), 7/25 (`nativeobs`), 0/25 (`mdreward`). BACK, LEFT and RIGHT stay mostly at 80-100% in all setups.
5. **Not tested:** whether those FRONT gaps survive under the MetaDrive PPO settings (the ablations were all run with the
   HighwayEnv-matched PPO), and anything about seed-to-seed variation.
6. **The evaluations are not like-for-like** (section 7): different simulators, different 100 episodes, different goal
   mix, and HighwayEnv reuses its monitoring seeds as its final test.

## 2. What is compared

| | HighwayEnv | MetaDrive |
|---|---|---|
| run | `ppo_maneuver69_notrack_side10_seed7_1p5m` | `base`, `nonav`, `nativeobs`, `mdreward`, `mdppo`; seed 0 |
| source | `mgvillafane/Marlav_HighwayEnv` @ `4d3dc1757ea8`; copies of its result files in [reference/](reference/highway_ppo_maneuver69_notrack_side10_seed7_1p5m/PROVENANCE.md) | `runs/HW_*_s0`, `results/` |
| simulator | highway-env 1.12.1 (kinematic), PPO from Stable-Baselines3 | MetaDrive 0.4.3 (rigid-body physics), PPO from RLlib 2.2.0 |
| budget | 1.5M decisions, 4247.7 s on the authors' machine | 1.5M decisions; 1118-1827 s (see section 5) |
| seeds | 1 | 1 |

It is not the six-task Task Wrapper (chained goals, PASS, STATIC) of the 4 December report. Those numbers do not apply.

## 3. Task and environment

The first block matches by design. The rest are differences; the last column says what we know about the effect.

| topic | HighwayEnv | MetaDrive (all five setups unless noted) | effect |
|---|---|---|---|
| goals | one of FRONT +20 m, BACK -15 m, LEFT, RIGHT per episode | same | matched |
| success | within 5 m along, 1.8 m across, 2 m/s; 0.5 s hold, 0.3 s grace | same | matched |
| time | 30 s, 10 decisions per second | same | matched |
| road | straight, 3 lanes, 4 m wide | same (16 straight blocks, about 1 km) | matched |
| traffic | 1 car, constant speed 12-18 m/s, 35 m ahead of the ego | same | matched |
| ego start | 20 m/s, uniform lane | same | matched |
| car size | 5 x 2 m | 4.5 x 1.85 m | small; changes the exact collision and slot geometry |
| actions | 5 discrete: lane left, lane right, faster, slower, idle; built-in lane keeping and 7 speed targets (10-25 m/s) | continuous steering and throttle/brake; speed capped at 25 m/s (stage limit raised from MetaDrive's 22.2 m/s) | largest difference. Not isolated by any run |
| leaving the road | cannot happen (`offroad_terminal` False; lanes are kept) | possible; ends the episode as a failure | explains `base`'s BACK/RIGHT failures: all 9 are off-road |
| physics | kinematic bicycle, one 0.1 s step per decision | MetaDrive rigid body, 5 physics steps per decision | not isolated |
| lead car | highway-env vehicle at constant speed | speed forced every decision, lane keeping by PID | small |
| exploration | categorical over 5 actions | Gaussian over 2 actions, standard deviation capped at 0.5 | not isolated |
| dropout | 0.05 in the network | none (not in RLlib's network) | unknown |
| time limit | SB3 bootstraps the value at the 30 s cut | RLlib 2.2 treats it as terminal | unknown |

## 4. Observation

The HighwayEnv run uses 69 values. Ours is the same layout with extra task fields: 81 raw values, 88 after the task
token becomes an 8-value embedding.

| block | values | HighwayEnv | `base`, `mdreward`, `mdppo` | `nonav` | `nativeobs` |
|---|---|---|---|---|---|
| 7 nearest vehicles (presence, x, y, vx, vy; ego-relative, normalised) | 35 | yes | yes (same scales) | yes | no |
| desired goal, achieved goal, goal delta | 6 | yes | yes | yes | no |
| anchor car (x, y, vx, vy) | 4 | yes | yes | yes | no |
| slot one-hot | 5 | yes | yes | yes | no |
| slot error (along, across, speed) | 3 | yes | yes | yes | no |
| navigation / maneuver guidance | 16 | yes | yes | **all zero** | no |
| hold progress | 1 | no* | yes | yes | no |
| task progress, passing route, task budget | 10 | no* | yes (fixed values for one goal, plus time left) | yes | no |
| task token | 1 -> 8 | no* | embedding | embedding | no |
| MetaDrive full-state vector | 137 | no | no | no | yes |
| goal / target / fine-error features | 20 | no | no | no | yes |
| goal flags FRONT/BACK/LEFT/RIGHT | 4 | (in slot one-hot) | (in slot one-hot) | (same) | yes |
| **total** | | **69** | **88** | 88 | **161** |

\* The 69-value layout is inferred: our 81 raw values minus these 12 add up to 69, and the run's config says
`observation_schema: legacy`. I did not compare the reference's legacy field list line by line.

### Additions beyond the 69 values (12 raw values, 19 features after the embedding)

They come from the six-task Task Wrapper schema, which our shared observation keeps so that later multi-goal runs can
reuse it. In these single-goal runs most are constant or repeat the slot one-hot:

| field | size | content in these runs | new information? |
|---|---|---|---|
| hold progress | 1 | share of the 0.5 s hold completed so far (0-1) | yes: how close the success hold is to done |
| task budget | 2 | `[0, time left / 30 s]` while running; `[1, 0]` after success | yes: the only clock the policy has |
| task token | 1 -> 8 | learned embedding of the goal (`DONE`, `FRONT`, `BACK`, `LEFT`, `RIGHT`) | no: repeats the slot one-hot |
| task progress | 6 | one-hot over `BACK`, `SIDE`, `PASS`, `FRONT`, `DONE`, `STATIC`; LEFT and RIGHT both map to `SIDE`; `PASS` and `STATIC` stay 0 | no: repeats the goal, plus a DONE flag |
| passing route | 2 | `[goal is LEFT, goal is RIGHT]`; it does **not** describe a PASS maneuver | no: repeats the slot one-hot |

`PASS_LEFT`, `PASS_RIGHT` and `STATIC` exist only as unused token entries (their embeddings are never trained) and as
the zero `PASS` and `STATIC` slots of task progress. There is no PASS goal in the geometry, success rule or reward of
any run here. So the genuinely new inputs are hold progress, time left and the done flag; the rest is redundant. Whether
they help or hurt was not tested (`nonav` zeroes only the 16 navigation values).

How closely our encoding follows HighwayEnv: `tests/test_reference.py` compares every field of 156 states and 25 hold
sequences against fixtures recorded from the real HighwayEnv code, and they agree. Known adaptations:

| item | HighwayEnv | MetaDrive |
|---|---|---|
| requested lane (navigation 2, 3) | lane commanded by the last lane-change action | the current lane, so one feature is always 0 |
| preferred speed clip | 10-25 m/s in this run | 5-25 m/s (the report's definition) |
| lane width in features | its 4 m lanes | 4 m on the HW stage, so same |
| vehicles outside the route frame | n/a | placed in the road-tangent frame (exact on straight roads) |

`nonav` zeroes the 16 navigation values; the layout and network are otherwise unchanged. `nativeobs` uses a different
observation altogether and has no navigation features at all.

## 5. Reward and training

### Reward (per decision, 0.1 s)

| term | HighwayEnv, and `base`, `nonav`, `nativeobs`, `mdppo` ("HW") | `mdreward` (MetaDrive reward "H") |
|---|---|---|
| success | +50 once | +10, plus 1.0 x (target speed x time left) and 0.3 per remaining tick |
| collision | -50 | -5 |
| off road | -50 (we count it as a collision) | -5 |
| timeout | -10 once | none |
| time cost | -0.05 | none |
| in the slot | +0.2 when all success checks pass | up to +0.3, proportional to the checks met, within 5 m along and one lane across |
| distance progress | 0.1 x distance gained | 1.0 x distance gained to the live goal, sideways counted 3x, clipped to 2 m per step |
| route progress | 0.5 x decrease of route cost = abs(along error) + 2 abs(lateral error) + abs(preferred - ego speed) | none |
| FRONT side milestone | +10 once, on first reaching a side slot | none |

The route cost formula is tested against the reference code. Other HW terms follow the run's `EXPERIMENT.md`; only the
route cost has a differential test. Return scales differ by roughly 6x between HW and H (mean test reward 65 vs 406),
so rewards cannot be compared across `mdreward` and the others.

### PPO

| setting | HighwayEnv (SB3) | `base`, `nonav`, `nativeobs`, `mdreward` | `mdppo` (RLlib defaults, as in earlier runs) |
|---|---|---|---|
| parallel collectors x steps | 4 envs x 250 | 4 workers x 250 | 5 workers x 200 |
| steps per update | 1,000 | 1,000 | 20,000 |
| updates in 1.5M steps | 1,500 | 1,500 | 75 |
| minibatch / passes | 250 / 5 | 250 / 5 | 256 / 10 |
| gradient steps in total | 30,000 | 30,000 | about 58,000 |
| learning rate | 1e-4 | 1e-4 | 3e-4 |
| gamma / GAE lambda | 0.99 / 0.95 | 0.99 / 0.95 | 0.99 / 0.95 |
| clip range | 0.2 | 0.2 | 0.3 |
| entropy bonus | 0.01 | 0.01 | 0 |
| value loss weight | 0.5 | 0.5 | 1.0 |
| value clip | none | none (set to 1e9) | 10 |
| gradient norm clip | 0.5 | 0.5 | none |
| KL penalty | none | none | 0.2 start, adaptive |
| network | 256-256 tanh, separate actor and critic, dropout 0.05 | 256-256 tanh, separate value branch, no dropout | same |
| action noise | categorical | Gaussian, std capped at 0.5 | same |

The `highway` preset is "as far as RLlib has them": no dropout, no time-limit bootstrapping, different initialisation and
advantage handling.

Wall time (our runs shared the machine two at a time, so they are slower than a lone run): `base` 1725 s, `nonav` 1698 s,
`nativeobs` 1827 s, `mdreward` 1473 s, `mdppo` 1118 s. HighwayEnv: 4248 s on its authors' machine.

## 6. What each ablation changes

| setup | change from `base` | the HighwayEnv difference it probes | result (test, deterministic) |
|---|---|---|---|
| `base` | none | none | 91 |
| `nonav` | navigation features zeroed | how much guidance the policy needs | 86 |
| `nativeobs` | MetaDrive observation (161) instead of the 88 | observation design | 82 |
| `mdreward` | MetaDrive reward H | reward shaping | 59 |
| `mdppo` | RLlib default PPO settings, 5 workers | PPO configuration | 100 |

Caveats: `mdreward` also changes return scale and the critic's target. `nativeobs` changes the network input width and
drops the embedding. `mdppo` changes about ten settings together, so I cannot say which one matters. None of the
ablations probes the discrete-vs-continuous action difference.

## 7. Evaluation context

This is the part most likely to be misread. The two numbers are not measured the same way.

| | HighwayEnv | MetaDrive |
|---|---|---|
| number of episodes | 100 per evaluation | 100 validation + 100 test |
| scenarios | seeds 10000-10099 of its own environment | 100 pre-generated start states per set (one straight road each: `map_seed` 200000 validation, 100000 test) |
| are they independent of what we looked at? | **no**: the same 100 seeds monitor training at every 250k steps and give the final number. The run's `EXPERIMENT.md` says the reused seeds "are not an independent test set". It also saves a `best_evaluation.json` (we report its final 1.5M evaluation, not the best) | validation (all six checkpoints) is separate from test (final checkpoint only, looked at once) |
| goal mix | sampled: FRONT 18, BACK 27, LEFT 33, RIGHT 22 | fixed: 25 each |
| goal lane | sampled; FRONT with the car in the rightmost lane: only 4 episodes | FRONT target lane: 9 / 7 / 9 episodes in lanes 0 / 1 / 2 (test) |
| action selection | deterministic (documented in the project's README and the 2M comparison run) | deterministic **and** sampled (std capped at 0.5) |
| failure categories | success, collision, timeout (no off-road) | success, vehicle crash, off road, timeout |
| per-goal sample | 18-33 episodes | 25 episodes |
| checkpoints | 250k, 500k, ..., 1.5M | validation: same; test: 1.5M only |
| model selection | none stated, but a "best" file exists | none: final checkpoint |

Both use the same task parameters (35 m gap, 12-18 m/s car, 20 m/s ego start, 30 s) and the same success rule. Our
episodes are generated from the same distribution as training; only the random draws differ.

**How wide is "100 episodes"?** Success 91 has a 95% interval of 84-95; 96 has 90-98; 82 has 73-88. Differences below
about 8 points cannot be distinguished. Per goal (25 episodes) the interval is far wider: `base` FRONT was 21/25 on
validation and 24/25 on test, from the same checkpoint.

## 8. Results

### Success over training (100 validation episodes, deterministic; HighwayEnv: its 100 seeds)

| setup | 250k | 500k | 750k | 1M | 1.25M | 1.5M |
|---|---|---|---|---|---|---|
| HighwayEnv | 85 | 96 | 89 | 95 | 95 | 96 |
| `base` | 92 | 95 | 99 | 98 | 96 | 91 |
| `nonav` | 75 | 90 | 84 | 84 | 84 | 86 |
| `nativeobs` | 75 | 84 | 76 | 75 | 75 | 82 |
| `mdreward` | 16 | 83 | 42 | 75 | 58 | 63 |
| `mdppo` | 0 | 56 | 91 | 100 | 100 | 100 |

`base` peaks at 750k and then drifts down to 91, on validation and on test. HighwayEnv's final value comes after a dip at 750k.

### Final checkpoint, test set (HighwayEnv: its 100 seeds at 1.5M)

Success in %, with the number of episodes per goal; 95% interval for the total.

| setup | total (95% interval) | FRONT | BACK | LEFT | RIGHT | crash | off road | timeout | mean s to success |
|---|---|---|---|---|---|---|---|---|---|
| HighwayEnv | 96 (90-98) | 14/18 | 27/27 | 33/33 | 22/22 | 4 | - | 0 | 4.84 |
| `base` | 91 (84-95) | 24/25 | 22/25 | 25/25 | 20/25 | 0 | 9 | 0 | 4.82 |
| `nonav` | 86 (78-91) | 11/25 | 25/25 | 25/25 | 25/25 | 14 | 0 | 0 | 4.85 |
| `nativeobs` | 82 (73-88) | 7/25 | 25/25 | 25/25 | 25/25 | 10 | 8 | 0 | 5.38 |
| `mdreward` | 59 (49-68) | 0/25 | 17/25 | 20/25 | 22/25 | 12 | 13 | 16 | 5.82 |
| `mdppo` | 100 (96-100) | 25/25 | 25/25 | 25/25 | 25/25 | 0 | 0 | 0 | 4.84 |

With sampled actions: 92, 64, 80, 61, 100 for the five setups in the same order. `nonav` loses most (86 -> 64: FRONT 5/25,
LEFT and RIGHT 17/25), so it is the setup most sensitive to action sampling.

### Are the differences real? (Fisher exact test, test set, deterministic)

| comparison | p | reading |
|---|---|---|
| `base` vs HighwayEnv | 0.25 | not distinguishable |
| `base` vs `nonav` | 0.38 | not distinguishable in total (FRONT alone: 24/25 vs 11/25 is clear) |
| `base` vs `nativeobs` | 0.097 | borderline in total (FRONT alone is clear) |
| `base` vs `mdreward` | < 0.001 | clear |
| `base` vs `mdppo` | 0.003 | clear |
| `mdppo` vs HighwayEnv | 0.12 | not distinguishable |

One seed per setup: a seed-to-seed spread is unknown, so these tests only measure episode noise within one trained
policy, not training noise.

### How the failures differ

| | HighwayEnv | `base` | `mdppo` |
|---|---|---|---|
| where it fails | FRONT only (collision); with the car in the rightmost lane 0/4 | BACK 3, RIGHT 5, FRONT 1: all off-road | none |
| action noise at the end (median std, steer / throttle) | n/a | 0.02 / 0.47 | 0.11 / 0.25 |

## 9. What we can and cannot conclude

**Reasonably supported**
- A MetaDrive policy trained with a HighwayEnv-matched reward, observation and PPO settings reaches about the HighwayEnv
  level (91 vs 96, not separable) in similar time to success.
- Navigation features, the HighwayEnv-style observation and its reward are each associated with much better FRONT
  results than the alternatives under the HighwayEnv-matched PPO.
- The RLlib default PPO settings do better than the HighwayEnv-matched ones on this task in MetaDrive.

**Not supported**
- Which single difference (actions, physics, size, off-road, PPO library) explains the remaining gap to HighwayEnv.
- That the observation and reward findings hold under the MetaDrive PPO settings, or for other seeds.
- That `mdppo` beats HighwayEnv: 100 vs 96 is within episode noise.

**Unresolved**
- Whether HighwayEnv's evaluation used the deterministic action in this run (documented for related runs, not in this
  run's `EXPERIMENT.md`).
- The exact 69-field list (inferred).
- Effect of dropout 0.05 and of time-limit bootstrapping (not reproduced).

## 10. Suggested next experiments

1. Seeds 1 and 2 for `base` and `mdppo` (about 2 hours).
2. `nonav`, `nativeobs`, `mdreward` again with the MetaDrive PPO settings, to see whether FRONT still separates them.
3. Split `mdppo` into pieces (learning rate, batch size, entropy, clipping) to find which setting matters.
4. Evaluate HighwayEnv's checkpoint on a fresh set of seeds, so both sides have an independent test.
