# A MetaDrive baseline comparable to the HighwayEnv single-goal runs

## Reference

HighwayEnv run `ppo_maneuver69_notrack_side10_seed7_1p5m` (`mgvillafane/Marlav_HighwayEnv` @ `4d3dc1757ea8`,
`baseline_dynamic_waypoint/`). It is the closest saved run to our task: one goal per episode (FRONT, BACK, LEFT or
RIGHT), one constant-speed car, 30 s episodes, 1.5M steps.

Its saved results (100 monitoring episodes, one training seed):

| steps | 250k | 500k | 750k | 1M | 1.25M | 1.5M |
|---|---|---|---|---|---|---|
| success % | 85 | 96 | 89 | 95 | 95 | 96 |

At 1.5M: collision 4, timeout 0; FRONT 14/18 (78%), BACK 27/27, LEFT 33/33, RIGHT 22/22.

It is not the six-task Task Wrapper of the 4 December report (chained goals, PASS, STATIC; 54.67%). Those numbers are
not comparable with anything here.

## Baseline

```bash
train_stage.py --stage HW --method HW --goal random --geometry shared --obs shared --success shared --ppo highway \
    --noise cap0.5
```

### Matched

| | both |
|---|---|
| goals | one per episode, uniform over four; FRONT +20 m, BACK -15 m, LEFT/RIGHT beside |
| success | within 5 m along, 1.8 m across, 2 m/s; 0.5 s hold, 0.3 s grace |
| road | straight, 3 lanes, 4 m wide |
| start | ego at 20 m/s in a uniform lane; car 35 m ahead, constant 12-18 m/s, uniform over lanes that offer the goal |
| time | 10 decisions per second, 30 s |
| reward per decision | +50 success, -50 collision, -10 timeout, -0.05, +0.2 while in the slot, 0.1 x distance gained, 0.5 x route-cost decrease, +10 once for FRONT on reaching a side slot |
| PPO | rollout 4 x 250, minibatch 250, 5 epochs, lr 1e-4, gamma .99, GAE .95, clip .2, entropy .01, value coef .5, grad norm .5 |
| network | separate 256-256 tanh actor and critic |

The route cost and observation formulas are tested against the reference code (`tests/test_reference.py`).

### Different

| topic | HighwayEnv reference | MetaDrive baseline | likely effect |
|---|---|---|---|
| actions | 5 discrete: lane left/right, faster, slower, idle; built-in lane keeping | continuous steering and throttle/brake | largest difference; harder control problem |
| speed range | commanded 10-25 m/s | free; can stop; capped at 25 m/s (MetaDrive's 22.2 m/s cap raised for this stage) | |
| leaving the road | impossible | possible; ends the episode, -50 | new failure type |
| physics, size | kinematic bicycle, car 5 x 2 m | MetaDrive rigid body, 4.5 x 1.85 m | |
| lead car | highway-env vehicle at constant speed | speed re-imposed every decision, PID lane keeping | |
| observation | 69 values: kinematics, goal, slot, navigation | 88 features (the later Task Wrapper layout): adds task token embedding, task category, side flags, remaining time, an unused STATIC flag | extra mostly redundant with one goal, except remaining time |
| requested lane (navigation 2, 3) | lane commanded by the last actions | the current lane | one feature always zero |
| preferred speed clip | 10-25 m/s in this run | 5-25 m/s (the report's definition) | affects one feature and the route cost when the slot is behind a slow car |
| exploration | categorical over 5 actions | Gaussian, std capped at 0.5 | |
| dropout | 0.05 | none (not in RLlib's network) | |
| time limit | SB3 bootstraps the value at the 30 s cut | RLlib 2.2 treats it as terminal | |
| PPO library | Stable-Baselines3 | RLlib 2.2 (advantage normalisation, initialisation differ) | |
| episodes evaluated | its own 100 seeds; goals 18/27/33/22 | 100 validation + 100 test, 25 per goal | not the same scenarios |
| seeds | 1 | 3 | |

So the comparison shows whether MetaDrive reaches a similar level under similar conditions. It cannot attribute a gap
to any single difference.

## Ablations

Each changes one thing relative to the baseline; 3 seeds, 1.5M steps, same evaluation episodes.

| tag | change | question |
|---|---|---|
| `base` | none | |
| `nonav` | 16 navigation features set to zero | how much do the guidance features matter? |
| `nativeobs` | MetaDrive observation (157) + goal flags | does the HighwayEnv observation beat MetaDrive's own? |
| `mdreward` | MetaDrive reward H | does the HighwayEnv reward matter? |
| `mdppo` | MetaDrive PPO settings (batch 20000, lr 3e-4, 10 epochs) | do the PPO settings matter? |

Caveats: `mdreward` also changes the return scale and what the critic must predict. `nativeobs` changes network input
width and drops the embedding. `mdppo` changes several PPO settings at once and uses 5 workers instead of 4.

## Run

```bash
caffeinate -i week_2026-11-29/dw_stage/run_highway_ablations.sh "0 1 2" 2
```

Trains 15 runs two at a time, evaluates them and writes `results/highway_report.md`. Logs: `logs/hw_*.log`.

Results of the seed-0 runs and the full comparison with the HighwayEnv run (configs, observations, evaluation context):
[HIGHWAY_VS_METADRIVE.md](HIGHWAY_VS_METADRIVE.md).

Measured on this machine (Apple M3 Pro, 11 cores): about 1600 environment steps/s for one run, about 1100 each for two
in parallel. Estimate: about 23 minutes per pair, 3 hours for training, plus 20-40 minutes of evaluation. The reference
run took 71 minutes for 1.5M steps on its authors' machine.
