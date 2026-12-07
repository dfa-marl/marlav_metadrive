# Goal chains in MetaDrive: what single-goal policies can and cannot do

## Summary

- A policy trained on single goals that all start behind the car reaches **100%** of single goals but completes only
  **14%** of six-goal chains (HighwayEnv's way of drawing goals and measuring distance).
- Training it, still one goal at a time, to **also start in any spot around the car** raises that to **31%** with the
  average action and **48%** with sampled actions. With the distance input restarted at each goal switch it is **54%**
  and **92%**.
- The new policy's remaining average-action failures are mostly **LEFT ↔ RIGHT**. It performs those switches when
  actions are sampled, as in training, and almost never with the average action.

## The two chain regimes

Six goals per episode from FRONT, BACK, LEFT, RIGHT; 20 s each; no reset between goals. No PASS or STATIC yet.

- **Any sensible chain:** each goal drawn uniformly from the four, as HighwayEnv's task wrapper does.
- **Forward-centric:** the five switches below are never drawn.

| not drawn in forward-centric chains | what makes it harder |
|---|---|
| LEFT → RIGHT, RIGHT → LEFT | the car is between the two sides |
| LEFT → BACK, RIGHT → BACK | the car is next to us and BACK is in its lane |
| FRONT → BACK | the car is behind us in the same lane and drives into us when we slow |

All five can be driven: a scripted driver that goes around the car completes each one 50 times out of 50.

## The policies

All are one goal per episode, 1.5M steps, seed 0, no training on chains.

| name | where training episodes start | PPO settings |
|---|---|---|
| current | 35 m behind the car | MetaDrive |
| new | with equal chance: 35 m behind, or in the car's FRONT, BACK, LEFT or RIGHT spot (±5 m along, ±1 m across, ±2 m/s) | MetaDrive |
| baseline PPO | 35 m behind | HighwayEnv's |

The new policy differs from the current one only in the start positions. It still reaches 100 of 100 single goals on
the usual test set. About a fifth of its training episodes start in the very spot they ask for, so they are trivial.

## Results: all six goals completed

One car at a constant 12-18 m/s in the middle lane of a straight 3-lane road; 200 episodes per cell. Both regimes use
the same starting lanes, car speeds and first goals. "From reset" measures the distance input from the start of the
episode, as HighwayEnv does; "restarted" measures it from each goal switch.

**Average (deterministic) action:**

| policy | any sensible, from reset | any sensible, restarted | forward-centric, from reset | forward-centric, restarted |
|---|---|---|---|---|
| current | 14% | 30% | 27% | 74% |
| new | 31% | 54% | 97% | 98% |
| baseline PPO | 2% | 1% | 8% | 8% |

**Sampled actions, as in training:**

| policy | any sensible, from reset | any sensible, restarted | forward-centric, from reset | forward-centric, restarted |
|---|---|---|---|---|
| current | 0% | 8% | 6% | 42% |
| new | 48% | 92% | 90% | 92% |
| baseline PPO | 0% | 2% | 5% | 6% |

**Decision (7 December): the distance is not restarted at goal switches.** The "from reset" columns describe our current
setup; the "restarted" columns are measurements only. Switch: `sequence_config(rebase_origin=True)`.

Intervals and all breakdowns: [results/sequence/report.md](results/sequence/report.md).

## What starting anywhere fixed

Fresh single-goal episodes with the car placed in the starting spot, average action, 50 per case:

| start → goal | current | new |
|---|---|---|
| 35 m behind → any goal | 600/600 | 597/600 |
| behind or beside → FRONT | 150/150 | 150/150 |
| FRONT → LEFT or RIGHT | 78/100 | 100/100 |
| FRONT → BACK | 0/50 | 50/50 |
| LEFT or RIGHT → BACK | 1/100 | 100/100 |
| LEFT ↔ RIGHT | 0/100 | 0/100 |

## LEFT ↔ RIGHT: learned, but only with noise

In the new policy's own training environment, starting on one side with the other as the goal (about 5% of episodes for
each direction):

| actions | side swaps completed |
|---|---|
| average | 1/118 |
| sampled | 114/118 |

So training success (97%) did not show the problem. We have not investigated why the average action fails here.
In chains, over all five hard switches, the new policy with restarted distance succeeds 62% with the average action and
97% with sampled actions.

For the **current** policy sampling does not help (1-5% on the hard switches), so its failures are real: it never
practised those positions. With the average action it moves straight into the new lane and collides; from in front,
wanting BACK, it brakes in the car's lane and is hit from behind.

## The distance input

Three observation values are measured from where the episode started. A successful single goal takes about 5 s, roughly
100 m, and a chain runs for hundreds of metres more.

- It matters in any-sensible chains for the new policy too: 31% → 54% (average), 48% → 92% (sampled).
- In forward-centric chains the new policy barely depends on it (97% against 98%), unlike the current one (27% against 74%).
- It makes no difference to the baseline-PPO policy.
- Showing the number of completed goals makes little difference (current policy: 14% against 16%).

## How far to trust this

- **One training seed per policy.**
- **Average and sampled actions disagree strongly** for these policies, so a single number is misleading. Report both.
  HighwayEnv picks its most likely action at evaluation, so the average action is the closer comparison.
- **The forward-centric set was chosen after seeing which switches the current policy failed.** It is not an
  independent test.
- Forward-centric chains also change the goal mix: BACK is drawn 67 times in 200 episodes against 317, and FRONT 462
  times against 285.
- The reward is still the single-goal one. It does not affect evaluation.
- This says nothing about how HighwayEnv's own policies behave on these switches.

## Possible next steps

- Find why the average action fails on side swaps (compare paths with and without noise). Try less exploration noise or
  more training steps.
- Train on chains, with any-sensible sampling.
- Repeat with more seeds.

## Reproduce

```bash
cd week_2026-11-29/dw_stage
PY=~/.venvs/metadrive-static-goal/bin/python
# the new policy
$PY train_stage.py --stage HW --method HW --noise cap0.5 --goal random --geometry shared --obs shared \
    --success shared --ppo metadrive --starts any --tag anystart --seed 0 --timesteps 1500000 \
    --milestones 250000,500000,750000,1000000,1250000,1500000
$PY eval_sequence.py                                   # chains -> results/sequence/report.md (over 10 minutes)
$PY diagnose_sequence.py 50 scripted,mdppo             # fresh starts, current policy and scripted driver
$PY diagnose_sequence.py 50 anystart                   # fresh starts, new policy
```
