Success in % of 100 episodes; mean (min-max) over training seeds.

## Validation success by training steps (deterministic)

| setup | seeds | 250k | 500k | 750k | 1000k | 1250k | 1500k |
|---|---|---|---|---|---|---|---|
| HighwayEnv reference (other simulator and episodes) | 1 | 85 | 96 | 89 | 95 | 95 | 96 |
| baseline | 1 | 92 | 95 | 99 | 98 | 96 | 91 |
| no navigation features | 1 | 75 | 90 | 84 | 84 | 84 | 86 |
| MetaDrive observation + goal flags | 1 | 75 | 84 | 76 | 75 | 75 | 82 |
| MetaDrive reward H | 1 | 16 | 83 | 42 | 75 | 58 | 63 |
| MetaDrive PPO settings | 1 | 0 | 56 | 91 | 100 | 100 | 100 |

## Test set, 1.5M steps (deterministic)

| setup | success | vehicle crash | off road | timeout | other | FRONT | BACK | LEFT | RIGHT |
|---|---|---|---|---|---|---|---|---|---|
| HighwayEnv reference | 96 | 4 | - | 0 | - | 78 | 100 | 100 | 100 |
| baseline | 91 | 0 | 9 | 0 | 0 | 96 | 88 | 100 | 80 |
| no navigation features | 86 | 14 | 0 | 0 | 0 | 44 | 100 | 100 | 100 |
| MetaDrive observation + goal flags | 82 | 10 | 8 | 0 | 0 | 28 | 100 | 100 | 100 |
| MetaDrive reward H | 59 | 12 | 13 | 16 | 0 | 0 | 68 | 80 | 88 |
| MetaDrive PPO settings | 100 | 0 | 0 | 0 | 0 | 100 | 100 | 100 | 100 |

## Test set, 1.5M steps (sampled actions)

| setup | success | vehicle crash | off road | timeout | other | FRONT | BACK | LEFT | RIGHT |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 92 | 0 | 8 | 0 | 0 | 100 | 88 | 100 | 80 |
| no navigation features | 64 | 28 | 8 | 0 | 0 | 20 | 100 | 68 | 68 |
| MetaDrive observation + goal flags | 80 | 9 | 11 | 0 | 0 | 28 | 100 | 100 | 92 |
| MetaDrive reward H | 61 | 10 | 21 | 8 | 0 | 0 | 68 | 92 | 84 |
| MetaDrive PPO settings | 100 | 0 | 0 | 0 | 0 | 100 | 100 | 100 | 100 |
