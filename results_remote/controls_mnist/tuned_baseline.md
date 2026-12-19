## Tuned fine-tuning baseline, 10000 -> 60000
2048 labelled probe images. Gain vs the source model, in points.
Tuned on validation seeds 30-39, scored on test seeds 40-49.

| lr | steps | val gain (pts) |
|---|---|---|
| 0.0001 | 50 | +0.17 |
| 0.0001 | 25 | +0.16 |
| 3e-05 | 50 | +0.16 |
| 3e-05 | 45 | +0.15 |
| 0.0001 | 45 | +0.15 |
| 0.0001 | 30 | +0.14 |
| 3e-05 | 40 | +0.14 |
| 0.0001 | 20 | +0.14 |

Selected {'lr': 0.0001, 'steps': 50}: test +0.21 [+0.11, +0.32]
