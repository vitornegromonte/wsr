## Tuned fine-tuning baseline, 10000 -> 50000
2048 labelled probe images. Gain vs the source model, in points.
Tuned on validation seeds 30-39, scored on test seeds 40-49.

| lr | steps | val gain (pts) |
|---|---|---|
| 0.0001 | 50 | +2.06 |
| 0.0001 | 45 | +2.05 |
| 0.0001 | 40 | +2.01 |
| 0.0001 | 35 | +1.93 |
| 0.0001 | 30 | +1.91 |
| 0.0001 | 25 | +1.82 |
| 3e-05 | 50 | +1.77 |
| 0.0001 | 20 | +1.72 |

Selected {'lr': 0.0001, 'steps': 50}: test +1.92 [+1.60, +2.25]
