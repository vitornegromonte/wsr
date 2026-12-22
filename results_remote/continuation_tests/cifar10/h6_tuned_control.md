## H6: warm start, 10000 -> 50000
Goal: within 0.5 points of each seed's true target accuracy.

Fine-tuned on the full labelled pool, Adam lr 1e-3, batch 128, up to 2400 steps.

| start | reached goal | median steps | mean steps (censored) |
|---|---|---|---|
| scratch | 84% | 1675 | 1748 |
| source | 90% | 1450 | 1496 |
| source_ft | 92% | 1400 | 1504 |
| mean_shift | 94% | 1350 | 1408 |
| predicted | 94% | 1350 | 1424 |
| target | 100% | 0 | 0 |

Mean test accuracy (%) after a fixed number of steps:

| start | 0 | 50 | 100 | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|---|
| scratch | 10.12 | 36.28 | 38.59 | 41.86 | 44.43 | 46.66 | 48.36 |
| source | 41.99 | 41.97 | 42.80 | 44.29 | 45.68 | 47.31 | 48.44 |
| source_ft | 43.78 | 41.99 | 42.89 | 44.22 | 45.71 | 47.31 | 48.47 |
| mean_shift | 39.99 | 41.89 | 42.80 | 44.38 | 45.90 | 47.46 | 48.57 |
| predicted | 42.30 | 42.60 | 43.33 | 44.61 | 46.03 | 47.57 | 48.58 |
| target | 49.00 | 48.42 | 48.62 | 48.61 | 48.72 | 49.13 | 49.35 |

Steps to goal, predicted minus source: -72 [-118, -27] (negative: faster)

Steps to goal, predicted minus source_ft: -80 [-130, -33] (negative: faster)

Steps to goal, predicted minus mean_shift: +16 [-25, +63] (negative: faster)

Steps to goal, predicted minus scratch: -326 [-411, -243] (negative: faster)
