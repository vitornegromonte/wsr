## H6: warm start, 10000 -> 60000
Goal: within 0.5 points of each seed's true target accuracy.

Fine-tuned on the full labelled pool, Adam lr 1e-3, batch 128, up to 2400 steps.

| start | reached goal | median steps | mean steps (censored) |
|---|---|---|---|
| scratch | 100% | 1850 | 1839 |
| source | 100% | 1350 | 1360 |
| source_ft | 100% | 1350 | 1364 |
| mean_shift | 100% | 1200 | 1217 |
| predicted | 100% | 1000 | 1026 |
| target | 100% | 0 | 0 |

Mean test accuracy (%) after a fixed number of steps:

| start | 0 | 50 | 100 | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|---|
| scratch | 9.83 | 85.13 | 89.10 | 91.53 | 93.05 | 94.65 | 96.13 |
| source | 92.30 | 92.60 | 92.90 | 93.60 | 94.44 | 95.49 | 96.52 |
| source_ft | 92.51 | 92.62 | 92.93 | 93.62 | 94.44 | 95.50 | 96.51 |
| mean_shift | 87.50 | 92.67 | 93.03 | 93.78 | 94.61 | 95.68 | 96.61 |
| predicted | 92.67 | 93.59 | 93.88 | 94.50 | 95.14 | 95.92 | 96.67 |
| target | 96.47 | 96.45 | 96.47 | 96.56 | 96.68 | 96.90 | 97.15 |

Steps to goal, predicted minus source: -334 [-365, -301] (negative: faster)

Steps to goal, predicted minus source_ft: -338 [-368, -305] (negative: faster)

Steps to goal, predicted minus mean_shift: -191 [-227, -156] (negative: faster)

Steps to goal, predicted minus scratch: -813 [-851, -777] (negative: faster)
