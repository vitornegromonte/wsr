## NiNo-style jumps, 10000 source, period 100 (5-fold, 50 seeds)

Real Adam steps to come within 0.5 points of the seed's large-data model, and the paired
difference from plain Adam (negative = fewer steps). Accuracy columns: gain over plain
Adam at the same number of real steps, in points. Baseline median: 1550 steps.

| k | method | median steps | reached | steps vs Adam [95% CI] | speed-up | acc @300 | acc @600 | acc @900 | acc @1200 | acc @1500 |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | mean_shift | 1400 | 92% | -121 [-194, -50] | 1.11x | +0.03 | +0.14 | +0.15 | +0.22 | +0.11 |
| 100 | velocity | 1300 | 86% | -137 [-216, -60] | 1.19x | +0.32 | +0.44 | +0.41 | +0.54 | +0.48 |
| 100 | weight_only | 1600 | 84% | +52 [-24, +132] | 0.97x | +0.01 | +0.12 | +0.07 | +0.15 | -0.00 |
| 100 | functional | 1500 | 86% | +15 [-50, +84] | 1.03x | +0.04 | +0.11 | -0.00 | +0.04 | -0.03 |
| 200 | mean_shift | 1400 | 98% | -101 [-170, -34] | 1.11x | +0.10 | +0.14 | +0.20 | +0.24 | +0.17 |
| 200 | velocity | 1600 | 86% | -9 [-104, +84] | 0.97x | +0.44 | +0.58 | +0.62 | -0.17 | -0.15 |
| 200 | weight_only | 1550 | 84% | +13 [-46, +76] | 1.00x | +0.16 | +0.12 | +0.17 | +0.17 | +0.04 |
| 200 | functional | 1500 | 88% | +20 [-78, +122] | 1.03x | +0.14 | +0.12 | +0.09 | +0.12 | +0.01 |
