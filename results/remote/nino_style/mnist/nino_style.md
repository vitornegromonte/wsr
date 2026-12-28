## NiNo-style jumps, 10000 source, period 100 (5-fold, 50 seeds)

Real Adam steps to come within 0.5 points of the seed's large-data model, and the paired
difference from plain Adam (negative = fewer steps). Accuracy columns: gain over plain
Adam at the same number of real steps, in points. Baseline median: 1400 steps.

| k | method | median steps | reached | steps vs Adam [95% CI] | speed-up | acc @300 | acc @600 | acc @900 | acc @1200 | acc @1500 |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | mean_shift | 1300 | 100% | -50 [-78, -24] | 1.08x | +0.07 | +0.06 | +0.06 | +0.05 | +0.03 |
| 100 | velocity | 1200 | 100% | -172 [-208, -138] | 1.17x | +0.21 | +0.26 | +0.23 | +0.19 | +0.14 |
| 100 | weight_only | 1200 | 100% | -162 [-192, -134] | 1.17x | +0.15 | +0.20 | +0.21 | +0.18 | +0.12 |
| 100 | functional | 1200 | 100% | -160 [-190, -130] | 1.17x | +0.15 | +0.19 | +0.21 | +0.19 | +0.12 |
| 200 | mean_shift | 1300 | 100% | -56 [-84, -30] | 1.08x | +0.09 | +0.09 | +0.05 | +0.05 | +0.04 |
| 200 | velocity | 1200 | 100% | -230 [-270, -192] | 1.17x | +0.34 | +0.39 | +0.35 | +0.24 | +0.19 |
| 200 | weight_only | 1100 | 100% | -260 [-300, -222] | 1.27x | +0.27 | +0.39 | +0.36 | +0.26 | +0.21 |
| 200 | functional | 1200 | 100% | -256 [-294, -218] | 1.17x | +0.29 | +0.39 | +0.36 | +0.25 | +0.20 |
