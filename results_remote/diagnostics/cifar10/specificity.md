## Seed-specificity, 10000 -> 50000 (5-fold, 50 seeds)

Positive gap = the prediction is closer to its own seed's true target than to another's.
Residual gap: cos(own) - cos(other) of the weight change. Logit-change gap: the same for
the change in the outputs on the test images. Function gap: KL(other) - KL(own),
reported alone and as a paired difference from identity.

| method | accuracy gain (pts) | residual gap [95% CI] | logit-change gap [95% CI] |
|---|---|---|---|
| identity | +0.00 | n/a | n/a |
| mean_shift | -2.00 | +0.0000 [-0.0037, +0.0040] | +0.0471 [+0.0230, +0.0713] |
| finetune | +1.80 | +0.0651 [+0.0621, +0.0682] | +0.2743 [+0.2567, +0.2918] |
| weight_only | -1.30 | +0.1835 [+0.1790, +0.1883] | +0.0398 [+0.0255, +0.0535] |
| functional | +0.31 | +0.1985 [+0.1951, +0.2018] | +0.0964 [+0.0840, +0.1095] |
| other_teacher | +0.31 | +0.1996 [+0.1962, +0.2030] | +0.0989 [+0.0847, +0.1128] |

| method | function gap, 1e-4 [95% CI] | minus identity's, 1e-4 [95% CI] |
|---|---|---|
| identity | +134.76 [+66.92, +204.32] | n/a |
| mean_shift | +130.19 [+49.38, +210.68] | -4.56 [-41.54, +35.47] |
| finetune | +151.68 [+96.83, +204.09] | +16.93 [-47.26, +73.70] |
| weight_only | +168.46 [+82.46, +253.14] | +33.71 [-15.55, +83.75] |
| functional | +150.87 [+79.34, +223.80] | +16.11 [-5.19, +36.49] |
| other_teacher | +145.17 [+74.82, +217.01] | +10.41 [-9.31, +29.84] |
