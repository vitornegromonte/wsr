## Seed-specificity, 10000 -> 60000 (5-fold, 50 seeds)

Positive gap = the prediction is closer to its own seed's true target than to another's.
Residual gap: cos(own) - cos(other) of the weight change. Logit-change gap: the same for
the change in the outputs on the test images. Function gap: KL(other) - KL(own),
reported alone and as a paired difference from identity.

| method | accuracy gain (pts) | residual gap [95% CI] | logit-change gap [95% CI] |
|---|---|---|---|
| identity | +0.00 | n/a | n/a |
| mean_shift | -4.80 | -0.0000 [-0.0053, +0.0053] | +0.0160 [+0.0014, +0.0312] |
| finetune | +0.21 | +0.1585 [+0.1541, +0.1629] | +0.0908 [+0.0752, +0.1071] |
| weight_only | -1.61 | +0.5744 [+0.5651, +0.5834] | +0.0121 [+0.0001, +0.0237] |
| functional | +0.37 | +0.4934 [+0.4850, +0.5021] | +0.0105 [-0.0001, +0.0207] |
| other_teacher | +0.35 | +0.4929 [+0.4845, +0.5014] | +0.0095 [-0.0014, +0.0197] |

| method | function gap, 1e-4 [95% CI] | minus identity's, 1e-4 [95% CI] |
|---|---|---|
| identity | +27.32 [+14.09, +40.34] | n/a |
| mean_shift | +34.47 [+3.03, +66.30] | +7.15 [-23.87, +39.73] |
| finetune | +30.22 [+17.99, +41.54] | +2.90 [-6.04, +12.54] |
| weight_only | +70.00 [+35.31, +101.26] | +42.68 [+13.12, +70.45] |
| functional | +54.62 [+34.59, +72.77] | +27.31 [+13.97, +40.45] |
| other_teacher | +51.86 [+32.59, +69.26] | +24.55 [+11.63, +37.02] |
