## Continuation tests from the 10000 source (5-fold, 50 seeds)

Gain = accuracy over copying (points). cos(true) = cosine of the predicted with the true
change. cos(-grad), cos(sign) = cosine with the negative full-data loss gradient at the
source, and with its sign. Residual and logit gaps = own minus other seeds (positive =
seed-specific). The true change's own alignment is the first row of each horizon.

| k | method | gain [95% CI] | kappa | cos(true) | cos(-grad) | cos(sign) | residual gap | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | *true change* | +0.62 | 1.00 | 1.00 | 0.121 | 0.125 |  |  |
| 100 | mean_shift | -0.32 [-0.41, -0.24] | -0.52 | 0.04 | 0.004 | 0.004 | -0.000 | +0.041 |
| 100 | weight_only | -0.45 [-0.56, -0.35] | -0.73 | 0.10 | 0.019 | 0.021 | +0.065 | +0.077 |
| 100 | functional | -0.84 [-0.98, -0.69] | -1.35 | 0.09 | 0.029 | 0.029 | +0.049 | +0.086 |
| 100 | other_teacher | -0.92 [-1.08, -0.75] | -1.48 | 0.09 | 0.029 | 0.027 | +0.042 | +0.095 |
| 400 | *true change* | +3.14 | 1.00 | 1.00 | 0.097 | 0.098 |  |  |
| 400 | mean_shift | -0.42 [-0.51, -0.33] | -0.13 | 0.06 | 0.007 | 0.006 | +0.000 | +0.055 |
| 400 | weight_only | +0.01 [-0.13, +0.15] | +0.00 | 0.32 | 0.026 | 0.021 | +0.297 | +0.095 |
| 400 | functional | +0.68 [+0.57, +0.79] | +0.22 | 0.31 | 0.028 | 0.022 | +0.275 | +0.122 |
| 400 | other_teacher | +0.65 [+0.53, +0.77] | +0.21 | 0.30 | 0.029 | 0.022 | +0.270 | +0.129 |

Teacher ablation: functional (true teacher) minus (other seed's teacher), points:

- k=100: +0.079 [-0.050, +0.208]
- k=400: +0.030 [-0.024, +0.087]
