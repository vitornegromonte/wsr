## Continuation tests from the 10000 source (5-fold, 50 seeds)

Gain = accuracy over copying (points). cos(true) = cosine of the predicted with the true
change. cos(-grad), cos(sign) = cosine with the negative full-data loss gradient at the
source, and with its sign. Residual and logit gaps = own minus other seeds (positive =
seed-specific). The true change's own alignment is the first row of each horizon.

| k | method | gain [95% CI] | kappa | cos(true) | cos(-grad) | cos(sign) | residual gap | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | *true change* | +0.63 | 1.00 | 1.00 | 0.107 | 0.339 |  |  |
| 100 | mean_shift | -0.03 [-0.07, +0.00] | -0.05 | 0.06 | 0.009 | 0.024 | -0.000 | +0.031 |
| 100 | weight_only | +0.25 [+0.20, +0.29] | +0.39 | 0.57 | 0.058 | 0.331 | +0.547 | +0.034 |
| 100 | functional | +0.32 [+0.28, +0.35] | +0.50 | 0.56 | 0.059 | 0.330 | +0.539 | +0.060 |
| 100 | other_teacher | +0.32 [+0.28, +0.35] | +0.50 | 0.56 | 0.059 | 0.330 | +0.538 | +0.062 |
| 400 | *true change* | +1.86 | 1.00 | 1.00 | 0.100 | 0.390 |  |  |
| 400 | mean_shift | -1.00 [-1.12, -0.89] | -0.54 | 0.09 | 0.011 | 0.034 | -0.000 | +0.029 |
| 400 | weight_only | +0.48 [+0.40, +0.55] | +0.26 | 0.68 | 0.067 | 0.363 | +0.649 | +0.042 |
| 400 | functional | +0.70 [+0.66, +0.74] | +0.38 | 0.66 | 0.065 | 0.359 | +0.625 | +0.044 |
| 400 | other_teacher | +0.66 [+0.61, +0.71] | +0.36 | 0.66 | 0.064 | 0.359 | +0.623 | +0.045 |

Teacher ablation: functional (true teacher) minus (other seed's teacher), points:

- k=100: -0.001 [-0.018, +0.015]
- k=400: +0.038 [+0.015, +0.061]
