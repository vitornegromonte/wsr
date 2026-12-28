## Transfer MNIST -> Fashion-MNIST, 10000 source (50 F-MNIST seeds)

Scored on Fashion-MNIST. transfer_* are fitted on MNIST only; intask_* are 5-fold
cross-validated on Fashion-MNIST. Gain is accuracy over copying (points).

| k | gamma (F-MNIST) | method | gain [95% CI] | kappa | MSE / copy | cos(true) |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | +0.49 | transfer_weight_only | -0.74 [-0.96, -0.53] | -1.49 | 1.06 | 0.10 |
| 100 | +0.49 | transfer_functional | -0.68 [-0.84, -0.52] | -1.37 | 1.07 | 0.10 |
| 100 | +0.49 | transfer_mean_shift | -0.20 [-0.32, -0.09] | -0.41 | 1.05 | 0.01 |
| 100 | +0.49 | intask_weight_only | +0.16 [+0.06, +0.27] | +0.33 | 0.73 | 0.52 |
| 100 | +0.49 | intask_functional | -0.17 [-0.32, -0.02] | -0.35 | 0.76 | 0.50 |
| 100 | +0.49 | intask_mean_shift | -0.16 [-0.24, -0.08] | -0.32 | 1.01 | 0.06 |
| 200 | +0.88 | transfer_weight_only | -1.63 [-1.93, -1.36] | -1.85 | 1.08 | 0.11 |
| 200 | +0.88 | transfer_functional | -1.37 [-1.61, -1.14] | -1.56 | 1.08 | 0.11 |
| 200 | +0.88 | transfer_mean_shift | -0.73 [-0.96, -0.49] | -0.83 | 1.06 | 0.01 |
| 200 | +0.88 | intask_weight_only | +0.46 [+0.35, +0.57] | +0.52 | 0.62 | 0.62 |
| 200 | +0.88 | intask_functional | +0.15 [-0.02, +0.30] | +0.17 | 0.66 | 0.58 |
| 200 | +0.88 | intask_mean_shift | -0.69 [-0.86, -0.54] | -0.79 | 1.01 | 0.07 |
| 400 | +1.66 | transfer_weight_only | -7.92 [-8.80, -7.04] | -4.78 | 1.11 | 0.11 |
| 400 | +1.66 | transfer_functional | -9.23 [-9.86, -8.60] | -5.57 | 1.10 | 0.11 |
| 400 | +1.66 | transfer_mean_shift | -2.53 [-2.99, -2.08] | -1.53 | 1.06 | 0.02 |
| 400 | +1.66 | intask_weight_only | +0.54 [+0.41, +0.68] | +0.33 | 0.54 | 0.68 |
| 400 | +1.66 | intask_functional | +0.44 [+0.28, +0.58] | +0.26 | 0.60 | 0.63 |
| 400 | +1.66 | intask_mean_shift | -2.65 [-2.99, -2.31] | -1.60 | 1.01 | 0.08 |
