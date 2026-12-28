## CWUP transfer, MNIST -> Fashion-MNIST, continuation k=200

Fashion-MNIST continuation gains +0.94 points (MNIST +1.08). Labelled sample 2048 images per seed. Scored on 40 Fashion seeds and test half B; fine-tuning chosen on 10 other seeds and half A.

| method | gain [95% CI] | kappa |
| --- | --- | --- |
| fine-tune, same sample | +0.75 [+0.59, +0.93] | +0.80 |
| Z0 trained on MNIST | -1.07 [-1.29, -0.87] | -1.15 |
| Z0 trained on Fashion (5-fold) | +0.09 [-0.15, +0.31] | +0.09 |
| Z2 trained on MNIST | -21.62 [-24.13, -19.32] | -23.12 |
| Z2 trained on Fashion (5-fold) | +0.71 [+0.52, +0.91] | +0.76 |

| paired difference | points [95% CI] |
| --- | --- |
| Z0: MNIST-trained minus in-task | -1.16 [-1.52, -0.79] |
| Z2: MNIST-trained minus in-task | -22.33 [-24.94, -20.00] |
| transferred Z2 minus transferred Z0 | -20.55 [-23.17, -18.20] |
| transferred Z2 minus fine-tune | -22.37 [-24.98, -20.01] |
