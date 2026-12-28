## CWUP transfer, MNIST -> Fashion-MNIST, continuation k=400

Fashion-MNIST continuation gains +1.74 points (MNIST +1.81). Labelled sample 2048 images per seed. Scored on 40 Fashion seeds and test half B; fine-tuning chosen on 10 other seeds and half A.

| method | gain [95% CI] | kappa |
| --- | --- | --- |
| fine-tune, same sample | +0.75 [+0.59, +0.93] | +0.43 |
| Z0 trained on MNIST | -7.54 [-8.32, -6.82] | -4.34 |
| Z0 trained on Fashion (5-fold) | +0.48 [+0.29, +0.65] | +0.28 |
| Z2 trained on MNIST | -25.62 [-28.58, -22.76] | -14.75 |
| Z2 trained on Fashion (5-fold) | +0.92 [+0.71, +1.15] | +0.53 |

| paired difference | points [95% CI] |
| --- | --- |
| Z0: MNIST-trained minus in-task | -8.02 [-8.81, -7.29] |
| Z2: MNIST-trained minus in-task | -26.54 [-29.53, -23.62] |
| transferred Z2 minus transferred Z0 | -18.08 [-21.32, -14.75] |
| transferred Z2 minus fine-tune | -26.37 [-29.38, -23.38] |
