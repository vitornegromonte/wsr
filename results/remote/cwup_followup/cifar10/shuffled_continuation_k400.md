## CWUP, regime continuation k=400 (statistics shuffled across seeds)

Target gains +3.14 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -0.42 [-0.51, -0.33] | -0.13 |  |  |  | 0.06 | +0.055 |
| baseline|finetune | +1.69 [+1.50, +1.88] | +0.54 |  |  |  |  |  |
| Z1|combined | -0.22 [-0.47, +0.01] | -0.07 |  | -1.91 [-2.24, -1.60] | -0.14 [-0.41, +0.14] | 0.28 | +0.102 |
| Z2|combined | +0.23 [+0.07, +0.39] | +0.07 |  | -1.45 [-1.71, -1.24] | -0.95 [-1.13, -0.78] | 0.29 | +0.110 |
| Z3|combined | +0.07 [-0.07, +0.21] | +0.02 |  | -1.62 [-1.85, -1.42] | -0.97 [-1.12, -0.82] | 0.28 | +0.101 |
