## CWUP, regime retrain (statistics shuffled across seeds)

Target gains +7.01 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -2.00 [-2.17, -1.82] | -0.28 |  |  |  | 0.05 | +0.047 |
| baseline|finetune | +1.69 [+1.50, +1.88] | +0.24 |  |  |  |  |  |
| Z1|combined | -0.91 [-1.15, -0.67] | -0.13 |  | -2.59 [-2.88, -2.32] | -0.27 [-0.53, -0.02] | 0.20 | +0.081 |
| Z2|combined | -0.35 [-0.53, -0.19] | -0.05 |  | -2.04 [-2.28, -1.81] | -1.03 [-1.24, -0.82] | 0.20 | +0.075 |
| Z3|combined | -0.67 [-0.84, -0.51] | -0.10 |  | -2.36 [-2.58, -2.16] | -1.20 [-1.39, -1.01] | 0.19 | +0.084 |
