## CWUP, regime continuation k=200 (statistics shuffled across seeds)

Target gains +1.10 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -0.28 [-0.34, -0.21] | -0.25 |  |  |  | 0.07 | +0.030 |
| baseline|finetune | +0.26 [+0.21, +0.32] | +0.24 |  |  |  |  |  |
| Z1|combined | +0.18 [+0.09, +0.27] | +0.17 |  | -0.08 [-0.18, +0.02] | -0.07 [-0.20, +0.09] | 0.60 | +0.012 |
| Z2|combined | +0.37 [+0.31, +0.43] | +0.34 |  | +0.11 [+0.03, +0.18] | -0.19 [-0.24, -0.14] | 0.61 | +0.041 |
| Z3|combined | +0.34 [+0.28, +0.40] | +0.31 |  | +0.08 [+0.01, +0.15] | -0.19 [-0.25, -0.14] | 0.61 | +0.037 |
