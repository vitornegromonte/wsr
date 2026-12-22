## CWUP, regime retrain (statistics shuffled across seeds)

Target gains +4.17 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -4.80 [-5.16, -4.43] | -1.15 |  |  |  | 0.09 | +0.016 |
| baseline|finetune | +0.26 [+0.21, +0.32] | +0.06 |  |  |  |  |  |
| Z1|combined | -0.47 [-0.70, -0.25] | -0.11 |  | -0.73 [-0.96, -0.52] | -0.23 [-0.53, +0.08] | 0.51 | +0.002 |
| Z2|combined | -0.07 [-0.34, +0.14] | -0.02 |  | -0.33 [-0.62, -0.12] | -0.15 [-0.49, +0.14] | 0.51 | +0.010 |
| Z3|combined | -0.42 [-0.62, -0.23] | -0.10 |  | -0.68 [-0.90, -0.48] | -0.36 [-0.60, -0.15] | 0.50 | +0.005 |
