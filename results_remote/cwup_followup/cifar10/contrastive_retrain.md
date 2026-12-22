## CWUP, regime retrain

Target gains +7.01 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -2.00 [-2.17, -1.82] | -0.28 |  |  |  | 0.05 | +0.047 |
| baseline|finetune | +1.69 [+1.50, +1.88] | +0.24 |  |  |  |  |  |
| Z0|combined | +0.29 [+0.19, +0.39] | +0.04 |  | -1.40 [-1.58, -1.22] |  | 0.22 | +0.096 |
| Z2|combined | +0.68 [+0.52, +0.84] | +0.10 | +0.38 [+0.23, +0.53] | -1.01 [-1.15, -0.88] |  | 0.21 | +0.165 |
| Z0|combined+contrastive-dot0.1 | +0.05 [-0.07, +0.16] | +0.01 |  | -1.64 [-1.82, -1.46] |  | 0.22 | +0.108 |
| Z2|combined+contrastive-dot0.1 | +0.27 [+0.10, +0.44] | +0.04 | +0.22 [+0.03, +0.41] | -1.42 [-1.58, -1.24] |  | 0.20 | +0.166 |
| Z0|combined+contrastive-dot0.3 | -0.61 [-0.76, -0.46] | -0.09 |  | -2.29 [-2.49, -2.09] |  | 0.21 | +0.125 |
| Z2|combined+contrastive-dot0.3 | -1.21 [-1.50, -0.91] | -0.17 | -0.60 [-0.94, -0.26] | -2.89 [-3.19, -2.59] |  | 0.19 | +0.154 |
| Z0|combined+contrastive-cosine0.1 | +0.00 [-0.12, +0.11] | +0.00 |  | -1.69 [-1.87, -1.51] |  | 0.21 | +0.115 |
| Z2|combined+contrastive-cosine0.1 | +0.44 [+0.24, +0.63] | +0.06 | +0.44 [+0.24, +0.63] | -1.25 [-1.43, -1.06] |  | 0.20 | +0.166 |
| Z0|combined+contrastive-cosine0.3 | -0.35 [-0.47, -0.24] | -0.05 |  | -2.04 [-2.23, -1.85] |  | 0.19 | +0.122 |
| Z2|combined+contrastive-cosine0.3 | -0.02 [-0.21, +0.16] | -0.00 | +0.33 [+0.12, +0.53] | -1.71 [-1.92, -1.52] |  | 0.18 | +0.152 |
