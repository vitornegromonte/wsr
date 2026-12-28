## CWUP, regime continuation k=200

Target gains +1.10 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -0.28 [-0.34, -0.21] | -0.25 |  |  |  | 0.07 | +0.030 |
| baseline|finetune | +0.26 [+0.21, +0.32] | +0.24 |  |  |  |  |  |
| Z0|combined | +0.50 [+0.46, +0.54] | +0.45 |  | +0.24 [+0.17, +0.30] |  | 0.63 | +0.046 |
| Z2|combined | +0.57 [+0.51, +0.62] | +0.51 | +0.07 [+0.02, +0.12] | +0.31 [+0.25, +0.36] |  | 0.62 | +0.121 |
| Z0|combined+contrastive-dot0.1 | +0.44 [+0.39, +0.48] | +0.40 |  | +0.18 [+0.11, +0.24] |  | 0.61 | +0.068 |
| Z2|combined+contrastive-dot0.1 | +0.33 [+0.25, +0.40] | +0.30 | -0.11 [-0.19, -0.04] | +0.07 [-0.01, +0.14] |  | 0.60 | +0.141 |
| Z0|combined+contrastive-dot0.3 | +0.26 [+0.20, +0.32] | +0.24 |  | +0.00 [-0.08, +0.07] |  | 0.57 | +0.058 |
| Z2|combined+contrastive-dot0.3 | -0.05 [-0.21, +0.09] | -0.05 | -0.32 [-0.46, -0.18] | -0.31 [-0.47, -0.17] |  | 0.57 | +0.140 |
| Z0|combined+contrastive-cosine0.1 | +0.26 [+0.22, +0.29] | +0.23 |  | -0.01 [-0.07, +0.05] |  | 0.50 | +0.084 |
| Z2|combined+contrastive-cosine0.1 | +0.32 [+0.27, +0.37] | +0.29 | +0.06 [+0.02, +0.11] | +0.05 [+0.02, +0.09] |  | 0.48 | +0.185 |
| Z0|combined+contrastive-cosine0.3 | +0.01 [+0.00, +0.01] | +0.01 |  | -0.25 [-0.31, -0.20] |  | 0.19 | +0.069 |
| Z2|combined+contrastive-cosine0.3 | +0.11 [+0.08, +0.14] | +0.10 | +0.10 [+0.07, +0.13] | -0.15 [-0.20, -0.11] |  | 0.31 | +0.184 |
