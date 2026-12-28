## CWUP, regime retrain

Target gains +4.17 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -4.80 [-5.16, -4.43] | -1.15 |  |  |  | 0.09 | +0.016 |
| baseline|finetune | +0.26 [+0.21, +0.32] | +0.06 |  |  |  |  |  |
| Z0|combined | +0.37 [+0.29, +0.44] | +0.09 |  | +0.11 [+0.02, +0.18] |  | 0.53 | +0.010 |
| Z2|combined | +0.08 [-0.11, +0.25] | +0.02 | -0.29 [-0.46, -0.14] | -0.18 [-0.37, -0.01] |  | 0.52 | +0.019 |
| Z0|combined+contrastive-dot0.1 | +0.36 [+0.28, +0.44] | +0.09 |  | +0.10 [+0.01, +0.17] |  | 0.53 | +0.011 |
| Z2|combined+contrastive-dot0.1 | -0.01 [-0.23, +0.18] | -0.00 | -0.37 [-0.56, -0.21] | -0.27 [-0.48, -0.08] |  | 0.52 | +0.021 |
| Z0|combined+contrastive-dot0.3 | +0.32 [+0.24, +0.41] | +0.08 |  | +0.06 [-0.03, +0.14] |  | 0.53 | +0.013 |
| Z2|combined+contrastive-dot0.3 | -0.35 [-0.63, -0.11] | -0.08 | -0.67 [-0.92, -0.47] | -0.61 [-0.89, -0.38] |  | 0.51 | +0.024 |
| Z0|combined+contrastive-cosine0.1 | -0.04 [-0.09, +0.01] | -0.01 |  | -0.30 [-0.38, -0.23] |  | 0.30 | +0.017 |
| Z2|combined+contrastive-cosine0.1 | +0.04 [-0.07, +0.14] | +0.01 | +0.08 [-0.03, +0.19] | -0.22 [-0.33, -0.12] |  | 0.33 | +0.039 |
| Z0|combined+contrastive-cosine0.3 | +0.02 [+0.00, +0.04] | +0.01 |  | -0.24 [-0.30, -0.18] |  | 0.14 | +0.019 |
| Z2|combined+contrastive-cosine0.3 | +0.09 [+0.03, +0.15] | +0.02 | +0.07 [+0.01, +0.13] | -0.17 [-0.23, -0.12] |  | 0.22 | +0.045 |
