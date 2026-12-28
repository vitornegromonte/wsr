## CWUP, regime continuation k=400

Target gains +3.12 points over the source. Labelled new-data sample: 2048 images per seed, shared by every level and by the fine-tuning baseline.
Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.

| config | gain [95% CI] | kappa | vs Z0 same loss | vs fine-tune | vs reference run | cos(true) | logit gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline|mean_shift | -0.39 [-0.48, -0.31] | -0.12 |  |  |  | 0.06 | +0.059 |
| baseline|finetune | +1.69 [+1.50, +1.88] | +0.54 |  |  |  |  |  |
| Z0|combined | +0.64 [+0.54, +0.74] | +0.21 |  | -1.05 [-1.27, -0.82] |  | 0.31 | +0.117 |
| Z2|combined | +1.18 [+1.05, +1.31] | +0.38 | +0.54 [+0.40, +0.68] | -0.51 [-0.67, -0.34] |  | 0.29 | +0.223 |
| Z0|combined+contrastive-dot0.1 | +0.59 [+0.48, +0.70] | +0.19 |  | -1.10 [-1.32, -0.88] |  | 0.30 | +0.121 |
| Z2|combined+contrastive-dot0.1 | +0.89 [+0.72, +1.06] | +0.28 | +0.30 [+0.11, +0.48] | -0.80 [-0.98, -0.60] |  | 0.28 | +0.232 |
| Z0|combined+contrastive-dot0.3 | +0.38 [+0.25, +0.51] | +0.12 |  | -1.31 [-1.55, -1.08] |  | 0.29 | +0.128 |
| Z2|combined+contrastive-dot0.3 | -0.01 [-0.25, +0.23] | -0.00 | -0.38 [-0.65, -0.13] | -1.69 [-1.95, -1.44] |  | 0.26 | +0.234 |
| Z0|combined+contrastive-cosine0.1 | +0.60 [+0.49, +0.71] | +0.19 |  | -1.09 [-1.31, -0.88] |  | 0.29 | +0.133 |
| Z2|combined+contrastive-cosine0.1 | +1.04 [+0.88, +1.19] | +0.33 | +0.44 [+0.28, +0.59] | -0.65 [-0.80, -0.48] |  | 0.28 | +0.231 |
| Z0|combined+contrastive-cosine0.3 | +0.47 [+0.35, +0.58] | +0.15 |  | -1.22 [-1.44, -1.01] |  | 0.27 | +0.143 |
| Z2|combined+contrastive-cosine0.3 | +0.88 [+0.71, +1.05] | +0.28 | +0.41 [+0.23, +0.59] | -0.81 [-0.98, -0.63] |  | 0.26 | +0.238 |
