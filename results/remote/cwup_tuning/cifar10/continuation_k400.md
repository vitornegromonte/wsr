## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.62 [+1.49, +1.75] |  |
| Z0 tuned | +1.12 [+1.03, +1.21] | -0.50 [-0.64, -0.38] |
| Z0 default | +0.82 [+0.75, +0.88] | -0.81 [-0.92, -0.68] |
| Z2 tuned | +1.72 [+1.58, +1.85] | +0.09 [-0.01, +0.19] |
| Z2 default | +1.56 [+1.47, +1.65] | -0.06 [-0.17, +0.04] |
