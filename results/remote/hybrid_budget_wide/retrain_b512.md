## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.07 [+0.96, +1.19] |  |
| Z2 tuned | +0.85 [+0.74, +0.97] | -0.22 [-0.31, -0.14] |
| Z2 tuned + fine-tune | +1.17 [+1.04, +1.31] | +0.10 [+0.02, +0.18] |
| Z2 default | +0.90 [+0.79, +1.00] | -0.18 [-0.26, -0.09] |
