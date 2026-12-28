## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.41 [+1.29, +1.54] |  |
| Z2 tuned | +1.07 [+0.95, +1.19] | -0.35 [-0.44, -0.25] |
| Z2 tuned + fine-tune | +1.58 [+1.45, +1.71] | +0.17 [+0.10, +0.24] |
| Z2 default | +1.09 [+1.00, +1.19] | -0.32 [-0.41, -0.23] |
