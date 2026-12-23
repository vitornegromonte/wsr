## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.14 [+1.02, +1.26] |  |
| Z2 tuned | +1.07 [+0.95, +1.19] | -0.07 [-0.16, +0.03] |
| Z2 default | +1.09 [+0.99, +1.19] | -0.05 [-0.14, +0.04] |
