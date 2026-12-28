## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +0.82 [+0.70, +0.96] |  |
| Z2 tuned | +0.85 [+0.74, +0.97] | +0.03 [-0.06, +0.13] |
| Z2 default | +0.90 [+0.79, +1.00] | +0.08 [-0.02, +0.17] |
