## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.02 [+0.91, +1.14] |  |
| Z2 tuned | +0.85 [+0.74, +0.97] | -0.17 [-0.26, -0.08] |
| Z2 tuned + fine-tune | +1.13 [+1.01, +1.26] | +0.11 [+0.03, +0.19] |
| Z2 default | +0.90 [+0.79, +1.00] | -0.12 [-0.21, -0.04] |
