## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +2.24 [+2.11, +2.37] |  |
| Z2 tuned | +1.44 [+1.33, +1.55] | -0.80 [-0.88, -0.71] |
| Z2 default | +1.44 [+1.33, +1.55] | -0.80 [-0.88, -0.71] |
