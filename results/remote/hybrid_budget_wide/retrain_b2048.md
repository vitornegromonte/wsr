## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.84 [+1.71, +1.98] |  |
| Z2 tuned | +1.26 [+1.14, +1.39] | -0.59 [-0.69, -0.49] |
| Z2 tuned + fine-tune | +2.07 [+1.93, +2.20] | +0.22 [+0.15, +0.29] |
| Z2 default | +1.27 [+1.16, +1.38] | -0.57 [-0.67, -0.48] |
