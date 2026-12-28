## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.84 [+1.71, +1.98] |  |
| Z2 tuned | +1.95 [+1.82, +2.07] | +0.10 [+0.01, +0.20] |
| Z2 tuned + fine-tune | +2.60 [+2.47, +2.73] | +0.76 [+0.69, +0.82] |
| Z2 default | +1.56 [+1.47, +1.65] | -0.28 [-0.39, -0.18] |
