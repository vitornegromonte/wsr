## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +2.24 [+2.11, +2.37] |  |
| Z2 tuned | +2.05 [+1.93, +2.18] | -0.19 [-0.28, -0.10] |
| Z2 default | +1.70 [+1.60, +1.79] | -0.55 [-0.64, -0.46] |
