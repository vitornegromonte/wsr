## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +2.42 [+2.29, +2.54] |  |
| Z2 tuned | +2.05 [+1.93, +2.18] | -0.37 [-0.45, -0.28] |
| Z2 tuned + fine-tune | +3.14 [+3.01, +3.26] | +0.72 [+0.66, +0.78] |
| Z2 default | +1.69 [+1.60, +1.79] | -0.73 [-0.83, -0.63] |
