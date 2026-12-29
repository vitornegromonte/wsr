## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +3.13 [+3.00, +3.26] |  |
| Z2 tuned | +2.21 [+2.09, +2.33] | -0.92 [-1.01, -0.82] |
| Z2 tuned + fine-tune | +3.82 [+3.69, +3.94] | +0.69 [+0.62, +0.75] |
| Z2 default | +1.78 [+1.68, +1.87] | -1.35 [-1.45, -1.25] |
