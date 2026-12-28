## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.41 [+1.29, +1.54] |  |
| Z2 tuned | +1.75 [+1.62, +1.87] | +0.33 [+0.25, +0.42] |
| Z2 tuned + fine-tune | +2.16 [+2.04, +2.29] | +0.75 [+0.68, +0.82] |
| Z2 default | +1.39 [+1.29, +1.48] | -0.03 [-0.12, +0.06] |
