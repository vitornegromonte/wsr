## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.14 [+1.02, +1.26] |  |
| Z2 tuned | +1.74 [+1.62, +1.87] | +0.61 [+0.51, +0.70] |
| Z2 default | +1.39 [+1.29, +1.48] | +0.25 [+0.15, +0.34] |
