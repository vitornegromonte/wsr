## Held-out tuning, regime continuation

Target gains +1.07 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +0.21 [+0.17, +0.25] |  |
| Z2 tuned | +0.54 [+0.51, +0.58] | +0.33 [+0.30, +0.36] |
| Z2 tuned + fine-tune | +0.63 [+0.59, +0.67] | +0.41 [+0.39, +0.44] |
| Z2 default | +0.46 [+0.43, +0.49] | +0.25 [+0.22, +0.28] |
