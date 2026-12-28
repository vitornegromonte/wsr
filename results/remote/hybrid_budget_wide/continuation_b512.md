## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.07 [+0.96, +1.19] |  |
| Z2 tuned | +1.54 [+1.42, +1.66] | +0.47 [+0.38, +0.55] |
| Z2 tuned + fine-tune | +1.79 [+1.66, +1.92] | +0.71 [+0.65, +0.78] |
| Z2 default | +1.24 [+1.16, +1.33] | +0.17 [+0.08, +0.27] |
