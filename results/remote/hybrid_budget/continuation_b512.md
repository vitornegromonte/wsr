## Held-out tuning, regime continuation

Target gains +3.15 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.02 [+0.91, +1.14] |  |
| Z2 tuned | +1.54 [+1.42, +1.66] | +0.52 [+0.43, +0.60] |
| Z2 tuned + fine-tune | +1.75 [+1.62, +1.88] | +0.73 [+0.66, +0.80] |
| Z2 default | +1.20 [+1.12, +1.29] | +0.18 [+0.08, +0.27] |
