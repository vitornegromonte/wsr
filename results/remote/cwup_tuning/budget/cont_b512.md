## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +0.82 [+0.70, +0.96] |  |
| Z2 tuned | +1.54 [+1.42, +1.66] | +0.72 [+0.63, +0.81] |
| Z2 default | +1.24 [+1.16, +1.33] | +0.42 [+0.32, +0.52] |
