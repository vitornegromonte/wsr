## Held-out tuning, regime continuation

Target gains +0.80 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +0.21 [+0.17, +0.25] |  |
| Z2 tuned | +0.45 [+0.42, +0.48] | +0.24 [+0.20, +0.27] |
| Z2 tuned + fine-tune | +0.55 [+0.51, +0.59] | +0.33 [+0.31, +0.36] |
| Z2 default | +0.45 [+0.42, +0.48] | +0.23 [+0.20, +0.26] |
