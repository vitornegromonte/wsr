## Held-out tuning, regime continuation

Target gains +6.77 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.84 [+1.71, +1.98] |  |
| Z2 tuned | +2.28 [+2.15, +2.41] | +0.43 [+0.33, +0.53] |
| Z2 tuned + fine-tune | +3.03 [+2.90, +3.16] | +1.18 [+1.11, +1.25] |
| Z2 default | +1.73 [+1.64, +1.81] | -0.12 [-0.22, -0.02] |
