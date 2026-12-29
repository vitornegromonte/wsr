## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +3.13 [+3.00, +3.26] |  |
| Z2 tuned | +1.53 [+1.42, +1.64] | -1.60 [-1.69, -1.49] |
| Z2 tuned + fine-tune | +3.48 [+3.35, +3.61] | +0.35 [+0.30, +0.41] |
| Z2 default | +1.53 [+1.42, +1.64] | -1.60 [-1.69, -1.49] |
