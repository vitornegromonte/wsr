## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +3.35 [+3.20, +3.49] |  |
| Z2 tuned | +1.53 [+1.42, +1.64] | -1.81 [-1.91, -1.71] |
| Z2 tuned + fine-tune | +3.61 [+3.48, +3.75] | +0.27 [+0.21, +0.32] |
| Z2 default | +1.53 [+1.42, +1.64] | -1.81 [-1.91, -1.71] |
