## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +2.42 [+2.29, +2.54] |  |
| Z2 tuned | +1.44 [+1.33, +1.55] | -0.98 [-1.07, -0.89] |
| Z2 tuned + fine-tune | +2.67 [+2.54, +2.79] | +0.25 [+0.18, +0.31] |
| Z2 default | +1.44 [+1.33, +1.55] | -0.98 [-1.07, -0.89] |
