## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +2.78 [+2.64, +2.90] |  |
| Z2 tuned | +1.53 [+1.42, +1.64] | -1.24 [-1.34, -1.14] |
| Z2 default | +1.53 [+1.42, +1.64] | -1.24 [-1.34, -1.14] |
