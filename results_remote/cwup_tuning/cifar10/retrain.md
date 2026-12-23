## Held-out tuning, regime retrain

Target gains +6.95 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +1.62 [+1.49, +1.75] |  |
| Z0 tuned | +0.48 [+0.39, +0.56] | -1.15 [-1.27, -1.02] |
| Z0 default | +0.42 [+0.35, +0.49] | -1.20 [-1.33, -1.07] |
| Z2 tuned | +1.26 [+1.14, +1.39] | -0.37 [-0.47, -0.27] |
| Z2 default | +1.27 [+1.16, +1.38] | -0.35 [-0.44, -0.26] |
