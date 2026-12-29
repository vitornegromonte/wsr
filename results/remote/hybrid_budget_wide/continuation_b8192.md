## Held-out tuning, regime continuation

Target gains +3.13 points. Settings chosen on 40 validation seeds and test half A; scored on 160 other seeds and half B. Gains in points over copying.

| method | gain [95% CI] | vs tuned fine-tune |
| --- | --- | --- |
| finetune (tuned on held-out) | +3.35 [+3.20, +3.49] |  |
| Z2 tuned | +2.21 [+2.09, +2.33] | -1.14 [-1.23, -1.04] |
| Z2 tuned + fine-tune | +3.99 [+3.84, +4.13] | +0.64 [+0.59, +0.70] |
| Z2 default | +1.78 [+1.68, +1.87] | -1.57 [-1.68, -1.45] |
