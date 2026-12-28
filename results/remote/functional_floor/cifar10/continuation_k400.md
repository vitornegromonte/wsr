## Functional floor, continuation k=400, 8 draws per seed

Source 41.99%, one target draw 45.12% (gain +3.13 points). Draws share the initialisation and data and differ only in batch order. Differences are against a single draw, in points, 95% CI over seeds.

| draws averaged | weight average acc | minus one draw | loss / gain | ensemble acc | minus one draw |
| --- | --- | --- | --- | --- | --- |
| 1 | 45.11 | -0.01 [-0.19, +0.17] | 0% | 45.11 | -0.01 [-0.19, +0.17] |
| 2 | 47.02 | +1.90 [+1.77, +2.03] | -61% | 47.17 | +2.05 [+1.92, +2.19] |
| 3 | 47.81 | +2.69 [+2.58, +2.79] | -86% | 48.15 | +3.03 [+2.92, +3.14] |
| 4 | 48.19 | +3.08 [+2.98, +3.17] | -98% | 48.59 | +3.48 [+3.39, +3.56] |
| 5 | 48.40 | +3.28 [+3.19, +3.38] | -105% | 48.84 | +3.72 [+3.64, +3.80] |
| 6 | 48.57 | +3.45 [+3.36, +3.53] | -110% | 49.10 | +3.98 [+3.90, +4.06] |
| 7 | 48.66 | +3.54 [+3.44, +3.65] | -113% | 49.25 | +4.13 [+4.06, +4.21] |
| 8 | 48.78 | +3.66 [+3.56, +3.76] | -117% | 49.35 | +4.23 [+4.15, +4.31] |

| between | disagreement | KL | weight MSE |
| --- | --- | --- | --- |
| two draws | 40.33% | 0.3235 | 1.112e-04 |
| source and a draw | 43.25% | 0.3980 | 1.176e-04 |
