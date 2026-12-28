## Functional floor, continuation k=200, 8 draws per seed

Source 92.30%, one target draw 93.39% (gain +1.09 points). Draws share the initialisation and data and differ only in batch order. Differences are against a single draw, in points, 95% CI over seeds.

| draws averaged | weight average acc | minus one draw | loss / gain | ensemble acc | minus one draw |
| --- | --- | --- | --- | --- | --- |
| 1 | 93.40 | +0.01 [-0.04, +0.05] | -1% | 93.40 | +0.01 [-0.04, +0.05] |
| 2 | 93.59 | +0.19 [+0.15, +0.23] | -18% | 93.60 | +0.20 [+0.16, +0.24] |
| 3 | 93.65 | +0.26 [+0.23, +0.29] | -24% | 93.66 | +0.27 [+0.23, +0.30] |
| 4 | 93.68 | +0.28 [+0.25, +0.31] | -26% | 93.69 | +0.30 [+0.27, +0.32] |
| 5 | 93.70 | +0.31 [+0.28, +0.34] | -28% | 93.72 | +0.32 [+0.30, +0.35] |
| 6 | 93.72 | +0.32 [+0.30, +0.35] | -30% | 93.73 | +0.34 [+0.31, +0.36] |
| 7 | 93.73 | +0.33 [+0.31, +0.36] | -31% | 93.75 | +0.35 [+0.33, +0.37] |
| 8 | 93.74 | +0.34 [+0.32, +0.36] | -31% | 93.74 | +0.35 [+0.33, +0.37] |

| between | disagreement | KL | weight MSE |
| --- | --- | --- | --- |
| two draws | 2.85% | 0.0240 | 1.616e-04 |
| source and a draw | 3.42% | 0.0301 | 2.403e-04 |
