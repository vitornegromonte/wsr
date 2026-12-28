## Functional floor, retrain, 8 draws per seed

Source 92.30%, one target draw 96.49% (gain +4.19 points). Draws share the initialisation and data and differ only in batch order. Differences are against a single draw, in points, 95% CI over seeds.

| draws averaged | weight average acc | minus one draw | loss / gain | ensemble acc | minus one draw |
| --- | --- | --- | --- | --- | --- |
| 1 | 96.47 | -0.01 [-0.05, +0.02] | 0% | 96.47 | -0.01 [-0.05, +0.02] |
| 2 | 96.34 | -0.15 [-0.21, -0.09] | 3% | 96.63 | +0.14 [+0.12, +0.16] |
| 3 | 96.32 | -0.17 [-0.23, -0.12] | 4% | 96.68 | +0.19 [+0.18, +0.21] |
| 4 | 96.32 | -0.16 [-0.21, -0.12] | 4% | 96.71 | +0.23 [+0.21, +0.24] |
| 5 | 96.30 | -0.19 [-0.23, -0.15] | 5% | 96.73 | +0.25 [+0.23, +0.27] |
| 6 | 96.31 | -0.18 [-0.22, -0.14] | 4% | 96.74 | +0.25 [+0.23, +0.27] |
| 7 | 96.31 | -0.18 [-0.23, -0.13] | 4% | 96.75 | +0.27 [+0.25, +0.29] |
| 8 | 96.32 | -0.17 [-0.21, -0.13] | 4% | 96.77 | +0.28 [+0.27, +0.30] |

| between | disagreement | KL | weight MSE |
| --- | --- | --- | --- |
| two draws | 1.80% | 0.0213 | 1.643e-03 |
| source and a draw | 5.94% | 0.1213 | 4.282e-03 |
