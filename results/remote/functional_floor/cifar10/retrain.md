## Functional floor, retrain, 8 draws per seed

Source 41.99%, one target draw 48.98% (gain +6.99 points). Draws share the initialisation and data and differ only in batch order. Differences are against a single draw, in points, 95% CI over seeds.

| draws averaged | weight average acc | minus one draw | loss / gain | ensemble acc | minus one draw |
| --- | --- | --- | --- | --- | --- |
| 1 | 49.00 | +0.02 [-0.09, +0.15] | -0% | 49.00 | +0.02 [-0.09, +0.15] |
| 2 | 47.46 | -1.51 [-1.81, -1.25] | 22% | 51.19 | +2.21 [+2.10, +2.32] |
| 3 | 47.43 | -1.55 [-1.78, -1.33] | 22% | 52.06 | +3.09 [+3.00, +3.17] |
| 4 | 47.35 | -1.62 [-1.81, -1.45] | 23% | 52.44 | +3.46 [+3.39, +3.54] |
| 5 | 47.34 | -1.64 [-1.84, -1.44] | 23% | 52.71 | +3.74 [+3.67, +3.81] |
| 6 | 47.34 | -1.64 [-1.83, -1.45] | 23% | 52.92 | +3.95 [+3.89, +4.01] |
| 7 | 47.42 | -1.56 [-1.74, -1.39] | 22% | 53.07 | +4.09 [+4.03, +4.16] |
| 8 | 47.44 | -1.54 [-1.74, -1.35] | 22% | 53.15 | +4.18 [+4.11, +4.24] |

| between | disagreement | KL | weight MSE |
| --- | --- | --- | --- |
| two draws | 37.39% | 0.2896 | 8.030e-04 |
| source and a draw | 47.15% | 0.4945 | 7.474e-04 |
