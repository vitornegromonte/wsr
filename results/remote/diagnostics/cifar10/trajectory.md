## History along the size axis, gain vs copying the latest model (95% CI, points)

| history -> target | method | accuracy | cosine (x100) | weight MSE (x1e-4) |
|---|---|---|---|---|
| 10k+20k+30k->50k | mean_shift | -1.70 [-1.93, -1.36] | -0.69 | +0.220 |
| 10k+20k+30k->50k | pair | -1.06 [-1.23, -0.90] | +0.32 | -0.140 |
| 10k+20k+30k->50k | trajectory | -2.06 [-2.34, -1.76] | +1.04 | -0.302 |
| 10k+20k+30k->50k | extrapolate | -1.63 [-1.87, -1.38] | +4.32 | -1.139 |
| 20k+30k+40k->50k | mean_shift | -1.63 [-1.90, -1.36] | -0.73 | +0.247 |
| 20k+30k+40k->50k | pair | -1.32 [-1.50, -1.13] | +0.46 | -0.288 |
| 20k+30k+40k->50k | trajectory | -2.28 [-2.51, -2.03] | +1.59 | -0.554 |
| 20k+30k+40k->50k | extrapolate | -1.49 [-1.70, -1.31] | +5.67 | -1.652 |
