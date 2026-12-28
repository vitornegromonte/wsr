## History along the size axis, gain vs copying the latest model (95% CI, points)

| history -> target | method | accuracy | cosine (x100) | weight MSE (x1e-4) |
|---|---|---|---|---|
| 10k+20k+30k->60k | mean_shift | -0.45 [-0.60, -0.30] | -0.45 | +0.640 |
| 10k+20k+30k->60k | pair | +0.01 [-0.06, +0.08] | +1.48 | -2.274 |
| 10k+20k+30k->60k | trajectory | -0.08 [-0.17, -0.01] | +1.53 | -2.330 |
| 10k+20k+30k->60k | extrapolate | -0.12 [-0.16, -0.09] | +0.28 | -0.233 |
| 20k+30k+40k->60k | mean_shift | -0.17 [-0.22, -0.09] | -0.35 | +0.583 |
| 20k+30k+40k->60k | pair | -0.09 [-0.14, -0.04] | +0.36 | -0.423 |
| 20k+30k+40k->60k | trajectory | -0.30 [-0.41, -0.20] | +0.52 | -0.671 |
| 20k+30k+40k->60k | extrapolate | -0.24 [-0.29, -0.20] | +0.75 | -1.082 |
