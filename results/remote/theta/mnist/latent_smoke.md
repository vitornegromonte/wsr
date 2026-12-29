## Theta latent smoke test: mnist, continuation k=200

Smoke test: 40 report seeds (half B), settings chosen on 10 others (half A), 2048 labelled images per seed, at most 200 steps. Points over copying.

| method | gain [95% CI] | setting |
| --- | --- | --- |
| target (continuation) | +0.80 [+0.71, +0.89] |  |
| oracle, true latent change | +0.68 [+0.58, +0.78] |  |
| latent predictor Z0, mse | +0.03 [-0.04, +0.10] | latent cosine 0.37 |
| latent predictor Z0, mse+func | +0.02 [-0.06, +0.09] | latent cosine 0.30 |
| latent predictor Z2, mse | +0.17 [+0.07, +0.27] | latent cosine 0.35 |
| latent predictor Z2, mse+func (used as start) | +0.17 [+0.08, +0.26] | latent cosine 0.25 |
| fine-tune weights from source | +0.24 [+0.15, +0.33] | lr 0.0001, 200 steps |
| fine-tune latent from source | +0.23 [+0.14, +0.34] | lr 0.003, 120 steps |
| fine-tune weights from prediction | +0.40 [+0.32, +0.48] | lr 0.0001, 180 steps |
| fine-tune latent from prediction | +0.39 [+0.30, +0.48] | lr 0.001, 140 steps |

| paired difference | points [95% CI] |
| --- | --- |
| latent minus weights, from source | -0.01 [-0.05, +0.04] |
| latent minus weights, from prediction | -0.01 [-0.05, +0.03] |
| prediction start minus source start, weights | +0.16 [+0.12, +0.20] |
| best predictor minus fine-tune weights | -0.06 [-0.13, +0.01] |
