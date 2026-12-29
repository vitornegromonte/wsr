## Theta latent smoke test: cifar10, continuation k=400

Smoke test: 40 report seeds (half B), settings chosen on 10 others (half A), 2048 labelled images per seed, at most 200 steps. Points over copying.

| method | gain [95% CI] | setting |
| --- | --- | --- |
| target (continuation) | +3.17 [+2.89, +3.46] |  |
| oracle, true latent change | +2.58 [+2.27, +2.88] |  |
| latent predictor Z0, mse | -1.66 [-1.98, -1.38] | latent cosine 0.33 |
| latent predictor Z0, mse+func | -1.18 [-1.41, -0.96] | latent cosine 0.18 |
| latent predictor Z2, mse | -7.40 [-10.33, -4.95] | latent cosine 0.33 |
| latent predictor Z2, mse+func (used as start) | -0.45 [-0.78, -0.11] | latent cosine 0.17 |
| fine-tune weights from source | +1.83 [+1.63, +2.04] | lr 3e-05, 200 steps |
| fine-tune latent from source | +1.99 [+1.78, +2.21] | lr 0.001, 200 steps |
| fine-tune weights from prediction | +2.00 [+1.78, +2.24] | lr 3e-05, 200 steps |
| fine-tune latent from prediction | +2.04 [+1.81, +2.28] | lr 0.001, 200 steps |

| paired difference | points [95% CI] |
| --- | --- |
| latent minus weights, from source | +0.16 [+0.07, +0.25] |
| latent minus weights, from prediction | +0.04 [-0.05, +0.12] |
| prediction start minus source start, weights | +0.17 [+0.03, +0.31] |
| best predictor minus fine-tune weights | -2.28 [-2.56, -1.99] |
