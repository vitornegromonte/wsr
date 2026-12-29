## Latent CWUP: cifar10, continuation k=400, 2048 images

160 report seeds (half B); choices on 40 other seeds (half A). Trained on the weight average of 8 continuations. Points over copying, 95% CI.

| method | gain [95% CI] | setting |
| --- | --- | --- |
| target, one continuation | +3.12 [+2.97, +3.28] |  |
| fine-tune from source | +1.98 [+1.86, +2.10] | lr 1e-05, 560 steps |
| latent CWUP with phi | +1.14 [+0.99, +1.29] | lam_f 3, latent cosine 0.08 |
| latent CWUP with phi + fine-tune | +2.39 [+2.26, +2.53] | lr 1e-05, 520 steps |
| latent CWUP without phi (Z0) | +0.01 [-0.09, +0.12] | lam_f 3, latent cosine 0.05 |
| latent CWUP without phi (Z0) + fine-tune | +2.40 [+2.27, +2.53] | lr 3e-05, 260 steps |
| P2b: fine-tune (JAX) | +1.84 [+1.71, +1.98] |  |
| P2b: weight-space CWUP + fine-tune | +2.69 [+2.56, +2.82] |  |

| paired difference | points [95% CI] |
| --- | --- |
| latent hybrid minus fine-tune | +0.42 [+0.36, +0.48] |
| latent hybrid: with minus without phi | -0.00 [-0.06, +0.05] |
| latent CWUP alone minus fine-tune | -0.84 [-0.95, -0.73] |
| latent hybrid minus weight-space hybrid (P2b) | -0.30 [-0.36, -0.23] |
| fine-tune: ours minus P2b (protocol check) | +0.13 [+0.08, +0.19] |
