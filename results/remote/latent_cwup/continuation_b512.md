## Latent CWUP: cifar10, continuation k=400, 512 images

160 report seeds (half B); choices on 40 other seeds (half A). Trained on the weight average of 8 continuations. Points over copying, 95% CI.

| method | gain [95% CI] | setting |
| --- | --- | --- |
| target, one continuation | +3.12 [+2.97, +3.28] |  |
| fine-tune from source | +1.06 [+0.95, +1.18] | lr 1e-05, 220 steps |
| latent CWUP with phi | +0.72 [+0.57, +0.87] | lam_f 3, latent cosine 0.06 |
| latent CWUP with phi + fine-tune | +1.21 [+1.07, +1.35] | lr 1e-05, 120 steps |
| latent CWUP without phi (Z0) | +0.01 [-0.09, +0.12] | lam_f 3, latent cosine 0.05 |
| latent CWUP without phi (Z0) + fine-tune | +1.36 [+1.24, +1.49] | lr 1e-05, 160 steps |
| P2b: fine-tune (JAX) | +1.07 [+0.96, +1.19] |  |
| P2b: weight-space CWUP + fine-tune | +1.79 [+1.66, +1.92] |  |

| paired difference | points [95% CI] |
| --- | --- |
| latent hybrid minus fine-tune | +0.14 [+0.07, +0.22] |
| latent hybrid: with minus without phi | -0.15 [-0.24, -0.07] |
| latent CWUP alone minus fine-tune | -0.34 [-0.45, -0.23] |
| latent hybrid minus weight-space hybrid (P2b) | -0.58 [-0.66, -0.50] |
| fine-tune: ours minus P2b (protocol check) | -0.01 [-0.04, +0.02] |
