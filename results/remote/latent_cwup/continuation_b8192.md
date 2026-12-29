## Latent CWUP: cifar10, continuation k=400, 8192 images

160 report seeds (half B); choices on 40 other seeds (half A). Trained on the weight average of 8 continuations. Points over copying, 95% CI.

| method | gain [95% CI] | setting |
| --- | --- | --- |
| target, one continuation | +3.12 [+2.97, +3.28] |  |
| fine-tune from source | +3.28 [+3.15, +3.42] | lr 0.0001, 600 steps |
| latent CWUP with phi | +1.42 [+1.28, +1.55] | lam_f 3, latent cosine 0.09 |
| latent CWUP with phi + fine-tune | +3.82 [+3.68, +3.95] | lr 0.0001, 600 steps |
| latent CWUP without phi (Z0) | +0.01 [-0.10, +0.11] | lam_f 3, latent cosine 0.05 |
| latent CWUP without phi (Z0) + fine-tune | +3.87 [+3.73, +4.01] | lr 0.0001, 600 steps |
| P2b: fine-tune (JAX) | +3.34 [+3.20, +3.49] |  |
| P2b: weight-space CWUP + fine-tune | +3.98 [+3.84, +4.13] |  |

| paired difference | points [95% CI] |
| --- | --- |
| latent hybrid minus fine-tune | +0.54 [+0.48, +0.59] |
| latent hybrid: with minus without phi | -0.05 [-0.10, -0.00] |
| latent CWUP alone minus fine-tune | -1.87 [-1.99, -1.74] |
| latent hybrid minus weight-space hybrid (P2b) | -0.16 [-0.25, -0.08] |
| fine-tune: ours minus P2b (protocol check) | -0.06 [-0.13, +0.02] |
