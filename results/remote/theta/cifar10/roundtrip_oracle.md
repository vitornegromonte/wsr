## Theta-200M on our MLPs: cifar10

50 seeds, 197322 weights per network, latent (2048, 128) per network. Accuracy differences in points, 95% bootstrap CI.

| quantity | value |
| --- | --- |
| source accuracy | 41.99% |
| round trip Dec(Enc(w)) accuracy | 41.08% (-0.91 [-1.06, -0.76]) |
| round trip relative weight error | 0.350 |

### retrain: target gains +7.00 points

| method | gain over source | fraction of target gain |
| --- | --- | --- |
| direct oracle Dec(Enc(w*)) | +5.92 [+5.65, +6.20] | 85% |
| residual oracle w + Dec(Enc(w*)) − Dec(Enc(w)) | +5.62 [+5.35, +5.92] | 80% |
| latent mean shift (5-fold) | -1.33 [-1.55, -1.11] | -19% |
| weight mean shift (5-fold) | -2.00 [-2.16, -1.82] | -28% |

Residual oracle change vs true change: cosine 0.928, norm ratio 0.98 (median).

### continuation k=400: target gains +3.14 points

| method | gain over source | fraction of target gain |
| --- | --- | --- |
| direct oracle Dec(Enc(w*)) | +2.28 [+2.04, +2.53] | 73% |
| residual oracle w + Dec(Enc(w*)) − Dec(Enc(w)) | +3.26 [+3.02, +3.50] | 104% |
| latent mean shift (5-fold) | -0.39 [-0.48, -0.30] | -13% |
| weight mean shift (5-fold) | -0.43 [-0.51, -0.33] | -14% |

Residual oracle change vs true change: cosine 0.800, norm ratio 1.12 (median).
