## Theta-200M on our MLPs: mnist

50 seeds, 50890 weights per network, latent (2048, 128) per network. Accuracy differences in points, 95% bootstrap CI.

| quantity | value |
| --- | --- |
| source accuracy | 92.30% |
| round trip Dec(Enc(w)) accuracy | 91.91% (-0.39 [-0.47, -0.31]) |
| round trip relative weight error | 0.250 |

### retrain: target gains +4.17 points

| method | gain over source | fraction of target gain |
| --- | --- | --- |
| direct oracle Dec(Enc(w*)) | +3.80 [+3.66, +3.93] | 91% |
| residual oracle w + Dec(Enc(w*)) − Dec(Enc(w)) | +3.85 [+3.72, +3.97] | 92% |
| latent mean shift (5-fold) | -1.42 [-1.63, -1.23] | -34% |
| weight mean shift (5-fold) | -4.81 [-5.16, -4.44] | -115% |

Residual oracle change vs true change: cosine 0.950, norm ratio 1.08 (median).

### continuation k=200: target gains +1.10 points

| method | gain over source | fraction of target gain |
| --- | --- | --- |
| direct oracle Dec(Enc(w*)) | +0.74 [+0.64, +0.84] | 67% |
| residual oracle w + Dec(Enc(w*)) − Dec(Enc(w)) | +0.97 [+0.89, +1.04] | 88% |
| latent mean shift (5-fold) | -0.12 [-0.17, -0.06] | -11% |
| weight mean shift (5-fold) | -0.28 [-0.34, -0.21] | -25% |

Residual oracle change vs true change: cosine 0.802, norm ratio 1.26 (median).
