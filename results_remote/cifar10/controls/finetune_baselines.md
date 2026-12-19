## Fine-tuning the source on 512 probe images, 10000 -> 50000

Accuracy difference from the source model itself, in points (95% CI over seeds).
`ft_oracle_distill` uses the true target model at test time: a ceiling, not a method.

| method | lr | steps | delta accuracy [95% CI] |
|---|---|---|---|
| ft_labels | 0.0001 | 10 | +0.90 [+0.73, +1.06] |
| ft_labels | 0.0001 | 50 | +0.13 [-0.05, +0.33] |
| ft_labels | 0.0001 | 200 | -1.47 [-1.67, -1.27] |
| ft_oracle_distill | 0.0001 | 10 | +0.61 [+0.41, +0.82] |
| ft_oracle_distill | 0.0001 | 50 | +0.90 [+0.67, +1.12] |
| ft_oracle_distill | 0.0001 | 200 | +0.84 [+0.59, +1.08] |
| ft_labels | 0.001 | 10 | -4.21 [-4.51, -3.89] |
| ft_labels | 0.001 | 50 | -4.87 [-5.11, -4.64] |
| ft_labels | 0.001 | 200 | -5.56 [-5.77, -5.36] |
| ft_oracle_distill | 0.001 | 10 | -1.69 [-1.97, -1.42] |
| ft_oracle_distill | 0.001 | 50 | +0.08 [-0.16, +0.32] |
| ft_oracle_distill | 0.001 | 200 | +0.43 [+0.17, +0.68] |
