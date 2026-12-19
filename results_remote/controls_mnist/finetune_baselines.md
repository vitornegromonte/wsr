## Fine-tuning the source on 512 probe images, 10000 -> 60000

Accuracy difference from the source model itself, in points (95% CI over seeds).
`ft_oracle_distill` uses the true target model at test time: a ceiling, not a method.

| method | lr | steps | delta accuracy [95% CI] |
|---|---|---|---|
| ft_labels | 0.0001 | 10 | +0.11 [+0.07, +0.15] |
| ft_labels | 0.0001 | 50 | -0.04 [-0.11, +0.02] |
| ft_labels | 0.0001 | 200 | -0.42 [-0.49, -0.35] |
| ft_oracle_distill | 0.0001 | 10 | +0.15 [+0.11, +0.19] |
| ft_oracle_distill | 0.0001 | 50 | +0.10 [+0.04, +0.15] |
| ft_oracle_distill | 0.0001 | 200 | -0.08 [-0.14, -0.01] |
| ft_labels | 0.001 | 10 | -0.80 [-0.93, -0.68] |
| ft_labels | 0.001 | 50 | -1.58 [-1.67, -1.47] |
| ft_labels | 0.001 | 200 | -2.92 [-2.99, -2.85] |
| ft_oracle_distill | 0.001 | 10 | -0.29 [-0.40, -0.20] |
| ft_oracle_distill | 0.001 | 50 | -0.60 [-0.68, -0.52] |
| ft_oracle_distill | 0.001 | 200 | -0.60 [-0.68, -0.53] |
