# Weights only: zoo, regressors, variants, learning curve (E1–E8)

Part of the [experiment log](README.md). Conventions (intervals, units, hardware) are stated there.

## E1. Model zoo

- **Question:** do the MLPs train, and does accuracy rise with data?
- **Setup:** 784 → 64 → 10 MLP, Adam, 5 epochs, batch 128, 50 seeds per size.
  Shared init: seed `s` uses the same key at every size.
- **Result:** mean test accuracy 92.3% (10k), 93.9% (20k), 94.9% (30k), 95.7%
  (40k), 96.5% (60k). CPU and GPU runs agree within 0.01 points.
- **Dense zoo:** 5k to 60k in 5k steps, same settings, 50 seeds per size
  (`results/zoo_dense/`, used by E7).

## E2. Main experiment (shared init)

- **Question:** does a learned regressor beat copying the source weights?
- **Setup:** all 10 pairs in M. Methods: identity, mean shift, ridge (dual form),
  PCA + MLP regressor. Floors: random init (10 draws), cross-seed.
- **Result (10k → 60k):** identity 92.3% accuracy. Regressor −5.1 points
  [−5.7, −4.5]. Ridge −5.1 [−5.7, −4.5]. Mean shift −5.0 [−5.7, −4.3].
  Every method is worse than identity at every pair.
- **Floors:** random init 9.1% ± 2.0%. Cross-seed floor 92–96%, cosine ≈ 0.01.
- **Output:** `results/cpu/results.md`, `results/gpu/results.md` (GPU rerun, same
  conclusions within 0.2 points).

## E3. Residual shrinkage

- **Question:** does a scaled-down residual help?
- **Setup:** predict `source + λ · residual`, λ ∈ {0, 0.25, 0.5, 0.75, 1}, PCA +
  MLP regressor, 100 resamples.
- **Result:** accuracy falls monotonically in λ at every pair. No λ > 0 has an
  interval above zero. At λ = 0.25 cosine rises slightly at some pairs while
  accuracy falls.
- **Output:** `results/cpu/shrinkage.md`.

## E4. Independent init (control)

- **Question:** how much of the shared-init similarity comes from the shared
  start?
- **Setup:** each (seed, size) has its own init key. Same subsets and shuffling.
  Zoo accuracies match the shared zoo (92.3% → 96.5%).
- **Result (10k → 60k):**
  - Identity cosine to target: **0.0001** (shared init: 0.74).
  - Regressor −6.6 points [−8.1, −5.5]. Mean shift −6.2 [−7.4, −5.1].
- **Conclusion:** almost all of the weight-space similarity under shared init is
  due to the common start.
- **Output:** `results/remote/results_indep/results.md`.

## E5. Hidden-unit alignment (H3)

- **Question:** do permutation-matched targets change the result?
- **Setup:** each target's 64 hidden units matched to the source's by Hungarian
  assignment on incoming weights; output units unchanged. The matched target
  computes the same function (checked in tests).
- **Result (10k → 60k), shared init:** regressor −5.1 points, unchanged from
  unaligned (−5.1). Shared init already keeps units aligned.
- **Result, independent init:** identity cosine rises from 0.0001 to 0.37. The
  regressor still loses 5.7 points [−6.9, −4.6], and mean shift 5.5 [−6.5, −4.6].
  Alignment restores weight-space similarity but gives no usable signal for
  accuracy.
- **Bug fixed during this experiment:** in the first aligned runs, identity,
  ridge, and regressor point metrics were computed on the unaligned target. The
  bootstrap was correct. The point metrics are now computed on the aligned
  target, and both aligned runs were regenerated.
- **Output:** `results/remote/results_aligned/`, `results/remote/results_indep_aligned/`.

## E6. Per-unit regressor

- **Question:** does a regressor that shares weights across hidden units, with a
  zero-initialised residual head, do better than the flat PCA regressor?
- **Setup:** each hidden unit is one example (795 numbers: incoming kernel column,
  bias, outgoing row). PCA to 8 codes, a shared MLP, residual head zero-initialised.
  Weight loss only. 100 resamples per pair.
- **Result, all 10 pairs (Δ accuracy, points):**

  | pair | Δ accuracy [95% CI] | Δ cosine | Δ weight MSE |
  |---|---|---|---|
  | 10k → 20k | −0.30 [−0.54, −0.08] | +0.008 | −9e-5 |
  | 10k → 30k | −1.22 [−1.58, −0.86] | +0.023 | −3e-4 |
  | 10k → 40k | −2.09 [−2.62, −1.55] | +0.038 | −5e-4 |
  | 10k → 60k | −4.55 [−5.45, −3.77] | +0.063 | −1e-3 |
  | 20k → 30k | −0.22 [−0.35, −0.11] | +0.001 | −1e-5 |
  | 20k → 40k | −0.49 [−0.73, −0.29] | +0.008 | −1e-4 |
  | 20k → 60k | −1.86 [−2.36, −1.42] | +0.026 | −4e-4 |
  | 30k → 40k | −0.20 [−0.30, −0.11] | −0.001 | +2e-5 |
  | 30k → 60k | −0.77 [−0.97, −0.57] | +0.007 | −1e-4 |
  | 40k → 60k | −0.41 [−0.51, −0.31] | +0.0002 | +4e-6 |

- **Conclusion:** weight-space error improves at most pairs, but accuracy is
  still lost at every pair. The loss grows with the size gap.
- **Output:** `results/remote/unit_regressor_pairs/<src>_<tgt>/unit_regressor.md`.

## E7. Variants: functional loss (1) and size conditioning (3)

Run in parallel on GPU 0. All three arms use the covariance PCA, 1000 training
steps, and 100 resamples at 10k → 60k.

- **Base:** the per-unit regressor from E6, weight loss only.
- **Functional (1):** base plus a distillation loss. The predicted target
  network's logits on 512 unlabelled training images are matched to the real
  target model's logits (softmax cross-entropy against teacher probabilities).
  Weight loss stays in.
- **Size (3):** size-conditioned regressor. The source and target sizes are inputs
  to every unit. Trained on all 66 pairs of the 5k-step grid, with the seed split
  applied across all sizes.

| arm | Δ weight MSE | Δ cosine | Δ accuracy [95% CI] |
|---|---|---|---|
| base | −1.0e-3 | +0.062 | −4.46 [−5.44, −3.56] |
| functional (1) | −9.6e-4 | +0.060 | **−1.46 [−1.75, −1.18]** |
| size (3) | −8.3e-4 | +0.051 | −3.31 [−4.10, −2.75] |
| combined (1 + 3) | −8.0e-4 | +0.049 | −1.45 [−1.72, −1.20] |

- **Combined arm:** functional loss plus size conditioning, trained on the dense
  grid. It gives −1.45 points [−1.72, −1.20], the same as the functional arm alone
  (−1.46). Size conditioning adds nothing once the functional loss is in.
- **Conclusion:** the functional loss gives the largest gain. Size conditioning
  helps on its own but not on top of the functional loss. No arm reaches identity;
  all intervals exclude zero.
- **Not yet tuned:** functional weight (1.0), probe size (512 images), and steps
  (1000).
- **Output:** `results/remote/variants/{base,functional,size,combined}.md`.

## E8. Learning curve over seeds (H4)

- **Question:** does the regressor's gap to identity shrink as seeds increase?
- **Setup:** a 200-seed zoo at 10k and 60k (seeds 0–49 reach the same
  mean accuracy as E1 to within 0.05 points). For n ∈ {10, 25, 50, 100, 200}, use the first n seeds and run the
  paired out-of-bag bootstrap at 10k → 60k: 300 resamples for mean shift and
  ridge, 100 for the regressor. Flat PCA + MLP regressor, as in E2.
- **Result, accuracy (points, [95% CI]):**

  | seeds | mean shift | ridge | regressor |
  |---|---|---|---|
  | 10 | −7.3 [−9.3, −5.6] | −7.3 [−9.2, −5.6] | −7.3 [−10.0, −5.8] |
  | 25 | −5.5 [−6.4, −4.6] | −5.5 [−6.4, −4.6] | −5.6 [−6.6, −4.7] |
  | 50 | −5.0 [−5.6, −4.3] | −5.0 [−5.7, −4.4] | −5.1 [−5.6, −4.3] |
  | 100 | −4.9 [−5.3, −4.4] | −4.9 [−5.5, −4.5] | −5.0 [−5.6, −4.5] |
  | 200 | −5.0 [−5.3, −4.7] | −5.0 [−5.4, −4.7] | −5.3 [−6.0, −4.8] |

- **Result, weight space:** more seeds bring weight-space signal. Ridge and mean
  shift have lower weight MSE than identity at 100 and 200 seeds, and mean shift
  has positive cosine at 200 seeds (+0.002). The regressor is still slightly worse
  than identity in MSE at 200 seeds.
- **Conclusion:** the accuracy gap falls from 7.3 to about 5 points by 50 seeds and
  then stops moving. Doubling the seeds from 100 to 200 does not close it. The data
  limit explains part of the early gap, but not the remaining ~5 points.
- **Output:** `results/remote/learning_curve/learning_curve.md`.
