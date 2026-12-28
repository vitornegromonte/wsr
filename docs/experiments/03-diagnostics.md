# Diagnostics: is the large-data network predictable at all? (E14–E17)

Part of the [experiment log](README.md). Conventions (intervals, units, hardware) are stated there.

## E14. Diagnostics: is predicting the large-data weights possible at all?

Three checks that need no new method. All at the headline pair (MNIST 10k → 60k,
CIFAR-10 10k → 50k), 50 seeds.

- **True path (`interp`).** Accuracy of `w_src + a (w_tgt - w_src)` using the *true*
  target (an oracle, so a diagnostic and not a method).

  | | a = 0 | 0.5 | 1.0 | best a | a = 1.2 |
  |---|---|---|---|---|---|
  | MNIST | 92.30 | 94.86 | 96.47 | 1.1 (96.55) | 96.53 |
  | CIFAR-10 | 41.99 | 46.30 | 49.00 | 0.9 (49.07) | 47.38 |

  No barrier on average. The fraction of seeds whose accuracy never dips (tolerance
  0.01 points) is 96% on MNIST and 32% on CIFAR-10, the latter because accuracy is
  noisy along the path. So a step in the right direction helps; the difficulty is the
  direction.
- **Order noise (`noise`).** A second target trained from the same initialisation on the
  same data with a different batch order (`train_zoo --shuffle-offset`, 50 seeds).

  | | MNIST | CIFAR-10 |
  |---|---|---|
  | weight MSE, source vs target | 4.28e-3 | 7.43e-4 |
  | weight MSE, target vs other-order target | 1.57e-3 | 8.06e-4 |
  | cosine, source vs target | 0.739 | 0.592 |
  | cosine, target vs other-order target | 0.914 | 0.641 |
  | share of source–target distance that is order noise (ρ) | **18%** | **54%** |
  | accuracy of the average of the two targets | 96.34 (single: 96.47) | 47.46 (single: 49.00) |

  Here ρ = ½·E‖w_m − w_m′‖² / E‖w_m − w_n‖². It is a proxy: it conditions on a shared
  initialisation, not on the source weights. On MNIST the target is mostly determined by
  the initialisation and the data. On CIFAR-10 about half of the distance is shuffling
  luck, and averaging two runs is worse than either.
- **Data budget (`databudget`).** Fine-tune the source on the first n images of the
  training pool (labelled), up to 200 steps, lr ∈ {1e-4, 3e-4, 1e-3}, chosen on
  validation seeds 30–39 and scored on test seeds 40–49. Gain vs the source (points):

  | images | MNIST (ceiling 4.2) | CIFAR-10 (ceiling 7.0) |
  |---|---|---|
  | 512 | +0.11 [+0.01, +0.22] | +0.85 [+0.41, +1.33] |
  | 2048 | +0.23 [+0.08, +0.39] | +1.88 [+1.51, +2.26] |
  | 10,000 | +0.71 [+0.45, +0.99] | +2.87 [+2.31, +3.43] |
  | whole pool | +1.09 [+0.86, +1.33] | +3.15 [+2.60, +3.75] |

  The pools are the first n images of the training pool and may overlap with a source
  model's own training subset.
- **Conclusion:** the source weights do not contain the extra data, and giving plain
  fine-tuning that data closes about 26% (MNIST) and 45% (CIFAR-10) of the gap. A
  weights-only predictor closes about 7%.

## E15. Warm start with controls

Same protocol as E12 (5-fold cross-validation over seeds, fine-tune on the full labelled
pool, goal within 0.5 points of the seed's true target accuracy), now with the tuned
functional regressor (MNIST λ=10, CIFAR-10 λ=3; 2048 probes, code 16, 1000 steps) and
two extra starting points: `source_ft` (the source after 50 steps at lr 1e-4 on 2048
labelled images) and `mean_shift` (source plus the mean residual of the training folds).

| | MNIST 10k→60k | CIFAR-10 10k→50k |
|---|---|---|
| median steps: scratch / source / source_ft / mean_shift / **predicted** | 1850 / 1350 / 1350 / 1200 / **1000** | 1675 / 1450 / 1400 / 1350 / **1350** |
| fraction reaching the goal (same order) | all 100% | 84 / 90 / 92 / 94 / 94% |
| predicted minus source (steps) | **−334 [−365, −301]** | −72 [−118, −27] |
| predicted minus source_ft | **−338 [−368, −305]** | −80 [−130, −33] |
| predicted minus mean_shift | **−191 [−227, −156]** | +16 [−25, +63] (n.s.) |
| predicted minus scratch | −813 [−851, −777] | −326 [−411, −243] |

- **Conclusion:** the brief fine-tune does nothing (`source_ft` ≈ `source`), so the
  control suggested in E12 does not explain the warm-start gain. On MNIST the learned
  prediction beats the mean-shift start by 191 steps. On CIFAR-10 it ties it.
- **Still missing:** a warm start from a predictor trained with the other-seed teacher
  (E10), to see whether the warm-start gain needs target-specific information.

## E16. History along the size axis

- **Question:** does giving the predictor a model's history (smaller-size models of the
  same seed) help forecast a larger model?
- **Setup:** `weight_space.predictors.trajectory`. The input of each hidden unit is the latest model's
  unit code plus the codes of its successive changes. Same network, loss and training loop
  as the per-unit regressor, so a history of length one is the ordinary regressor and
  isolates the value of the history. Scored against copying the *latest* model, paired
  out-of-bag bootstrap, 50 resamples. Hyperparameters are those tuned for the plain pair
  (MNIST λ=10, CIFAR-10 λ=3; 2048 probes, code 16); they were not re-tuned for the wider
  input. `extrapolate` is `w_latest + c (w_latest − w_previous)` with c fitted.
- **Result, accuracy gain vs copying the latest model (points):**

  | history → target | mean shift | latest only | full history | extrapolate |
  |---|---|---|---|---|
  | MNIST 10k+20k+30k → 60k | −0.45 [−0.60, −0.30] | +0.01 [−0.06, +0.08] | −0.08 [−0.17, −0.01] | −0.12 [−0.16, −0.09] |
  | MNIST 20k+30k+40k → 60k | −0.17 [−0.22, −0.09] | −0.09 [−0.14, −0.04] | −0.30 [−0.41, −0.20] | −0.24 [−0.29, −0.20] |
  | CIFAR-10 10k+20k+30k → 50k | −1.70 [−1.93, −1.36] | −1.06 [−1.23, −0.90] | −2.06 [−2.34, −1.76] | −1.63 [−1.87, −1.38] |
  | CIFAR-10 20k+30k+40k → 50k | −1.63 [−1.90, −1.36] | −1.32 [−1.50, −1.13] | −2.28 [−2.51, −2.03] | −1.49 [−1.70, −1.31] |

- **Weight space improves.** Extrapolation and the history regressor have the best cosine
  and weight MSE in the table (for example cosine +4.3 and MSE −1.1e-4 on CIFAR-10 for
  extrapolation) while accuracy falls, the weight-versus-function disagreement of E6/E7.
- **Conclusion:** in this setup the history does not help. Given the history, the
  regressor is worse than with the latest model alone in all four settings, and linear
  extrapolation is below copying everywhere. The caveat is that the hyperparameters were
  not re-tuned for the history input.

## E17. Seed-specificity

- **Question:** does a predictor use information about *this* seed? A generic predictor
  gives every seed nearly the same change; a seed-specific one is closer to its own
  seed's true change than to another's.
- **Setup:** `weight_space.experiments.specificity`. 5-fold cross-validation over the 50
  seeds, so each seed is predicted by a regressor that never saw it. Comparisons are only
  between held-out seeds of the same fold. Tuned functional regressor (MNIST λ=10, CIFAR-10
  λ=3; 2048 probes, code 16, 1000 steps), the weight-only regressor (MNIST code 16, 3000
  steps; CIFAR-10 code 8, 1000 steps), the other-seed-teacher regressor, mean shift, and
  50-step fine-tuning of the source on 2048 labelled images (lr 1e-4). Three measures,
  each reported as a gap (own minus other, so positive = seed-specific):
  - *residual gap*: cosine between the predicted and the true **weight change**;
  - *logit-change gap*: the same cosine for the **change in the network's outputs** on the
    test images, with the source's own outputs removed;
  - *function gap*: KL(other target ‖ prediction) minus KL(own target ‖ prediction), also
    as a paired difference from identity, because a source already resembles its own
    target (shared initialisation and nested data).
- **Result (accuracy gain in points; gaps with 95% CI over seeds):**

  MNIST 10k → 60k

  | method | accuracy | residual gap | logit-change gap | function gap minus identity's (1e-4) |
  |---|---|---|---|---|
  | mean shift | −4.80 | −0.0000 [−0.0053, +0.0053] | +0.016 [+0.001, +0.031] | +7 [−24, +40] |
  | fine-tune | +0.21 | +0.159 [+0.154, +0.163] | **+0.091** [+0.075, +0.107] | +3 [−6, +13] |
  | weight only | −1.61 | **+0.574** [+0.565, +0.583] | +0.012 [+0.000, +0.024] | +43 [+13, +70] |
  | functional | +0.37 | +0.493 [+0.485, +0.502] | +0.011 [−0.000, +0.021] | +27 [+14, +40] |
  | other-seed teacher | +0.35 | +0.493 [+0.485, +0.501] | +0.010 [−0.001, +0.020] | +25 [+12, +37] |

  CIFAR-10 10k → 50k

  | method | accuracy | residual gap | logit-change gap | function gap minus identity's (1e-4) |
  |---|---|---|---|---|
  | mean shift | −2.00 | +0.0000 [−0.0037, +0.0040] | +0.047 [+0.023, +0.071] | −5 [−42, +35] |
  | fine-tune | +1.80 | +0.065 [+0.062, +0.068] | **+0.274** [+0.257, +0.292] | +17 [−47, +74] |
  | weight only | −1.30 | +0.184 [+0.179, +0.188] | +0.040 [+0.026, +0.054] | +34 [−16, +84] |
  | functional | +0.31 | +0.199 [+0.195, +0.202] | +0.096 [+0.084, +0.110] | +16 [−5, +36] |
  | other-seed teacher | +0.31 | +0.200 [+0.196, +0.203] | +0.099 [+0.085, +0.113] | +10 [−9, +30] |

  Identity's own function gap, for scale: +27 [+14, +40] on MNIST and +135 [+67, +204] on
  CIFAR-10 (1e-4). Mean cosines with the own and other seed's true weight change: MNIST
  functional 0.53 and 0.04, weight only 0.60 and 0.03; CIFAR-10 functional 0.22 and 0.02,
  weight only 0.20 and 0.02.
- **Conclusions:**
  - **In weight space the regressors are strongly seed-specific**, far more than mean shift
    (zero by construction) or fine-tuning. A cosine of about 0.5 explains roughly a quarter
    of the squared residual, matching the 22–24% weight-MSE reduction in E6/E7.
  - **The teacher does not matter for specificity.** Residual gaps with the true and the
    other-seed teacher are 0.4934 and 0.4929 on MNIST and 0.1985 and 0.1996 on CIFAR-10.
    The specificity comes from the weight loss.
  - **It barely reaches behaviour.** The regressors' logit-change gaps are small (about
    0.01 on MNIST, 0.04–0.10 on CIFAR-10), close to or below mean shift's on MNIST. The
    weight-only regressor is the most seed-specific in weight space and loses the most
    accuracy, which is the weight-versus-function disagreement again.
  - **Fine-tuning is the most behaviourally seed-specific** (0.09 and 0.27) even though it
    is less specific in weight space. A gradient step on the data gives a change in the
    outputs that tracks what the data does to *this* model.
  - **On function gaps the regressors beat identity on MNIST** (+27 and +43 over identity's
    +27) but not clearly on CIFAR-10.
- **Why this matters:** the earlier reading of E10 ("generic") is corrected. What is
  missing from the regressors is behavioural, data-dependent specificity, which is what
  Proposition 1 predicts and what fine-tuning has.
