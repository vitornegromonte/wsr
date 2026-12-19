# Experiment log

One entry per experiment: the question it answers, how it was run, the result,
and where the output lives. Intervals are 95% paired out-of-bag bootstrap
intervals over seeds, on `method − identity`, at 10k → 60k unless stated.
Accuracy differences are in percentage points.

Hardware: CPU runs were on this workstation (8 cores). GPU runs were on
a 2-GPU workstation (RTX PRO 6000), using **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`).

## Index

| # | experiment | question | status | output |
|---|---|---|---|---|
| E1 | Model zoo, shared init | Do the models train and generalise? | done | `results/zoo/`, `results/zoo_gpu/` |
| E2 | Main experiment, shared init | Does a learned regressor beat copying the source? | done | `results/results.md`, `results_gpu/results.md` |
| E3 | Residual shrinkage | Is any part of the predicted residual useful? | done | `results/shrinkage.md` |
| E4 | Independent init (control) | How much does shared init matter? | done | `results_remote/results_indep/results.md` |
| E5 | Hidden-unit alignment (H3) | Does permutation alignment change the conclusions? | done | `results_remote/results_aligned/`, `results_remote/results_indep_aligned/` |
| E6 | Per-unit regressor | Does a shared per-unit network help? | done (10 pairs) | `results_remote/unit_regressor_pairs/` |
| E7 | Variants: functional loss (1), size conditioning (3), and both | Which change helps most? | done | `results_remote/variants/` |
| E8 | Learning curve over seeds (H4) | Does the gap shrink with more seeds? | done | `results_remote/learning_curve/learning_curve.md` |
| E9 | Cost-matched baselines: fine-tune the source | Is the regressor better than simply fine-tuning? | done | `results_remote/controls_mnist/finetune_baselines.md`, `results_remote/cifar10/controls/` |
| E10 | Teacher ablation | Does the functional-loss gain depend on seed-specific information? | done | `results_remote/controls_mnist/*teacher*.md`, `results_remote/cifar10/controls/functional_other_teacher.md` |
| E11 | Sweep with clean seed splits, and a tuned fine-tuning baseline | Does tuning beat identity, and beat fine-tuning? | done | `results_remote/controls_mnist/sweep.md`, `tuned_baseline.md`, `results_remote/cifar10/controls/` |
| E12 | Warm start (H6) | Is the prediction a better place to continue training from? | done (MNIST, CIFAR-10) | `results_remote/controls_mnist/h6.md`, `results_remote/cifar10/controls/h6.md` |
| E13 | CIFAR-10 replication | Do the findings hold on a second dataset? | done | `results_remote/cifar10/` |
| E14 | Diagnostics: true path, order noise, data budget | Is predicting the large-data weights possible at all? | done | `results_remote/diagnostics/{mnist,cifar10}/{interp,noise,databudget}.md` |
| E15 | Warm start with controls | Does the prediction beat a brief fine-tune and a mean-shift start? | done | `results_remote/diagnostics/{mnist,cifar10}/h6_tuned_control.md` |
| E16 | History along the size axis | Does a model's history help forecast a larger model? | done | `results_remote/diagnostics/{mnist,cifar10}/trajectory.md` |
| E17 | Seed-specificity | Is a predicted change closer to its own seed's true change than to another's? | done | `results_remote/diagnostics/{mnist,cifar10}/specificity.md` |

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
- **Output:** `results/results.md`, `results_gpu/results.md` (GPU rerun, same
  conclusions within 0.2 points).

## E3. Residual shrinkage

- **Question:** does a scaled-down residual help?
- **Setup:** predict `source + λ · residual`, λ ∈ {0, 0.25, 0.5, 0.75, 1}, PCA +
  MLP regressor, 100 resamples.
- **Result:** accuracy falls monotonically in λ at every pair. No λ > 0 has an
  interval above zero. At λ = 0.25 cosine rises slightly at some pairs while
  accuracy falls.
- **Output:** `results/shrinkage.md`.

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
- **Output:** `results_remote/results_indep/results.md`.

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
- **Output:** `results_remote/results_aligned/`, `results_remote/results_indep_aligned/`.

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
- **Output:** `results_remote/unit_regressor_pairs/<src>_<tgt>/unit_regressor.md`.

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
- **Output:** `results_remote/variants/{base,functional,size,combined}.md`.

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
- **Output:** `results_remote/learning_curve/learning_curve.md`.

## Setup for E9–E13

- **Dataset switch:** `WS_DATASET=mnist` (default) or `cifar10`, read in
  `weight_space/config.py`. CIFAR-10 has 50k training images, so its sizes are
  10k–50k (dense grid 5k–50k) and the headline pair is **10k → 50k**. Inputs are
  3072-dimensional, standardised per channel with training statistics. The MLP is
  3072 → 64 → 10 (197,322 parameters). All other settings match MNIST.
- **CIFAR-10 preparation:** `weight_space.prepare_cifar10` verifies the archive's
  published MD5, reads only the expected files in memory, and parses them with a
  restricted unpickler. A bug found on the way: computing the standardisation
  statistics in float32 over 51M values per channel gave a wrong mean. They are now
  computed in float64, with a regression test.
- **Seed splits for tuning (E11):** configurations fit on seeds 0–29, chosen on
  validation seeds 30–39, and the chosen one refit on seeds 0–39 and scored once on
  seeds 40–49, which tuning never saw. Intervals over 10 seeds are wide.
- **Hardware:** the 2-GPU workstation, both GPUs, one chain per GPU, JAX preallocation off.

## E9. Cost-matched baselines: fine-tune the source

- **Question:** the functional loss shows the regressor teacher outputs on a few
  probe images. Does simply fine-tuning the source on the same images do better?
- **Setup:** fine-tune the source with Adam for 10, 50, 200 steps at lr 1e-4 and 1e-3
  on the first 512 training images, per seed, paired bootstrap over 50 seeds.
  `ft_labels` uses labels (legitimate). `ft_oracle_distill` matches the *true target
  model's* outputs and needs the target at test time, so it is a ceiling only.
  Settings were not tuned, and the best setting is reported next to the rest.
- **Result, gain vs the source itself (points):**

  | | MNIST 10k→60k | CIFAR-10 10k→50k |
  |---|---|---|
  | ft_labels, lr 1e-4, 10 steps | +0.11 [+0.07, +0.15] | **+0.90 [+0.73, +1.06]** |
  | ft_labels, lr 1e-4, 200 steps | −0.42 [−0.49, −0.35] | −1.47 [−1.67, −1.27] |
  | ft_labels, lr 1e-3, 50 steps | −1.58 [−1.67, −1.47] | −4.87 [−5.11, −4.64] |
  | ft_oracle_distill, lr 1e-4, 10 steps | +0.15 [+0.11, +0.19] | +0.61 [+0.41, +0.82] |
  | functional regressor (E7, λ=1, 512 probes) | −1.46 [−1.75, −1.18] | −0.13 [−0.31, +0.05] |

- **Conclusion:** a few small-learning-rate steps on a handful of labelled images
  gains or breaks even, and at a larger rate it hurts. The untuned regressor from E7
  is worse than the best simple baseline on both datasets.

## E10. Teacher ablation

- **Question:** the functional loss uses the true target model as teacher. Does the
  gain depend on that teacher being the *same seed's* target?
- **Setup:** same as the functional arm, but each training seed's teacher is another
  *training* seed's target model (`--teacher-shift 1`). Weight targets unchanged.
  100 resamples.
- **Result, accuracy gain vs identity (points):**

  | | same-seed teacher | other-seed teacher |
  |---|---|---|
  | MNIST, λ=1, 512 probes (E7 setting) | −1.46 [−1.75, −1.18] | −1.47 [−1.80, −1.19] |
  | MNIST, tuned (λ=10, 2048 probes, code 16) | +0.30 [+0.14, +0.45] | +0.29 [+0.14, +0.44] |
  | CIFAR-10, λ=1, 512 probes | −0.13 [−0.31, +0.05] | −0.09 [−0.31, +0.10] |

  The tuned MNIST rows are an out-of-bag bootstrap over all 50 seeds, and the
  configuration was chosen on seeds 0–39, so they are slightly optimistic. The
  comparison between the two columns is unaffected.
- **Conclusion:** the *accuracy gain* is the same with a teacher that has nothing to do
  with the seed, so what the teacher contributes is generic. (An earlier version of this
  note said the whole predictor is generic. E17 shows that is wrong: its weight change is
  strongly seed-specific, and that comes from the weight loss, not from the teacher.)

## E11. Sweep with clean seed splits, and a tuned fine-tuning baseline

- **Question:** does tuning make the regressor beat identity, and beat fine-tuning
  given the same data and the same tuning protocol?
- **Sweep:** λ ∈ {0.1, 0.3, 1, 3, 10}, probe images ∈ {64, 512, 2048}, regressor
  steps ∈ {1000, 3000}, code size ∈ {8, 16}, plus λ = 0 (weight loss only).
- **Tuned baseline:** fine-tune the source on the same 2048 labelled probe images;
  lr ∈ {3e-5, 1e-4, 3e-4, 1e-3} and up to 50 steps, chosen on the same validation seeds.
- **Result, gain vs identity on held-out seeds 40–49 (points):**

  | | MNIST 10k→60k | CIFAR-10 10k→50k |
  |---|---|---|
  | selected functional regressor | **+0.30 [+0.12, +0.48]** | +0.50 [+0.26, +0.76] |
  | selected weight-only regressor | −1.46 [−2.14, −0.89] | −1.28 [−1.64, −0.92] |
  | tuned fine-tune baseline | +0.21 [+0.11, +0.32] | **+1.92 [+1.60, +2.25]** |

  Selected functional configurations: MNIST λ=10, 2048 probes, 1000 steps, code 16;
  CIFAR-10 λ=3, 2048 probes, 1000 steps, code 16. Selected fine-tune setting on both:
  lr 1e-4, 50 steps.
- **Code size matters for weight-only regression:** on MNIST validation seeds, code 8
  gives about −4.2 and code 16 about −1.3. On CIFAR-10 the order reverses (code 8
  better).
- **Conclusion:** tuned, the regressor beats identity by a small margin on both
  datasets. On MNIST it is statistically comparable to simple fine-tuning (+0.30 vs
  +0.21, overlapping intervals over only 10 seeds). On CIFAR-10 fine-tuning is clearly
  better (+1.92 vs +0.50). The ceiling is 4.2 points (MNIST) and 7.0 points (CIFAR-10).

## E12. Warm start (H6)

- **Question:** even where a prediction is not more accurate than its source, is it a
  better place to continue training from?
- **Setup:** 5-fold cross-validation over seeds (each seed predicted by a regressor
  that never saw it; E7 functional setting). Fine-tune scratch, source, predicted, and
  the true target on the full labelled pool: Adam, lr 1e-3, batch 128, up to 2400 steps,
  with a shared batch sequence per seed. Goal: within 0.5 points of the seed's true
  target accuracy, measured on the test set as a progress criterion.
- **Result:**

  | | MNIST 10k→60k | CIFAR-10 10k→50k |
  |---|---|---|
  | median steps to goal: scratch / source / predicted | 1850 / 1350 / **1075** | 1675 / 1450 / 1375 |
  | fraction reaching the goal (same order) | 100 / 100 / 100% | 84 / 90 / 92% |
  | predicted minus source (steps) | **−271 [−309, −235]** | −41 [−91, +10] |
  | predicted minus scratch (steps) | −751 [−791, −713] | −295 [−382, −208] |

  Starting accuracy of the prediction on MNIST is 90.9% against 92.3% for the source,
  but it overtakes the source within 50 steps (93.1% vs 92.6%).
- **Caveat:** E10 shows the regressor learns a generic improvement, so the warm-start
  gain may reflect that and not target-specific information. The missing control is a
  warm start from the source after a brief fine-tune on the probe images (E9/E11),
  which would test whether the regressor adds anything beyond that.
- **Conclusion:** on MNIST the prediction is a faster warm start than the source and
  than scratch. On CIFAR-10 it is faster than scratch and indistinguishable from the
  source.

## E13. CIFAR-10 replication

- **Zoo:** 50 seeds, shared init, mean test accuracy 42.0%, 44.8%, 46.8%, 48.0%, 49.0%
  at 10k–50k. Random init gives 10.1% ± 1.5%.
- **Main experiment (all 10 pairs):** at 10k → 50k, accuracy gain vs identity (points):
  mean shift −2.47 [−2.88, −2.05], ridge −2.56 [−2.94, −2.15], flat regressor −2.98
  [−3.75, −2.40]. Same ordering as MNIST. Cross-seed floor accuracy is 42–49%.
- **Variants (10k → 50k, accuracy gain vs identity, points):**

  | arm | gain [95% CI] |
  |---|---|
  | base (weight loss only) | −1.26 [−1.64, −0.85] |
  | functional loss (λ=1, 512 probes) | −0.13 [−0.31, +0.05] |
  | size conditioning | −1.22 [−1.44, −0.98] |
  | combined | −0.38 [−0.51, −0.25] |

  Unlike MNIST, combining the two does not match the functional arm alone: the combined
  arm is worse (−0.38 vs −0.13).
- **Conclusion:** the qualitative picture carries over. Copying beats learned baselines,
  and the functional loss helps most. The regressor adds less than simple fine-tuning.
- **Output:** `results_remote/cifar10/{main,variants,controls}/`.

## Summary after E9–E13

- The functional loss is the best change, and tuning lifts the regressor slightly above
  identity (+0.30 MNIST, +0.50 CIFAR-10).
- The accuracy gain does not depend on whose model is the teacher: another seed's gives
  the same result (E10). The predicted weight change itself is seed-specific (E17), and
  that comes from the weight loss.
- Plain fine-tuning of the source on the same few images gives similar (MNIST) or clearly
  larger (CIFAR-10) gains (E9, E11). So these results do not support a claim that the
  regressor predicts large-data weights in a way fine-tuning does not.
- The warm-start result (E12) on MNIST is the most favourable one for the regressor, and
  needs the control described there before it is relied on.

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
- **Setup:** `weight_space.trajectory`. The input of each hidden unit is the latest model's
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
- **Setup:** `weight_space.specificity_experiment`. 5-fold cross-validation over the 50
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

## Summary after E14–E17

- Predicting the large-data weights from weights alone is limited by missing information:
  the source holds nothing about the extra data (E14), the history along the size axis
  does not supply it (E16), and giving fine-tuning that data closes a quarter to a half of
  the gap.
- The true direction is benign (E14), so the difficulty is direction, not step size.
- The most favourable result for the regressor is the MNIST warm start (E15), which
  survives the brief fine-tune and mean-shift controls but not on CIFAR-10.
- The regressors are seed-specific in weight space but barely in behaviour; fine-tuning, which
  sees the data, is the reverse (E17).
- Open: a predictor given a summary of the new data, a contrastive term on the *change in
  outputs* (which has headroom: 0.01–0.10 for the regressors against 0.09–0.27 for
  fine-tuning), and the other-seed-teacher warm start.

## Method changes that affect comparability

- **Covariance PCA** (E7 onward): PCA is computed from the covariance matrix
  rather than an SVD of all rows. It gives the same subspace and runs about six
  times faster. The base arm reproduces the SVD result (−4.46 against −4.55, within
  the intervals). Earlier experiments (E1–E6) used the SVD.
- **Residual targets** throughout: the regressor predicts `target − source`.
  Earlier experiments used the same choice.
