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
| E18 | Continuation targets | Is the target definition (independent retrain vs continuation) part of the gap? | done (MNIST) | `results/continuation/continuation.md` |
| E19 | Tests of the gradient-field hypothesis | Why does the continuation regime work? | done (MNIST, CIFAR-10, Fashion-MNIST transfer) | `results_remote/continuation_tests/` |
| E20 | NiNo-style periodic jumps | Does a learned jump save real Adam steps? | done (MNIST, CIFAR-10) | `results_remote/nino_style/` |
| E21 | CWUP: predictor conditioned on a summary of the new data | Does information about the new data let the predictor learn the update? | done (4 settings) | `results_remote/cwup/` |
| E22 | CWUP controls: shuffled statistics, 200 seeds, contrastive variants | Is the information real, and was the harm overfitting? | done | `results_remote/cwup_followup/` |
| E23 | Held-out tuning of CWUP and fine-tuning (CIFAR-10) | Does fair tuning change the verdict against fine-tuning? | done | `results_remote/cwup_tuning/` |
| E24 | Labelled budget sweep, 512 to 8192 images (CIFAR-10) | Where do CWUP and fine-tuning cross? | done | `results_remote/cwup_tuning/budget/` |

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
- **CIFAR-10 preparation:** `weight_space.core.prepare_cifar10` verifies the archive's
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

## E18. Continuation targets

- **Question:** the positive results in the literature (NiNo, G.pt) predict a later point of
  the *same run*, not an independent retrain at a larger size as we do. Is the target
  definition part of the gap? This changes only the target.
- **Setup:** `weight_space.experiments.continuation`, MNIST, run locally on CPU. Target = the
  10k source *continued* for k steps on the full labelled pool (Adam, fresh optimiser, lr
  1e-3, batch 128), k ∈ {25, 50, 100, 200, 400, 800}. Two continuations differ only in batch
  order (A is the target, B a rerun). 5-fold cross-validation over the 50 seeds. Predictors:
  mean shift; the per-unit regressor with weight loss only; the per-unit regressor with the
  functional loss (λ=10, 2048 probes, teacher = the continued model; code 16, 1000 steps);
  and B itself as an oracle. Scored against copying, intervals from a bootstrap over seeds.
- **Result, accuracy gain over copying in points [95% CI] (γ = what the continuation gains):**

  | k | γ | order-noise share ρ | mean shift | weight only | functional | fraction of γ closed (functional) |
  |---|---|---|---|---|---|---|
  | 25 | +0.12 | 0.72 | +0.02 [−0.00, +0.03] | +0.10 [+0.07, +0.12] | +0.06 [+0.03, +0.09] | 48% |
  | 50 | +0.29 | 0.59 | +0.01 [−0.01, +0.04] | +0.13 [+0.11, +0.16] | +0.12 [+0.09, +0.15] | 41% |
  | 100 | +0.64 | 0.46 | −0.04 [−0.07, −0.00] | +0.24 [+0.19, +0.28] | +0.33 [+0.30, +0.35] | 51% |
  | 200 | +1.11 | 0.34 | −0.28 [−0.34, −0.22] | +0.37 [+0.32, +0.43] | +0.49 [+0.45, +0.53] | 44% |
  | 400 | +1.86 | 0.24 | −1.02 [−1.14, −0.90] | +0.48 [+0.41, +0.55] | +0.69 [+0.64, +0.73] | 37% |
  | 800 | +2.84 | 0.17 | −2.51 [−2.71, −2.31] | +0.06 [−0.09, +0.21] | +0.72 [+0.65, +0.78] | 25% |

  For comparison, with the independent-retrain target (E11) the tuned functional regressor
  closed 7% of the gap and the weight-only regressor lost 1.5 points.
- **Weight space.** Weight error relative to copying (weight only / functional): 0.87 / 0.88
  at k=25, 0.68 / 0.69 at 100, 0.60 / 0.61 at 200, 0.53 / 0.58 at 800. Cosine of the predicted
  with the true change: 0.37 at k=25, 0.56–0.57 at 100, 0.65–0.69 at 800. A predictor that
  knew everything except the batch order could reduce the error to at best ρ. The regressors
  reach 44–61% of the reducible part (1 − ρ) at every horizon.
- **Worth in training steps.** Matching the predicted gain to the true continuation's gain-vs-steps
  curve, the functional prediction is worth about 12, 24, 55, 79, 110 and 117 steps of real
  training at k = 25, 50, 100, 200, 400 and 800. The weight-only prediction is worth 20, 27,
  42, 62, 78 and 13. The value stops growing at about 110 steps however far ahead it jumps.
- **Reading of the oracle B.** B reaches γ in accuracy by construction. It is **not** a ceiling
  for weight error: at short horizons its MSE relative to copying is above 1 (1.44 at k=25),
  because two single runs differ by their batch-order noise, and the regressors, which predict
  the conditional mean, beat it (0.87).
- **Conclusion (MNIST only; E19 shows CIFAR-10 is different):** the target definition is a large
  part of the gap. With a continuation target a weights-only predictor beats copying at every
  horizon with the functional loss, and at every horizon up to 400 steps with the weight loss
  alone, and it closes 25–51% of the gain.
  Mean shift is still negative from k=100 onward. The order-noise share at k=800 (0.17) is
  about the same as for the independent retrain on MNIST (0.18), so noise does not explain the
  difference.
- **Hypothesis, not tested (inference):** for a fixed dataset, a continuation step is largely a
  function of the current weights (the population gradient), which a regressor can learn across
  seeds, whereas the endpoint of an independent retrain is not a local function of the source.
  A test: compare the predicted change with the negative gradient of the loss on the full
  training set at the source, and train on one dataset and test on another.
- **Caveats:** MNIST only, one source size, run on CPU. The regressors are fitted per horizon.
  The gains are small in absolute terms (at most 0.72 points). The teacher-ablation and
  seed-specificity checks of E10 and E17 have not been repeated in this regime.

## E19. Tests of the gradient-field hypothesis

- **Question:** why does the continuation regime work (E18)? The hypothesis, untested until
  now: a continuation step is mostly a function of the current weights, namely the population
  gradient, which a regressor can learn across seeds *for a fixed task*. Three consequences
  were tested.
- **Setup:** `weight_space.experiments.gradient_field` (MNIST on GPU 0 with λ=10; CIFAR-10 on GPU 1 with
  λ=3) and `weight_space.experiments.transfer`. Horizons k = 100 and 400 for the first, 100, 200 and
  400 for the transfer. 5-fold cross-validation over 50 seeds, same regressor settings as
  E18 (2048 probes, code 16, 1000 steps), target = the source continued for k steps. The
  gradient is an analysis quantity only; no predictor uses it. Fashion-MNIST: a new 10k zoo with
  seeds 1000–1049 (mean accuracy 82.35%), so its initialisations and subsets are unrelated to
  MNIST's. 13 new unit tests cover the parser, the gradient helper and the transfer path.

**1. Gradient alignment.** Cosine of the change with the negative full-data loss gradient at the
source, and with its sign (Adam steps are closer to the sign):

| | | k | true change | mean shift | weight only | functional |
|---|---|---|---|---|---|---|
| MNIST | cos(−grad) | 100 / 400 | 0.107 / 0.100 | 0.009 / 0.011 | 0.058 / 0.067 | 0.059 / 0.065 |
| MNIST | cos(sign) | 100 / 400 | 0.339 / 0.390 | 0.024 / 0.034 | 0.331 / 0.363 | 0.330 / 0.359 |
| CIFAR-10 | cos(−grad) | 100 / 400 | 0.121 / 0.097 | 0.004 / 0.007 | 0.019 / 0.026 | 0.029 / 0.028 |
| CIFAR-10 | cos(sign) | 100 / 400 | 0.125 / 0.098 | 0.004 / 0.006 | 0.021 / 0.021 | 0.029 / 0.022 |

On MNIST the predicted change aligns with the sign of the gradient about as much as the true
change does (0.33–0.36 against 0.34–0.39). On CIFAR-10 it captures about a fifth to a quarter of
the true alignment.

**2. Transfer MNIST → Fashion-MNIST** (scored on Fashion-MNIST, accuracy gain over copying in
points; γ is what the continuation gains there):

| k | γ | MNIST-trained, weight only | MNIST-trained, functional | MNIST mean shift | in-task weight only | in-task functional | in-task mean shift |
|---|---|---|---|---|---|---|---|
| 100 | +0.49 | −0.74 [−0.96, −0.53] | −0.68 [−0.84, −0.52] | −0.20 [−0.32, −0.09] | +0.16 [+0.06, +0.27] | −0.17 [−0.32, −0.02] | −0.16 [−0.24, −0.08] |
| 200 | +0.88 | −1.63 [−1.93, −1.36] | −1.37 [−1.61, −1.14] | −0.73 [−0.96, −0.49] | +0.46 [+0.35, +0.57] | +0.15 [−0.02, +0.30] | −0.69 [−0.86, −0.54] |
| 400 | +1.66 | −7.92 [−8.80, −7.04] | −9.23 [−9.86, −8.60] | −2.53 [−2.99, −2.08] | +0.54 [+0.41, +0.68] | +0.44 [+0.28, +0.58] | −2.65 [−2.99, −2.31] |

Weight error relative to copying is 1.06–1.11 for the transferred regressors (worse than copying)
and 0.54–0.76 in-task. Cosine with the true change is 0.10–0.11 transferred and 0.50–0.68
in-task. The transferred rule does not just fail to help; it damages the networks, increasingly
with the horizon.

**3. E10 and E17 repeated in this regime.**

| | teacher ablation, true minus other-seed (points) | residual gap, functional | logit-change gap: functional / mean shift |
|---|---|---|---|
| MNIST k=100 | −0.001 [−0.018, +0.015] | +0.539 | +0.060 / +0.031 |
| MNIST k=400 | +0.038 [+0.015, +0.061] | +0.625 | +0.044 / +0.029 |
| CIFAR-10 k=100 | +0.079 [−0.050, +0.208] | +0.049 | +0.086 / +0.041 |
| CIFAR-10 k=400 | +0.030 [−0.024, +0.087] | +0.275 | +0.122 / +0.055 |

**CIFAR-10 accuracy gains** (the true continuation gains +0.62 at k=100 and +3.14 at k=400):
at k=100 every predictor loses to copying (mean shift −0.32, weight only −0.45, functional
−0.84 [−0.98, −0.69], other-seed teacher −0.92). At k=400 only the functional loss wins
(+0.68 [+0.57, +0.79], 22% of the gain); weight only is +0.01 [−0.13, +0.15].

- **Conclusions.**
  - **The hypothesis is supported on MNIST.** The predicted change aligns with the sign of the
    gradient as strongly as the true change does, in-task regressors work, and the rule does not
    transfer to another task, where it does harm. This is a learned, task-specific update rule.
  - **It is much weaker on CIFAR-10.** The alignment is a fifth to a quarter of the true change's,
    short horizons fail, and only the functional loss at 400 steps gains (22% of the gap).
    E18's "works at every horizon" holds for MNIST, not for CIFAR-10.
  - **Fashion-MNIST in-task** behaves like MNIST at the longer horizons, but the functional loss
    is worse than weight loss alone at 100 and 200 steps there.
  - **The teacher still contributes almost nothing.** It is indistinguishable from another seed's
    at three of four points, and +0.04 points at MNIST k=400 (about 5% of the gain). The weight loss
    supplies the seed-specificity (residual gap 0.54–0.63 on MNIST).
  - **Behavioural specificity is again small.** The logit-change gap exceeds mean shift's by about
    0.01–0.03 on MNIST and 0.04–0.07 on CIFAR-10.
- **Caveats:** one source size; hyperparameters were tuned for the independent retrain, not
  for continuation (λ and code size not re-tuned); the gradient alignment is a necessary,
  not a sufficient, sign that a gradient-field rule is learned; only one transfer pair, with one
  shared architecture. The Fashion-MNIST transfer used seeds 1000–1049 so initialisations differ,
  but the architecture and input size match.

## E20. NiNo-style periodic jumps

- **Question:** NiNo (Knyazev et al., ICLR 2025) reports up to 50% fewer Adam steps by letting a
  learned nowcaster jump the parameters ahead every few steps. Does the same protocol, run with
  *our* predictors, save real steps? **This is NiNo's protocol and not NiNo's model**: we did not
  run their released code or weights.
- **Setup:** `weight_space.experiments.nino_style`, `weight_space.training.trajectory_training`. Start from
  each seed's 10k source; Adam (lr 1e-3, batch 128, fresh state) on the full pool. Every
  `period` = 100 real steps a jump moves the weights k ∈ {100, 200} virtual steps ahead at no cost.
  The optimiser state is kept across segments and jumps. Goal: within 0.5 points of the accuracy of
  the seed's large-data model (measured on the test set as progress, not as model selection).
  Baseline = plain Adam with the same batch sequence. 5-fold cross-validation over 50 seeds: the
  predictors are fitted on the training seeds' no-jump trajectories (pairs (t, t+k), virtual time t as an
  input) and applied only to held-out seeds. Predictors: the per-unit regressor with weight loss
  only and with the functional loss (MNIST λ=10, CIFAR-10 λ=3; 2048 probes, code 16, 1000 steps), plus
  two reference jumps in the same loop: `mean_shift` (the average change at time t) and `velocity`
  (extrapolate the last segment's movement with a coefficient fitted per t, the usual nowcasting baseline).
  Virtual-time grid 2400 (MNIST) and 3000 (CIFAR-10); at most 1800 and 2400 real steps.
- **Result, real Adam steps to the goal (median, and the paired difference from plain Adam with
  95% CI; negative = fewer):**

  MNIST (plain Adam: 1400 steps, 100% reach the goal)

  | k | method | median | steps vs Adam | speed-up |
  |---|---|---|---|---|
  | 100 | mean shift | 1300 | −50 [−78, −24] | 1.08x |
  | 100 | velocity | 1200 | −172 [−208, −138] | 1.17x |
  | 100 | weight only | 1200 | −162 [−192, −134] | 1.17x |
  | 100 | functional | 1200 | −160 [−190, −130] | 1.17x |
  | 200 | mean shift | 1300 | −56 [−84, −30] | 1.08x |
  | 200 | velocity | 1200 | −230 [−270, −192] | 1.17x |
  | 200 | weight only | 1100 | −260 [−300, −222] | 1.27x |
  | 200 | functional | 1200 | −256 [−294, −218] | 1.17x |

  CIFAR-10 (plain Adam: 1550 steps; 84–98% reach the goal within the cap)

  | k | method | median | steps vs Adam | speed-up |
  |---|---|---|---|---|
  | 100 | mean shift | 1400 | −121 [−194, −50] | 1.11x |
  | 100 | velocity | 1300 | −137 [−216, −60] | 1.19x |
  | 100 | weight only | 1600 | +52 [−24, +132] | 0.97x |
  | 100 | functional | 1500 | +15 [−50, +84] | 1.03x |
  | 200 | mean shift | 1400 | −101 [−170, −34] | 1.11x |
  | 200 | velocity | 1600 | −9 [−104, +84] | 0.97x |
  | 200 | weight only | 1550 | +13 [−46, +76] | 1.00x |
  | 200 | functional | 1500 | +20 [−78, +122] | 1.03x |

  Accuracy gain over plain Adam at the same real-step budget is small: at most +0.39 points on MNIST
  (k=200, around 600–900 steps), and on CIFAR-10 at most +0.17 for the learned predictors and +0.62
  for velocity extrapolation (k=200, 900 steps). It shrinks again at larger budgets.
- **Conclusions:**
  - **A modest saving on MNIST.** The learned predictors save 11–19% of the real steps (about 160 at
    k=100, about 260 at k=200). That is far from NiNo's "up to 50%", and it is on a task the predictor was
    trained on. Each jump claims 100 or 200 virtual steps but delivers roughly 13–24 steps of real progress
    (160–260 steps saved over about 11–12 jumps).
  - **No saving on CIFAR-10** from the learned predictors (all intervals include zero), while the
    simple jumps, mean shift and velocity, save about 6–9% (velocity only at k=100).
  - **A trivial baseline is close behind on MNIST.** Velocity extrapolation saves 172 and 230 steps against
    the learned predictors' 160 and 260. The two were not compared directly (paired between methods); the
    intervals overlap, so we cannot say the learned predictor is better than velocity extrapolation.
- **Caveats:** (i) our predictor sees the current weights and virtual time but not a history, whereas
  NiNo uses several past checkpoints and a graph network, and is trained across tasks; (ii) one task per
  predictor, 40 training seeds; (iii) the optimiser state is stale after a jump, as in NiNo, and was not
  tuned; (iv) the unit is 100 real steps, so medians are coarse (use the paired differences); (v) the goal
  is checked on the test set; (vi) hyperparameters were those tuned for the independent retrain.

## E21. CWUP: a predictor conditioned on a summary of the new data

- **Question:** the weights-only predictor cannot know what the extra data will do (Proposition 1).
  If it also receives a summary of a small sample of that data, can it learn the direction and size
  of the update? The seven internal experiments of the CWUP proposal, in order.
- **Setup:** `weight_space.predictors.cwup`, `new_data`, `cwup_experiment`. The Conditional Weight Update
  Predictor is the per-unit, permutation-equivariant predictor of E7/E11 with one addition: each
  unit's input also carries features of the new data (per-unit features, and global ones tiled over
  the units). The head starts at zero, so an untrained CWUP copies the source. Information levels:
  Z0 none (the weights-only control); Z1 general statistics of the sample (class distribution, input
  mean and spread, the source's hidden-unit activations, mean logits, entropy, loss and accuracy);
  Z2 gradient statistics (mean gradient per unit projected onto the update basis, its norm, variance
  and agreement across 8 minibatches, per-layer norms and variances); Z3 Z2 plus structured
  statistics (outgoing and bias gradients, alignment with the unit's own weights, class-conditional
  gradient norms, top eigenvalue of the gradient covariance). Losses: weight (λw=1), functional
  (λf only), combined (λw=1, λf=10 MNIST / 3 CIFAR-10), and combined plus a contrastive term
  (InfoNCE on the change in the network's outputs, negatives from other seeds at the same size pair,
  μ=1, τ=0.1). 5-fold cross-validation over 50 seeds.
- **Budget matching (the proposal's experimental caution):** every level uses the same labelled
  sample of 2048 images per seed, drawn from images outside the seed's own small training set and
  outside the probe images; the fine-tuning baseline trains on that same sample, with its learning rate
  and number of steps chosen to favour it. The functional and contrastive losses use probe images
  disjoint from every sample. 14 unit tests cover the sampling rules, the statistics, the levels'
  dimensions, the untrained copy, equivariance, and training with each loss.
- **Four settings:** MNIST and CIFAR-10, each as an independent retrain and as a continuation.
- **Result, combined loss (accuracy gain over copying in points [95% CI]; the paired difference from
  Z0 with the same loss in parentheses):**

  | | MNIST retrain (γ=+4.17) | MNIST continuation k=200 (γ=+1.10) | CIFAR-10 retrain (γ=+7.01) | CIFAR-10 continuation k=400 (γ=+3.12) |
  |---|---|---|---|---|
  | fine-tune, same 2048 images | +0.26 [+0.21, +0.32] | +0.26 | **+1.69** [+1.50, +1.88] | **+1.69** |
  | Z0 (weights only) | +0.37 [+0.29, +0.45] | +0.50 [+0.46, +0.54] | +0.29 [+0.19, +0.39] | +0.64 [+0.54, +0.74] |
  | Z1 general statistics | −0.24 (−0.61 [−0.82, −0.40]) | +0.25 (−0.26 [−0.41, −0.14]) | −0.63 (−0.92 [−1.08, −0.76]) | −0.08 (−0.72 [−0.90, −0.55]) |
  | Z2 gradient statistics | +0.08 (−0.29 [−0.46, −0.14]) | **+0.56** (+0.06 [+0.01, +0.11]) | +0.68 (+0.38 [+0.23, +0.53]) | **+1.18** (+0.54 [+0.40, +0.68]) |
  | Z3 structured | −0.06 (−0.42 [−0.56, −0.30]) | +0.53 (+0.03 [−0.03, +0.09]) | +0.52 (+0.23 [+0.08, +0.39]) | +1.04 (+0.40 [+0.26, +0.55]) |

  Z2 combined against fine-tuning on the same sample: −0.18 [−0.37, −0.01] (MNIST retrain),
  **+0.30 [+0.24, +0.36]** (MNIST continuation), −1.01 [−1.15, −0.88] (CIFAR-10 retrain),
  −0.51 [−0.67, −0.34] (CIFAR-10 continuation). The weight-only and functional-only columns are in
  `results_remote/cwup/*/*.md`.
- **Findings, in the proposal's order:**
  1. **Z1 (general statistics) never helps.** It is worse than Z0 under every loss in all four settings
     (for example −0.61 to −0.92 points for the combined loss on both retrains).
  2. **Z2 (gradient statistics) helps in three of four settings**, by +0.06 (MNIST continuation), +0.38
     (CIFAR-10 retrain) and +0.54 (CIFAR-10 continuation) points over Z0, and hurts in the MNIST retrain
     (−0.29). On CIFAR-10 continuation it nearly doubles the gain (+0.64 → +1.18).
  3. **Z3 (structured) adds nothing over Z2.** It is equal or slightly lower in all four.
  4. **Loss.** Weight loss alone is the worst in three of four settings (on MNIST continuation it
     beats the functional loss alone), and with Z1–Z3 it is worse still on the retrains (−2.1 to −3.6
     points). The combined loss is the best at both Z0 and Z2 in all four settings. The conclusion of
     E7 holds with information.
  5. **Against fine-tuning on the same budget, CWUP wins in one setting of four** (MNIST continuation,
     +0.30 over fine-tuning) and loses clearly on CIFAR-10 (−0.51 and −1.01), where fine-tuning gains +1.69.
  6. **The contrastive term collapsed.** At μ=1, τ=0.1 the predicted change shrank to almost nothing in all
     four settings (gain −0.00 to +0.21, cosine with the true change 0.02–0.16, against 0.4–0.6 on MNIST and
     0.2–0.3 on CIFAR-10 without it), so it is not a fair test of the idea. It did raise behavioural
     specificity on MNIST continuation (Z2: logit gap +0.17 against +0.12 without it), with no accuracy gain.
- **Behavioural specificity** (logit-change gap) roughly doubles with Z2 and Z3 on both retrains and on MNIST
  continuation (for example +0.17 against +0.10 on CIFAR-10 retrain), even where accuracy falls.
- **Reading:** the premise holds only partly. Gradient statistics carry usable information about the new
  data, but not enough to beat simply fine-tuning on the same labelled sample on CIFAR-10, and general
  statistics hurt. Fine-tuning costs the same order as computing the statistics (tens of gradient steps
  on the sample against eight minibatch gradients), so there is no clear compute advantage either.
- **Caveats and untested explanations:**
  - 40 training seeds against 12 to 60 extra features per unit. We suspected overfitting. **Tested in E22:**
    with 200 seeds the harm disappears, and shuffled statistics show the gradient statistics do carry
    information.
  - No hyperparameters were tuned for CWUP (code size, hidden width, steps, weight decay, feature scaling).
  - The fine-tuning baseline's settings were picked on the seeds it is scored on, which favours it.
  - The contrastive term was run once with an untuned weight. **Followed up in E22** with a repaired form,
    a warm-up and smaller weights; it still does not help accuracy.
  - The sample is 2048 labelled images, about 4–5% of the new data in the retrains.

## E22. CWUP controls: shuffled statistics, 200 seeds, contrastive variants

Three follow-ups to E21, each testing an explanation or a repair. Same setup as E21 (labelled sample of
2048 new images per seed, combined loss unless stated, 5-fold cross-validation, the same fine-tuning
baseline); results in `results_remote/cwup_followup/`.

**1. Shuffled statistics.** Each seed receives another seed's statistics (a cyclic shift, so no seed keeps
its own). If a gain survives, it did not come from the information. Gain over copying in points; the
information effect is real minus shuffled, with a 95% CI from the paired per-seed difference; the feature
cost is shuffled minus Z0.

| | level | real | shuffled | information effect | feature cost |
|---|---|---|---|---|---|
| MNIST retrain (Z0 +0.37) | Z1 / Z2 / Z3 | −0.24 / +0.08 / −0.06 | −0.47 / −0.07 / −0.42 | +0.23 (n.s.) / +0.15 (n.s.) / **+0.36** [+0.15, +0.60] | −0.84 / −0.44 / −0.79 |
| MNIST continuation (Z0 +0.50) | Z1 / Z2 / Z3 | +0.25 / +0.56 / +0.53 | +0.18 / +0.37 / +0.34 | +0.07 (n.s.) / **+0.19** [+0.14, +0.24] / **+0.19** [+0.14, +0.25] | −0.32 / −0.13 / −0.16 |
| CIFAR-10 retrain (Z0 +0.29) | Z1 / Z2 / Z3 | −0.63 / +0.68 / +0.52 | −0.91 / −0.35 / −0.67 | +0.27 [+0.02, +0.53] / **+1.03** [+0.82, +1.24] / **+1.20** [+1.01, +1.39] | −1.20 / −0.64 / −0.96 |
| CIFAR-10 continuation (Z0 +0.64) | Z1 / Z2 / Z3 | −0.08 / +1.18 / +1.04 | −0.22 / +0.23 / +0.07 | +0.14 (n.s.) / **+0.95** [+0.78, +1.13] / **+0.97** [+0.82, +1.12] | −0.86 / −0.41 / −0.57 |

- **Gradient statistics (Z2, Z3) carry real information**: real beats shuffled by 0.19 to 1.20 points in
  three of four settings (MNIST retrain: Z3 only).
- **General statistics (Z1) carry almost none**: real is indistinguishable from shuffled in three of four.
- **Adding features costs**: shuffled statistics always land below Z0 (0.13 to 1.20 points).

**2. 200 seeds** (160 training seeds per fold instead of 40; the MNIST zoo of 200 seeds). Combined loss, gain
over copying [95% CI] and the paired difference from Z0:

| | 40 seeds | 200 seeds |
|---|---|---|
| retrain (γ=+4.14): Z0 | +0.37 | +0.43 [+0.40, +0.47] |
| Z1 | −0.24 | +0.48 (+0.05 [+0.01, +0.08]) |
| Z2 | +0.08 | **+0.53** [+0.49, +0.57] (+0.10 [+0.06, +0.14]) |
| Z3 | −0.06 | +0.51 (+0.07 [+0.04, +0.10]) |
| fine-tune, same sample | +0.26 | +0.22 [+0.20, +0.25]; Z2 minus fine-tune +0.31 [+0.26, +0.35] |
| continuation k=200 (γ=+1.08): Z0 | +0.50 | +0.50 [+0.49, +0.52] |
| Z1 | +0.25 | +0.54 (+0.04 [+0.02, +0.05]) |
| Z2 | +0.56 | **+0.64** [+0.61, +0.66] (+0.14 [+0.12, +0.16]) |
| Z3 | +0.53 | +0.63 (+0.13 [+0.11, +0.15]) |
| fine-tune, same sample | +0.26 | +0.22; Z2 minus fine-tune +0.42 [+0.40, +0.43] |

With the weight loss alone the harm also disappears (retrain: Z1 −1.59, Z2 −1.48 against Z0 −1.57, where
40 seeds gave −2.57, −2.14 against −1.68). **The harm from extra information at 40 seeds was overfitting.**
At 200 seeds every level is at or above Z0, Z2 is best, and CWUP beats the budget-matched fine-tuning by
+0.31 (retrain) and +0.42 (continuation) points. Z2 closes 13% of the retrain gap and 59% of the continuation
gain (0.64 of 1.08). The logit-change gap on continuation rises from +0.047 (Z0) to +0.142 (Z2).

**2b. 200 seeds on CIFAR-10** (200-seed zoo, sizes 10k and 50k; combined loss, λf=3; gain over copying
[95% CI], paired difference from Z0, paired difference from fine-tuning on the same 2048 images):

| | retrain (γ=+7.05) | continuation k=400 (γ=+3.26) |
|---|---|---|
| fine-tune, same sample | +1.71 [+1.61, +1.81] | +1.71 |
| Z0 | +0.58 [+0.53, +0.63] | +0.89 [+0.84, +0.93] |
| Z1 | +0.63 (+0.05) | +0.86 (−0.03) |
| Z2 | **+1.43** [+1.36, +1.50] (+0.85); vs fine-tune −0.28 [−0.35, −0.21] | **+1.58** [+1.52, +1.64] (+0.69); vs fine-tune −0.13 [−0.21, −0.05] |
| Z3 | +1.43 (+0.85); vs fine-tune −0.29 | +1.53 (+0.65); vs fine-tune −0.18 |

With 160 training seeds per fold, Z2 rises from +0.68 to +1.43 (retrain) and from +1.18 to +1.58 (continuation),
and the harm from Z1 disappears. The gap to fine-tuning shrinks from −1.01 to −0.28 and from −0.51 to −0.13
points but stays significantly negative: **on CIFAR-10, CWUP still does not beat fine-tuning on the same
labelled sample**, though it comes close. Whether more seeds (or tuning) would close the rest is untested.

**3. Contrastive variants.** The collapse of E21 came from the cosine form dividing by the norm of the
predicted change, whose gradient grows as that norm shrinks. New: a `dot` form (no division by the
predicted norm, scaled by the typical true change) and a linear warm-up over half of training, with
μ ∈ {0.1, 0.3}. Combined loss, gain in points:

| | no contrastive | dot 0.1 | dot 0.3 | cosine 0.1 | cosine 0.3 |
|---|---|---|---|---|---|
| MNIST retrain, Z0 / Z2 | +0.37 / +0.08 | +0.36 / −0.01 | +0.32 / −0.35 | −0.04 / +0.04 | +0.02 / +0.09 |
| MNIST continuation, Z0 / Z2 | +0.50 / +0.57 | +0.44 / +0.33 | +0.26 / −0.05 | +0.26 / +0.32 | +0.01 / +0.11 |
| CIFAR-10 retrain, Z0 / Z2 | +0.29 / +0.68 | +0.05 / +0.27 | −0.61 / −1.21 | +0.00 / +0.44 | −0.35 / −0.02 |
| CIFAR-10 continuation, Z0 / Z2 | +0.64 / +1.18 | +0.59 / +0.89 | +0.38 / −0.01 | +0.60 / +1.04 | +0.47 / +0.88 |

- **No variant improves accuracy** in any of the eight Z0/Z2 comparisons. The dot form at 0.1 is roughly
  neutral at Z0 (−0.01 to −0.06 on three of four) and costs 0.1 to 0.4 at Z2; at 0.3 it hurts clearly.
- **The dot form avoids the collapse**: the cosine of the predicted weight change with the true change stays
  at 0.5–0.6 on MNIST (0.02–0.09 in E21). The cosine form still shrinks the change on MNIST even with warm-up (cosine with the true change 0.14–0.33 at μ=0.3 and 0.1 on retrain, 0.19–0.31 at μ=0.3 on continuation, gain ≈0).
- **Behavioural specificity does rise** (for example MNIST continuation Z2, cosine 0.1: logit gap +0.185
  against +0.121) **without any accuracy gain**, so specificity is not what limits accuracy here.

**Conclusions.**
- Gradient statistics of a labelled sample are real, usable information about the new data (E22.1), and with
  enough training seeds a CWUP using them beats fine-tuning on the same sample on MNIST (E22.2).
- The harm seen in E21 was overfitting from too few training seeds, not a property of the information.
- The Saturn-style contrastive term does not help accuracy in any setting we tried.

**Caveats.**
- With 200 seeds CIFAR-10 still loses to fine-tuning (−0.28 retrain, −0.13 continuation points), so we do
  not know whether more seeds or tuning close the rest of that gap.
- No CWUP hyperparameters were tuned (code size, hidden width, steps, weight decay, feature scaling), and the
  fine-tuning baseline's settings were chosen on the seeds it is scored on, which favours it.
- The shuffle control tests information about a seed's own network and sample; because seeds have different
  initialisations, another seed's unit-level features also do not line up with this seed's units.
- The contrastive term was run at four settings with one temperature (0.1) and 40 training seeds per fold, so
  in-batch negatives number at most 39.

## E23. Held-out tuning of CWUP and of fine-tuning (CIFAR-10, 200 seeds)

- **Question:** E22 left CWUP 0.13–0.28 points behind fine-tuning on CIFAR-10, with CWUP untuned and
  fine-tuning tuned on its own scored seeds. Does fair tuning change the verdict?
- **Protocol** (`weight_space.experiments.cwup_tuning`; both methods get the same rules): 40 validation seeds and
  160 report seeds; test images split in half (A for selection, B for reporting). CWUP: 30 random
  configurations plus the default (code 8/16/32, hidden 32/64/128, steps 500/1000/2000, lr, weight decay,
  λf), fitted on the report seeds and scored on the validation seeds on half A; the winner is scored by
  5-fold cross-validation on the report seeds on half B. Fine-tuning: 4 learning rates and up to 200
  steps, chosen on the validation seeds on half A, scored on the report seeds on half B. No reported
  number depends on a seed or image used for selection. Combined loss, labelled sample of 2048 images.
- **Result** (gain over copying in points [95% CI]; difference from tuned fine-tuning in brackets):

  | | retrain (γ=+6.95) | continuation k=400 (γ=+3.13) |
  |---|---|---|
  | fine-tune, tuned on held-out | +1.62 [+1.49, +1.75] | +1.62 |
  | Z0 default / tuned | +0.42 / +0.48 | +0.82 / +1.12 |
  | Z2 default | +1.27 (−0.35 [−0.44, −0.26]) | +1.56 (−0.06 [−0.17, +0.04]) |
  | Z2 tuned | +1.26 (**−0.37** [−0.47, −0.27]) | **+1.72** [+1.58, +1.85] (+0.09 [−0.01, +0.19]) |

- **Reading:**
  - **Retrain:** tuning does nothing for Z2 (+1.27 default, +1.26 tuned) and CWUP still loses to
    fine-tuning by 0.37 points. The untuned CWUP was not the reason.
  - **Continuation:** tuning raises Z2 by +0.16 and Z0 by +0.30, and CWUP and fine-tuning are tied
    (+0.09, interval includes zero). So tuning removes the deficit here but does not give a win.
  - **Fine-tuning's old advantage was small:** its tuned gain on held-out seeds (+1.62) is below the
    earlier self-selected +1.71, by about the selection optimism one expects.
  - The information effect survives tuning: Z2 beats Z0 by +0.78 (retrain) and +0.60 (continuation)
    when both are tuned.
- **Caveats:**
  - Random search over 31 configurations of six settings, one search seed, one split. Tuned
    differences of 0.1–0.3 points are within what a different split or search could change.
  - The gains of the winning configurations on the validation seeds (+1.75, +2.04) exceed their
    report gains (+1.26, +1.72): selection on 40 seeds is optimistic, which is why the report seeds are separate.
  - Feature scaling, the statistics' own design and the contrastive term were not tuned.
  - One labelled budget (2048 images) and one dataset pair.

## E24. Labelled budget sweep: where CWUP and fine-tuning cross (CIFAR-10, 200 seeds)

- **Question:** E23 left CWUP level with fine-tuning on continuations and behind on retrains at 2048
  labelled images. How does the comparison change with the size of the labelled sample?
- **Setup:** the E23 protocol (held-out tuning of both methods on 40 validation seeds and test half A,
  scored on 160 other seeds and half B), Z2 with the combined loss, at 512, 1024, 4096 and 8192 images,
  with 12 random CWUP configurations plus the default per budget (E23's 2048 used 30). Results in
  `results_remote/cwup_tuning/budget/`.
- **Result** (gain over copying in points; Z2 minus tuned fine-tuning with 95% CI):

  | images | fine-tune | retrain Z2 (γ=+6.95) | Z2 − fine-tune | continuation Z2 (γ=+3.13) | Z2 − fine-tune |
  |---|---|---|---|---|---|
  | 512 | +0.82 | +0.85 | +0.03 [−0.06, +0.13] | +1.54 | **+0.72** [+0.63, +0.81] |
  | 1024 | +1.14 | +1.07 | −0.07 [−0.16, +0.03] | +1.74 | **+0.61** [+0.51, +0.70] |
  | 2048 (E23) | +1.62 | +1.26 | **−0.37** [−0.47, −0.27] | +1.72 | +0.09 [−0.01, +0.19] |
  | 4096 | +2.24 | +1.44 | **−0.80** [−0.88, −0.71] | +2.05 | **−0.19** [−0.28, −0.10] |
  | 8192 | +2.78 | +1.53 | **−1.24** [−1.34, −1.14] | +2.21 | **−0.57** [−0.66, −0.48] |

- **Reading:**
  - **Fine-tuning scales with the sample and CWUP barely does.** Over a 16-fold increase in images,
    fine-tuning gains +0.82 → +2.78; CWUP gains +0.85 → +1.53 on retrains and +1.54 → +2.21 on
    continuations. Statistics of more images add little to a predictor that does not take those images'
    gradients itself.
  - **CWUP is useful only when the sample is small.** On continuations it beats fine-tuning by 0.6–0.7
    points at 512–1024 images, ties at 2048 and loses from 4096. On retrains it never wins; it ties at
    512–1024 and loses from 2048.
  - So the earlier "CWUP matches fine-tuning" was a statement about one budget; it holds at about 2048
    for continuations and fails beyond.
- **Caveats:**
  - Fine-tuning's chosen settings sit at the edge of its grid: the lowest learning rate (1e-4) at every
    budget, and 170–190 of at most 200 steps at 4096 and 8192. A wider grid could raise fine-tuning at
    large budgets, so the large-budget losses of CWUP are, if anything, understated. At 512 the chosen
    10 steps is the minimum of the grid.
  - 12 random CWUP configurations per budget, one search seed and one split; the budgets share validation seeds.
  - Statistics were computed in chunks of 20 seeds at 8192 images because they did not fit in memory;
    a test checks that chunking leaves the statistics unchanged.
  - Fine-tuning cost grows with the sample, while CWUP's statistics cost grows only linearly in a
    cheap forward and gradient pass; compute was not measured, so no cost advantage is claimed.

## Summary after E14–E24

- Predicting the large-data weights from weights alone is limited by missing information:
  the source holds nothing about the extra data (E14), the history along the size axis
  does not supply it (E16), and giving fine-tuning that data closes a quarter to a half of
  the gap.
- The true direction is benign (E14), so the difficulty is direction, not step size.
- The most favourable result for the regressor is the MNIST warm start (E15), which
  survives the brief fine-tune and mean-shift controls but not on CIFAR-10.
- The regressors are seed-specific in weight space but barely in behaviour; fine-tuning, which
  sees the data, is the reverse (E17).
- A continuation target changes the picture on MNIST (E18): the same regressor closes 25–51% of
  the gain at every horizon from 25 to 800 steps, against 7% for an independent retrain. E19
  shows what it learned: a *task-specific* update rule. Its change aligns with the gradient's
  sign as strongly as the true change does, and it fails, and does harm, on another task. On
  CIFAR-10 the effect is weak: it loses at 100 steps and gains 22% at 400.
- Used as NiNo uses it, periodically jumping along a run, the predictor saves 11–19% of the real Adam
  steps on MNIST and none on CIFAR-10 (E20), well below NiNo's reported 50%, and velocity extrapolation
  is close behind on MNIST.
- Given a summary of the new data (CWUP, E21), gradient statistics raise the gain in three of four settings
  (up to +0.54 points over the weights-only control), general statistics hurt in all four, and fine-tuning on
  the same labelled sample still wins on CIFAR-10. The contrastive term collapsed at its first setting.
- E24: CWUP's advantage over fine-tuning exists only with small labelled samples: on CIFAR-10 continuations
  it leads by 0.6–0.7 points at 512–1024 images, ties at 2048 and loses from 4096 (−0.57 at 8192); on
  retrains it never wins. Fine-tuning scales with the sample (+0.82 → +2.78), CWUP much less.
- E23: with held-out tuning on both sides, CWUP (Z2) still trails fine-tuning on CIFAR-10 retrain (−0.37
  points) and ties it on continuation (+0.09, interval includes zero). Tuning did not rescue the retrain.
- E22: the gradient statistics carry real information (real beats shuffled by 0.19 to 1.20 points), the harm
  at 40 seeds was overfitting (at 200 seeds every level is at or above the weights-only control), and with
  200 seeds CWUP beats budget-matched fine-tuning on MNIST (+0.31 retrain, +0.42 continuation). The
  contrastive term never improved accuracy.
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
