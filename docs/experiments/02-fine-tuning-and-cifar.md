# Fine-tuning baselines, warm start and CIFAR-10 (E9–E13)

Part of the [experiment log](README.md). Conventions (intervals, units, hardware) are stated there.

## Setup for E9–E13

- **Dataset switch:** `WS_DATASET=mnist` (default) or `cifar10`, read in
  `weight_space/core/config.py` (now also `ws run NAME --dataset cifar10`). CIFAR-10 has 50k training images, so its sizes are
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
- **Output:** `results/remote/cifar10/{main,variants,controls}/`.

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
