# Continuation targets, the gradient-field hypothesis and NiNo-style jumps (E18–E20)

Part of the [experiment log](README.md). Conventions (intervals, units, hardware) are stated there.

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
