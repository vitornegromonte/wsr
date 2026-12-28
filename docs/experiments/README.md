# Experiment log

One entry per experiment: the question it answers, how it was run, the result,
and where the output lives. Intervals are 95% paired out-of-bag bootstrap
intervals over seeds, on `method − identity`, at 10k → 60k unless stated.
Accuracy differences are in percentage points.

Hardware: CPU runs were on this workstation (8 cores). GPU runs were on
a 2-GPU workstation (RTX PRO 6000), using **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`).

## Files

- [Weights only: zoo, regressors, variants, learning curve (E1–E8)](01-weights-only.md)
- [Fine-tuning baselines, warm start and CIFAR-10 (E9–E13)](02-fine-tuning-and-cifar.md)
- [Diagnostics: is the large-data network predictable at all? (E14–E17)](03-diagnostics.md)
- [Continuation targets, the gradient-field hypothesis and NiNo-style jumps (E18–E20)](04-continuation.md)
- [CWUP: a predictor conditioned on a summary of the new data (E21–E24)](05-cwup.md)

## Index

| # | experiment | question | status | output |
|---|---|---|---|---|
| [E1](01-weights-only.md#e1-model-zoo) | Model zoo, shared init | Do the models train and generalise? | done | `results/zoo/`, `results/zoo_gpu/` |
| [E2](01-weights-only.md#e2-main-experiment-shared-init) | Main experiment, shared init | Does a learned regressor beat copying the source? | done | `results/cpu/results.md`, `results/gpu/results.md` |
| [E3](01-weights-only.md#e3-residual-shrinkage) | Residual shrinkage | Is any part of the predicted residual useful? | done | `results/cpu/shrinkage.md` |
| [E4](01-weights-only.md#e4-independent-init-control) | Independent init (control) | How much does shared init matter? | done | `results/remote/results_indep/results.md` |
| [E5](01-weights-only.md#e5-hidden-unit-alignment-h3) | Hidden-unit alignment (H3) | Does permutation alignment change the conclusions? | done | `results/remote/results_aligned/`, `results/remote/results_indep_aligned/` |
| [E6](01-weights-only.md#e6-per-unit-regressor) | Per-unit regressor | Does a shared per-unit network help? | done (10 pairs) | `results/remote/unit_regressor_pairs/` |
| [E7](01-weights-only.md#e7-variants-functional-loss-1-and-size-conditioning-3) | Variants: functional loss (1), size conditioning (3), and both | Which change helps most? | done | `results/remote/variants/` |
| [E8](01-weights-only.md#e8-learning-curve-over-seeds-h4) | Learning curve over seeds (H4) | Does the gap shrink with more seeds? | done | `results/remote/learning_curve/learning_curve.md` |
| [E9](02-fine-tuning-and-cifar.md#e9-cost-matched-baselines-fine-tune-the-source) | Cost-matched baselines: fine-tune the source | Is the regressor better than simply fine-tuning? | done | `results/remote/controls_mnist/finetune_baselines.md`, `results/remote/cifar10/controls/` |
| [E10](02-fine-tuning-and-cifar.md#e10-teacher-ablation) | Teacher ablation | Does the functional-loss gain depend on seed-specific information? | done | `results/remote/controls_mnist/*teacher*.md`, `results/remote/cifar10/controls/functional_other_teacher.md` |
| [E11](02-fine-tuning-and-cifar.md#e11-sweep-with-clean-seed-splits-and-a-tuned-fine-tuning-baseline) | Sweep with clean seed splits, and a tuned fine-tuning baseline | Does tuning beat identity, and beat fine-tuning? | done | `results/remote/controls_mnist/sweep.md`, `tuned_baseline.md`, `results/remote/cifar10/controls/` |
| [E12](02-fine-tuning-and-cifar.md#e12-warm-start-h6) | Warm start (H6) | Is the prediction a better place to continue training from? | done (MNIST, CIFAR-10) | `results/remote/controls_mnist/h6.md`, `results/remote/cifar10/controls/h6.md` |
| [E13](02-fine-tuning-and-cifar.md#e13-cifar-10-replication) | CIFAR-10 replication | Do the findings hold on a second dataset? | done | `results/remote/cifar10/` |
| [E14](03-diagnostics.md#e14-diagnostics-is-predicting-the-large-data-weights-possible-at-all) | Diagnostics: true path, order noise, data budget | Is predicting the large-data weights possible at all? | done | `results/remote/diagnostics/{mnist,cifar10}/{interp,noise,databudget}.md` |
| [E15](03-diagnostics.md#e15-warm-start-with-controls) | Warm start with controls | Does the prediction beat a brief fine-tune and a mean-shift start? | done | `results/remote/diagnostics/{mnist,cifar10}/h6_tuned_control.md` |
| [E16](03-diagnostics.md#e16-history-along-the-size-axis) | History along the size axis | Does a model's history help forecast a larger model? | done | `results/remote/diagnostics/{mnist,cifar10}/trajectory.md` |
| [E17](03-diagnostics.md#e17-seed-specificity) | Seed-specificity | Is a predicted change closer to its own seed's true change than to another's? | done | `results/remote/diagnostics/{mnist,cifar10}/specificity.md` |
| [E18](04-continuation.md#e18-continuation-targets) | Continuation targets | Is the target definition (independent retrain vs continuation) part of the gap? | done (MNIST) | `results/cpu/continuation/continuation.md` |
| [E19](04-continuation.md#e19-tests-of-the-gradient-field-hypothesis) | Tests of the gradient-field hypothesis | Why does the continuation regime work? | done (MNIST, CIFAR-10, Fashion-MNIST transfer) | `results/remote/continuation_tests/` |
| [E20](04-continuation.md#e20-nino-style-periodic-jumps) | NiNo-style periodic jumps | Does a learned jump save real Adam steps? | done (MNIST, CIFAR-10) | `results/remote/nino_style/` |
| [E21](05-cwup.md#e21-cwup-a-predictor-conditioned-on-a-summary-of-the-new-data) | CWUP: predictor conditioned on a summary of the new data | Does information about the new data let the predictor learn the update? | done (4 settings) | `results/remote/cwup/` |
| [E22](05-cwup.md#e22-cwup-controls-shuffled-statistics-200-seeds-contrastive-variants) | CWUP controls: shuffled statistics, 200 seeds, contrastive variants | Is the information real, and was the harm overfitting? | done | `results/remote/cwup_followup/` |
| [E23](05-cwup.md#e23-held-out-tuning-of-cwup-and-of-fine-tuning-cifar-10-200-seeds) | Held-out tuning of CWUP and fine-tuning (CIFAR-10) | Does fair tuning change the verdict against fine-tuning? | done | `results/remote/cwup_tuning/` |
| [E24](05-cwup.md#e24-labelled-budget-sweep-where-cwup-and-fine-tuning-cross-cifar-10-200-seeds) | Labelled budget sweep, 512 to 8192 images (CIFAR-10) | Where do CWUP and fine-tuning cross? | done | `results/remote/cwup_tuning/budget/` |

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
