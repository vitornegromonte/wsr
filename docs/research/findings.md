# Findings

What the experiments show, with the headline numbers. Each claim comes from the
[experiment log](../experiments/README.md), which has the setup, the full tables and the caveats.
Terms are defined in the [glossary](glossary.md).

## Independent retrains

Largest size jump: MNIST 10k → 60k and CIFAR-10 10k → 50k. Accuracy gained over copying the
source (δ, points, 95% CI) and the **fraction of the accuracy gap closed** (κ; copying is 0,
perfect prediction is 1). The ceiling is 4.2 points on MNIST and 7.0 on CIFAR-10.

| method | MNIST δ [CI] | κ | CIFAR-10 δ [CI] | κ |
|---|---|---|---|---|
| mean shift | −5.0 [−5.7, −4.3] | −120% | −2.5 [−2.9, −2.1] | −35% |
| flat regressor (PCA + MLP) | −5.1 [−5.7, −4.5] | −122% | −3.0 [−3.8, −2.4] | −43% |
| per-unit, weight loss only † | −1.5 [−2.1, −0.9] | −35% | −1.3 [−1.6, −0.9] | −18% |
| per-unit + functional loss † | +0.30 [+0.12, +0.48] | +7% | +0.50 [+0.26, +0.76] | +7% |
| fine-tune source, 2048 images † | +0.21 [+0.11, +0.32] | +5% | +1.92 [+1.60, +2.25] | +27% |
| fine-tune source, whole pool † | +1.09 [+0.86, +1.33] | +26% | +3.15 [+2.60, +3.75] | +45% |

† held-out seeds 40–49, with hyperparameters tuned on other seeds. The other rows use the
out-of-bag bootstrap over 50 seeds.

**What we found**

- **For independent retrains, copying is hard to beat.** Predictors trained to match weights
  lose to it at every size pair, on both datasets. More training networks stop helping after
  about 50 seeds.
- **Most similarity comes from the shared initialisation.** Source–target cosine is 0.74
  with shared init and 0.0001 with independent init. Aligning hidden units restores 0.37,
  but accuracy is still lost.
- **Closer weights do not mean a better network.** Predictors lowered weight error while
  accuracy fell. Supervising the predictor on the network's *outputs* (distillation) is the
  change that helps, and tuned it lifts the predictor slightly above copying.
- **But fine-tuning does as well or better.** On MNIST the tuned predictor and fine-tuning
  are indistinguishable (10 test seeds); on CIFAR-10 fine-tuning is clearly better.
- **The predictor is seed-specific in weights, barely in behaviour.** Cosine with its own
  seed's true weight change is 0.53 against 0.04 for another seed (MNIST), but the change in
  its *outputs* is only weakly seed-specific (gap 0.01, against 0.09 for fine-tuning).
- **The history along the size axis does not help.** Giving the predictor the 10k, 20k and
  30k models was worse than giving it only the latest one in all four settings tried.
- **The missing ingredient is the new data.** Order noise is 18% (MNIST) and 54% (CIFAR-10)
  of the source–target distance. Accuracy rises smoothly along the true path from source to
  target. Fine-tuning on the whole pool for ≤200 steps closes 26% and 45% of the gap.
- **Warm start.** Continuing training from the prediction reaches the target accuracy 338
  steps sooner than from a briefly fine-tuned source on MNIST (80 on CIFAR-10), and 191
  sooner than from a mean-shift start on MNIST. On CIFAR-10 it ties the mean-shift start.

## Continuation targets

Replace the independent retrain by the source *continued* for k steps (Adam, full pool). The same
regressor now works on MNIST. Accuracy gained over copying (points); γ is what the continuation
itself gains:

| k | γ | mean shift | weight loss only | functional loss | fraction of γ closed |
|---|---|---|---|---|---|
| 100 | +0.64 | −0.04 | +0.24 | +0.33 | 51% |
| 200 | +1.11 | −0.28 | +0.37 | +0.49 | 44% |
| 400 | +1.86 | −1.02 | +0.48 | +0.69 | 37% |
| 800 | +2.84 | −2.51 | +0.06 (n.s.) | +0.72 | 25% |

For comparison, the independent retrain closes 7% of the gap. Why it works, and where it stops:

- **A task-specific update rule.** The predicted change aligns with the sign of the loss gradient
  at the source as strongly as the true change does (cosine 0.33–0.36 against 0.34–0.39), and
  a regressor trained on MNIST continuations does *harm* on Fashion-MNIST networks (−9.2 points
  at 400 steps) while an in-task one gains. It is a learned rule for one task, not a general
  predictor of how training moves a network.
- **Weak on CIFAR-10.** At 100 steps every predictor loses to copying; at 400 steps only the
  functional loss wins (+0.68 points, 22% of the gain). Its gradient alignment is a fifth to a
  quarter of the true change's.
- **The teacher still hardly matters** (at most +0.04 points), and behavioural specificity is
  small.
- **Used as NiNo uses it, it saves few steps.** Jumping along an Adam run every 100 steps (NiNo's
  protocol, run with our predictor, not NiNo's own model), the predictor saves 11–19% of the real
  steps to the goal on MNIST (plain Adam: 1,400) and none on CIFAR-10. Velocity extrapolation, a
  trivial baseline, is close behind on MNIST. NiNo reports up to 50%.

Order noise does not explain the difference: its share at 800 steps (0.17) matches the
independent retrain's (0.18).

## A summary of the new data (CWUP)

The weights alone cannot reveal what the extra data contains. CWUP also gives the predictor
statistics of a labelled sample of that data ([E21–E24](../experiments/05-cwup.md), and
[the paper](../papers/cwup.pdf)).

- **Gradient statistics are real information.** They beat the same statistics shuffled across
  seeds by 0.19 to 1.20 points. General statistics (class balance, activations, loss) carry
  almost none, and structured statistics add nothing over gradient statistics.
- **With 40 training seeds the extra features overfit;** with 160 the harm disappears and every
  level is at or above the weights-only predictor.
- **Against fine-tuning on the same labelled sample** it wins on MNIST with 200 seeds (+0.31
  points on retrains, +0.42 on continuations). On CIFAR-10, with held-out tuning of both
  methods, it trails on retrains (−0.37) and ties on continuations (+0.09, n.s.).
- **The labelled budget decides.** On CIFAR-10 continuations CWUP leads fine-tuning by 0.6–0.7
  points at 512–1,024 images, ties at 2,048 and loses from 4,096; on retrains it never wins.
  Fine-tuning gains +0.82 → +2.78 points over a 16-fold larger sample; CWUP much less.
- **A contrastive term between seeds never improved accuracy.**

## Status of the original hypotheses

H1 (seed noise) partly supported; H2 (a systematic shift
is learnable) not supported for mean shift, but a learned update rule works for continuations; H3 (permutation misalignment) not supported for accuracy; H4
(too few training pairs) not supported beyond about 50 seeds; H5 (weight-versus-function
objective) supported, but the gain does not beat fine-tuning; H6 (predictions as an
initialiser) supported on MNIST, equivocal on CIFAR-10.

## Limitations

- One architecture family (a 64-unit MLP) on image datasets. The continuation results are
  strongest on MNIST, and the transfer test covers one dataset pair.
- The tuned results use 10 held-out seeds, so intervals are wide, and the tuned predictor and
  fine-tuning cannot be separated on MNIST.
- Intervals cover seed-to-seed variation only, not other datasets, architectures or recipes.
- The history-forecast result used hyperparameters tuned for the plain pair, not re-tuned.

## Open questions

Experiments E1–E24 are done. Open: unit interaction (a pooled context per unit, E25 in the
[literature comparison](../literature/positive-results-comparison.md)), a history-based predictor
from one run's checkpoints, a prompted metric, more datasets and a CNN, a wider fine-tuning grid
(its best settings sit at the grid's edge), and an event-forecasting test.
