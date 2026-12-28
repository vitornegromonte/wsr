# Method

How the zoo is built, what the predictors are, what is held out, and how results are scored.
The [glossary](glossary.md) defines the terms; the [findings](findings.md) summarise the results.

## Zoo

For each size, train one MLP (784 or 3072 inputs → 64 → 10) per seed on that size's
nested subset. Seed `s` uses the same initialisation at every size (shared init); the
independent-init control gives each (seed, size) its own.

## Prediction target

The regressor predicts the residual `target − source`.

## Predictors

- *Flat*: PCA on source and residual, a small MLP between the codes.
- *Per-unit*: each hidden unit (its incoming weights, bias and outgoing weights) is one
  example; one small network, shared by all units, with a zero-initialised residual head so
  the untrained predictor is exactly copying. Permutation-equivariant by construction.
- *Variants of the per-unit regressor*: a functional (distillation) loss on unlabelled probe
  images, size conditioning, and a history along the size axis (`predictors/trajectory.py`).

## Baselines and floors

Copying (identity), mean shift, ridge, tuned fine-tuning of the
source, a random-init floor, and a cross-seed floor.

## Controls and diagnostics

Teacher ablation (another seed's model as the teacher),
alignment, a warm-start test with brief-fine-tune and mean-shift controls, and four
diagnostics: accuracy along the true source→target path, the order-noise share of the
source–target distance, a data-budget curve for fine-tuning, and seed-specificity of the
predicted change (in weights and in outputs).

The conditioned predictor (CWUP) adds statistics of a labelled sample of the new data; it is
described in [its paper](../papers/cwup.tex) and in [experiments E21–E24](../experiments/05-cwup.md).

## What is held out

| data | used for | held out from |
|---|---|---|
| training pool (60k MNIST, 50k CIFAR-10) | nested training subsets; unlabelled probe images | — |
| test set (10k) | functional accuracy only | all training, always |
| out-of-bag seeds (per resample) | bootstrap scores | the fit for that resample |
| validation seeds 30–39 | choosing hyperparameters | fitting (seeds 0–29) |
| test seeds 40–49 | the final tuned number | all tuning |

Models are split by seed, never by pair.

## Metrics and uncertainty

Weight MSE and cosine to the true target weights, and **functional accuracy** (the metric
that matters, since different weights can compute the same function). Intervals are 95%
paired out-of-bag bootstrap intervals over seeds on `method − identity`: each resample fits on
the seeds it draws and scores on the seeds it did not. Held-out-seed rows use a plain
bootstrap over the 10 test seeds, so their intervals are wide.

## Reading the results

`results/cpu/results.md` (the main experiment, E2) has four sections: point metrics on the
held-out seeds; the bootstrap `method − identity` (read this first; weight MSE positive = worse,
cosine and accuracy positive = better); the single-seed pair matrix (shared versus different
init); and the random-init and cross-seed floors. Every other table is listed in the
[experiment index](../experiments/README.md#index).
