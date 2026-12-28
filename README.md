# Weight Space Regressor

Can a learned model predict the weights of a network trained on many samples from the
weights of the same network trained on few? We study this in a controlled testbed:
one-hidden-layer MLPs on **MNIST** (sizes 10k to 60k) and **CIFAR-10** (10k to 50k), with
**Fashion-MNIST** as a second task, 50 seeds per size, always compared against the simplest
baseline, *copying the small-data network unchanged*.

There are two ways to define the target, and they behave very differently:

- an **independent retrain** at the larger size (a separate run with its own batch order);
- a **continuation**: the small-data network trained further on the larger set for k steps.

Stack: JAX, Flax (models), Optax (optimisation), jaxtyping (shape annotations),
Hypothesis (property tests), uv (environment).

Every experiment, its setup, and its output file are logged in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). The research framing is in
[`docs/research_proposal.tex`](docs/research_proposal.tex).

## Results

### Independent retrains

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

### Continuation targets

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
- **A summary of the new data helps (CWUP), given enough training seeds.** Gradient statistics of a
  2,048-image labelled sample are real information: they beat statistics shuffled across seeds by 0.19 to
  1.20 points. With 40 training seeds the extra features overfit and general statistics hurt; with 160 the
  harm disappears, and on MNIST CWUP beats fine-tuning on the same sample (+0.31 points on retrains, +0.42 on
  continuations). On CIFAR-10 with 200 seeds, CWUP gets within 0.13 to 0.28 points of fine-tuning (+1.43 and +1.58 against +1.71) but still loses; with held-out tuning on both sides it still trails on retrains (−0.37) and ties on continuations (+0.09, n.s.). The budget decides: on continuations CWUP leads by 0.6–0.7 points at 512–1024 labelled images and loses from 4096; fine-tuning scales with the sample and CWUP barely does. A
  contrastive term between seeds never improved accuracy.
- **Used as NiNo uses it, it saves few steps.** Jumping along an Adam run every 100 steps (NiNo's
  protocol, run with our predictor, not NiNo's own model), the predictor saves 11–19% of the real
  steps to the goal on MNIST (plain Adam: 1,400) and none on CIFAR-10. Velocity extrapolation, a
  trivial baseline, is close behind on MNIST. NiNo reports up to 50%.

Order noise does not explain the difference: its share at 800 steps (0.17) matches the
independent retrain's (0.18).

### Status of the original hypotheses

H1 (seed noise) partly supported; H2 (a systematic shift
is learnable) not supported for mean shift, but a learned update rule works for continuations; H3 (permutation misalignment) not supported for accuracy; H4
(too few training pairs) not supported beyond about 50 seeds; H5 (weight-versus-function
objective) supported, but the gain does not beat fine-tuning; H6 (predictions as an
initialiser) supported on MNIST, equivocal on CIFAR-10.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/vitornegromonte/wsr && cd wsr
uv sync
uv run python -c "import jax; print(jax.devices())"   # confirm the device

# 1. Train the model zoo (50 seeds x 5 sizes). About 12 min on an 8-core CPU, 20 s on a GPU.
uv run python -m weight_space.training.train_zoo --seeds 50 --epochs 5 --out results/zoo

# 2. Every source -> target pair, with floors and intervals. About 2 h on CPU, 10 min on a GPU.
#    Resumable: finished pairs are kept in results/parts/.
uv run python -m weight_space.experiments.main_pair
```

**Fashion-MNIST.** `WS_DATASET=fmnist` selects it (same shapes as MNIST). It downloads on first
use, parsing only the plain IDX format with strict header checks. For the transfer test, train its
zoo with different seeds so initialisations are unrelated to MNIST's:
`WS_DATASET=fmnist uv run python -m weight_space.training.train_zoo --sizes 10000 --seeds 50 --seed-offset 1000 --out results/zoo_fmnist`.

**CIFAR-10.** Set `WS_DATASET=cifar10` for every command (sizes become 10k to 50k, the
headline pair 10k → 50k). Prepare the data once; the script verifies the archive's published
MD5 and parses it with a restricted unpickler:

```bash
uv run python -I -m weight_space.core.prepare_cifar10 --download-dir /path/to/new/empty/dir
WS_DATASET=cifar10 uv run python -m weight_space.training.train_zoo --out results/zoo_cifar
```

**GPU.** Install the CUDA build of JAX with `uv add "jax[cuda12]"`. When several JAX
processes share one GPU, set `XLA_PYTHON_CLIENT_PREALLOCATE=false`; otherwise the first
reserves most of the memory and the others fail to start.

**Experiment entry points** (each accepts `--zoo` and `--out`; see `docs/EXPERIMENTS.md`):

```bash
uv run python -m weight_space.experiments.shrinkage                    # E3  residual shrinkage
uv run python -m weight_space.experiments.unit              # E6  per-unit regressor
uv run python -m weight_space.experiments.variant_arms --arm functional   # E7  base | functional | size | combined
uv run python -m weight_space.experiments.learning_curve               # E8  seed learning curve (200-seed zoo)
uv run python -m weight_space.experiments.controls          # E9  fine-tune baselines
uv run python -m weight_space.experiments.sweep             # E11 sweep, clean seed splits
uv run python -m weight_space.experiments.tuned_baseline    # E11 tuned fine-tune baseline
uv run python -m weight_space.experiments.warm_start                # E12/E15 warm start
uv run python -m weight_space.experiments.diagnostics --mode interp   # E14 interp | noise | databudget
uv run python -m weight_space.experiments.size_history --history 10000 20000 30000   # E16
uv run python -m weight_space.experiments.specificity       # E17 seed-specificity
uv run python -m weight_space.experiments.continuation      # E18 continuation targets
uv run python -m weight_space.experiments.gradient_field           # E19 gradient alignment, ablations
uv run python -m weight_space.experiments.transfer                # E19 MNIST -> Fashion-MNIST (needs both zoos)
uv run python -m weight_space.experiments.nino_style        # E20 NiNo-style periodic jumps
uv run python -m weight_space.experiments.cwup_levels --regime retrain   # E21 CWUP (also --regime continuation --k 200)
uv run python -m weight_space.experiments.main_pair --align       # E5  aligned
uv run python -m weight_space.training.train_zoo --independent-init --out results/zoo_indep   # E4
```

## Method

**Zoo.** For each size, train one MLP (784 or 3072 inputs → 64 → 10) per seed on that size's
nested subset. Seed `s` uses the same initialisation at every size (shared init); the
independent-init control gives each (seed, size) its own.

**Prediction target.** The regressor predicts the residual `target − source`.

**Regressors.**

- *Flat*: PCA on source and residual, a small MLP between the codes.
- *Per-unit*: each hidden unit (its incoming weights, bias and outgoing weights) is one
  example; one small network, shared by all units, with a zero-initialised residual head so
  the untrained predictor is exactly copying. Permutation-equivariant by construction.
- *Variants of the per-unit regressor*: a functional (distillation) loss on unlabelled probe
  images, size conditioning, and a history along the size axis (`trajectory`).

**Baselines and floors.** Copying (identity), mean shift, ridge, tuned fine-tuning of the
source, a random-init floor, and a cross-seed floor.

**Controls and diagnostics.** Teacher ablation (another seed's model as the teacher),
alignment, a warm-start test with brief-fine-tune and mean-shift controls, and four
diagnostics: accuracy along the true source→target path, the order-noise share of the
source–target distance, a data-budget curve for fine-tuning, and seed-specificity of the
predicted change (in weights and in outputs).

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

`results/results.md` has four sections: point metrics on the held-out seeds; the bootstrap
`method − identity` (read this first; weight MSE positive = worse, cosine and accuracy
positive = better); the single-seed pair matrix (shared versus different init); and the
random-init and cross-seed floors. The other tables are listed in `docs/EXPERIMENTS.md`.

## Layout

```
src/weight_space/
  config.py              dataset switch (WS_DATASET): mnist, fmnist, cifar10
  data.py                MNIST / CIFAR-10 loading, nested subsets
  models.py, weights.py  Flax MLP; pytree <-> flat weight vector
  train_zoo.py           vmap-trained zoo; shared or independent init; --shuffle-offset
  evaluate.py            metrics, identity and ridge baselines, seed split
  regressor.py           flat PCA + MLP regressor
  unit_regressor.py      per-unit regressor
  variants.py            functional-loss and size-conditioned variants
  trajectory.py          history-conditioned forecaster, linear extrapolation
  trajectory_training.py segmented Adam training with optional parameter jumps (NiNo-style loop)
  new_data.py, cwup.py   summaries of the new data (levels Z0–Z3) and the conditioned predictor
  align.py               hidden-unit permutation alignment
  finetune.py            parallel fine-tuning and accuracy curves
  baselines.py, bootstrap.py, pair_matrix.py
  *_experiment.py, continuation_tests.py, transfer_test.py   runners for each experiment
  prepare_cifar10.py     verified CIFAR-10 download and conversion

tests/                   pytest and Hypothesis property tests
docs/                    EXPERIMENTS.md (log), research_proposal.tex, research_concept.tex, references.bib
results/                 local-run tables and logs
results_gpu/, results_remote/   tables from the GPU runs (markdown and JSON only)
```

## Reproducibility

- **Versions** are pinned in `uv.lock` (jax 0.12.1, flax 0.12.12, optax 0.2.9, Python 3.12).
- **Seeds**: zoo seeds are `0..49`; random-init seeds start at `10_000_000`; bootstrap uses
  fixed generator seeds.
- **Not in the repository**: trained zoo weights (`results*/zoo*/`) and the CIFAR-10 archive
  (`data/cifar10.npz`). Regenerate them with the commands above. CPU and GPU zoos agree to
  within 0.01 accuracy points but are not bit-identical.
- **Method changes**: the covariance PCA (E7 onward) gives the same subspace as the earlier
  SVD and reproduces its result within the intervals.

## Tests

```bash
uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run ty check
```

The Hypothesis tests recompile JAX for each new shape, so the full suite takes a while on CPU.

## Limitations

- One architecture family (a 64-unit MLP) on image datasets. The continuation results are
  strongest on MNIST, and the transfer test covers one dataset pair.
- The tuned results use 10 held-out seeds, so intervals are wide, and the tuned predictor and
  fine-tuning cannot be separated on MNIST.
- Intervals cover seed-to-seed variation only, not other datasets, architectures or recipes.
- The history-forecast result used hyperparameters tuned for the plain pair, not re-tuned.

## Glossary

- **Zoo**: the trained networks, one per seed per size. **Shared init**: the same seed starts
  from identical weights at every size.
- **Source / target**: the small-data network, and the larger-data one to predict.
- **Identity**: copying the source. **Mean shift**: copying plus the average residual.
- **κ**: the fraction of the accuracy gap (what real training on more data gains) that a
  predictor closes.
- **Noise share ρ**: the fraction of the source–target distance that is batch-order luck,
  estimated from two same-init, same-data runs with different batch order.
- **Seed-specificity**: whether a prediction is closer to its own seed's true change than to
  another seed's.
- **Out-of-bag (OOB)**: seeds not drawn in a bootstrap resample, used only for scoring.

## Status

Experiments E1–E24 are done and logged. Open: unit interaction (a pooled context per unit, E25 in the comparison doc), a
history-based predictor from one run's checkpoints, a prompted metric, more datasets and a
CNN, a wider fine-tuning grid (its best settings sit at the grid's edge), and an event-
forecasting test.
