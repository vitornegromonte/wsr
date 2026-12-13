# Weight Space Regressor

A proof of concept asking whether a regressor can predict the weights of an MLP
trained on 60k samples from the weights of one trained on 10k samples.

Dataset sizes under test: **M = {10k, 20k, 30k, 40k, 60k}**. The headline
question is **10k → 60k**. The other pairs show whether the mapping behaves as a
trajectory or only works for one jump.

Stack: JAX, Flax (models), Optax (optimisation), jaxtyping (shape annotations),
Hypothesis (property tests), uv (environment).

## Results

**Pending.** The full experiment is running. Results will be written to
[`results/results.md`](results/results.md) and [`results/results.json`](results/results.json)
when it finishes. See [Reading the results](#reading-the-results) for how to
interpret them.

An earlier run on the same 50-seed zoo, without bootstrap intervals, found that
identity beat both the ridge and regressor baselines on functional accuracy at
every pair. That comparison used only the 10 held-out test seeds. The full run
adds the out-of-bag bootstrap intervals, so we can tell whether these gaps are
real.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> && cd weight-space
uv sync
uv run python -c "import jax; print(jax.devices())"   # confirm the device

# 1. Train the model zoo (50 seeds × 5 sizes). About 12 min on an 8-core CPU.
uv run python -m weight_space.train_zoo --seeds 50 --epochs 5 --out results/zoo

# 2. Evaluate every source → target pair with floors and intervals.
#    About 2 h on an 8-core CPU. Resumable: finished pairs are kept in results/parts/.
uv run python -m weight_space.run_experiment
```

On a machine with an NVIDIA GPU, install the CUDA build of JAX with
`uv add "jax[cuda12]"`. Without it, JAX runs on CPU, which is enough for this
project but slower for zoo training.

To force a full recomputation of stage 2, delete `results/parts/`.

## Research questions and hypotheses

The experiment is designed to tell apart several explanations for a negative
result, so each has a measurable prediction.

| # | Hypothesis | What would support it |
|---|---|---|
| H1 | **Seed noise dominates.** Two equally good 60k models differ about as much as 10k and 60k do, so nothing predicts the target beyond its mean. | The cross-seed floor is close to the source→target distance. |
| H2 | **Only a systematic shift is learnable.** The average 10k → 60k change is consistent, but per-seed detail is noise. | Mean-shift beats identity, and the learned regressor does not beat mean-shift. |
| H3 | **Permutation misalignment hides the signal.** Hidden units are reordered between runs, so residuals are scrambled. | Aligning units before computing residuals changes the conclusions. *(Not yet implemented.)* |
| H4 | **Too few pairs.** Forty training pairs cannot fit a 50k-dimensional mapping. | The regressor's gain over identity grows with the number of seeds. *(Planned learning curve.)* |

Random-init and cross-seed floors bound what any method can reasonably achieve.

## Method

**Zoo.** For each size in M, train one MLP per seed on that size's subset.
Seed `s` uses the same PRNG key for its initial weights at every size, so models
with the same seed start from the same point. Each seed also has its own
training subset and shuffling order.

**Prediction target.** The regressor predicts the residual `target − source`,
not the target itself. With shared initialisation the source already carries
most of the target, so the change is what needs learning.

**Regressor.** PCA on source and target residuals (fit on training seeds), then a
small MLP from source PCA coefficients to target PCA coefficients, decoded back
to full weight vectors.

**Baselines and floors.**

| name | what it predicts | what it shows |
|---|---|---|
| identity | the source weights | the bar any method must clear |
| mean shift | source + mean residual over training seeds | whether a constant change is enough |
| ridge | linear residual map (dual form) | a simple learned map |
| random init | fresh random init at the target architecture, mean of 10 | the chance floor |
| cross-seed floor | a different seed's target model | noise between equally good models |

## What is held out

| data | used for | held out from |
|---|---|---|
| MNIST train pool (60k) | training subsets, nested 10k ⊂ 20k ⊂ … ⊂ 60k | — |
| MNIST test (10k) | functional accuracy only | all training, always |
| test seeds (last 20% of seeds) | point metrics | training of any method |
| out-of-bag seeds (per resample) | bootstrap scores | the fit for that resample |

Models are split by seed, never by pair: a seed's models at every size are
either all in training or all held out.

## Metrics

- **Weight MSE** and **cosine similarity** to the true target weights.
- **Functional accuracy:** test accuracy of the predicted network on MNIST's
  10k test set. This is the most important metric, because different weights can
  compute the same function.

## Uncertainty

**Paired out-of-bag bootstrap over seeds.** Each resample draws seeds with
replacement, fits on those, and scores on the seeds it did not draw. The reported
quantity is `method − identity` on out-of-bag seeds, so shared test seeds are not
double-counted. The interval is the 2.5–97.5 percentile range over resamples
(95%).

Resample counts: 300 for mean shift and ridge, 100 for the regressor.

**Single-seed matrix.** Every source-seed × target-seed pair for a size pair. The
diagonal (shared init) and off-diagonal (different init) are summarised
separately, which shows directly how much shared initialisation helps.

## Reading the results

`results/results.md` has four sections:

1. **Point metrics on the seed split.** One row per method per pair, measured on
   the held-out 20% of seeds. Easy to compare, but based on only ~10 seeds.
2. **Bootstrap: method minus identity (95% CI).** Read these first. A
   difference is meaningful only when its interval excludes zero.
   - Weight MSE: **positive means worse** than identity.
   - Cosine and accuracy: **positive means better**.
3. **Single-seed pair matrix.** Diagonal versus off-diagonal means, per metric.
4. **Floors per target size.** Random init and cross-seed floor for each size.

Results are read against the floors. A method that beats identity but not the
cross-seed floor is still well below what two equally good models achieve
against each other.

## Layout

```
src/weight_space/
  data.py            MNIST loading; nested subsets
  models.py          Flax MLP (784 → 64 → 10, 50,890 parameters)
  weights.py         pytree ⇄ flat weight vector
  train_zoo.py       vmap-trained zoo, shared init per seed
  evaluate.py        metrics, identity and ridge baselines, seed split
  regressor.py       PCA on both sides + small MLP regressor
  baselines.py       random-init and cross-seed floors, mean shift
  bootstrap.py       paired out-of-bag bootstrap over seeds
  pair_matrix.py     all source-seed × target-seed pairs for one size pair
  run_experiment.py  full experiment and results writer

tests/               pytest and Hypothesis property tests
results/             zoo weights, tables, logs, per-pair cache (results/parts/)
```

## Reproducibility

- **Versions:** pinned in `uv.lock`. Key packages: jax 0.12.1, flax 0.12.12,
  optax 0.2.9, Python 3.12.
- **Seeds:** all randomness is keyed. Zoo seeds are `0..49`; random-init seeds
  start at `10_000_000`, so they never overlap with zoo keys; bootstrap uses a
  fixed generator seed.
- **Determinism:** repeated runs on the same machine produce the same zoo. I have
  not verified that CPU and GPU runs match bit-for-bit, so compare results only
  across runs on the same hardware.

## Tests

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

The Hypothesis tests recompile JAX for each new shape, so the full suite takes a
few minutes.

## Limitations

- **Small zoo.** 50 seeds per size leaves about 40 training pairs per regressor
  fit. The result may reflect data limits rather than the method.
- **One architecture, one dataset.** A single 784 → 64 → 10 MLP on MNIST. Nothing
  here says anything about other architectures or datasets.
- **Permutation symmetry is not handled.** Shared initialisation keeps hidden
  units roughly aligned, but alignment is not implemented.
- **Intervals reflect the seeds we have.** Bootstrap cannot add information about
  seeds we did not train.

## Glossary

- **Zoo:** the set of trained models, one per seed per size.
- **Seed:** an index that fixes a model's initial weights (shared across sizes),
  its training subset, and its shuffling order.
- **Shared init:** models with the same seed start from identical weights.
- **Source / target:** the smaller-data model whose weights are the input, and
  the larger-data model the regressor must predict.
- **Residual (delta):** `target − source`.
- **Identity:** predicting the source weights unchanged.
- **Mean shift:** identity plus the average residual over training seeds.
- **Floor:** a reference result that a method should clear, such as random init
  or the cross-seed floor.
- **Out-of-bag (OOB):** seeds not drawn in a bootstrap resample, used only for
  scoring.
- **PCA:** principal component analysis; compresses the 50,890-dimensional
  weights to a few coordinates.
- **Functional accuracy:** test accuracy of a model, as opposed to the distance
  between its weights.
- **Diagonal / off-diagonal:** in the pair matrix, entries with the same seed
  (shared init) versus different seeds.

## Status

Implementation complete. Full experiment running. Results will be added above
when it finishes.
