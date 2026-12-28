# Code architecture

The package is `src/weight_space`, in five layers. A module imports only from its own layer or a
lower one, experiments never import each other, and no module uses another's private
(underscore) names. `tests/test_layout.py` checks these rules on every test run.

```
core         <  stats  <  predictors, training  <  experiments
```

```
src/weight_space/
  __main__.py            the `ws` launcher: `ws list`, `ws run NAME [--dataset X] [ARGS]`
  core/                  data, the network, flat weights, evaluation
    config.py            dataset settings (input size, sizes, headline pair), from WS_DATASET
    data.py              MNIST, Fashion-MNIST and CIFAR-10 loading; nested subsets
    prepare_cifar10.py   verified CIFAR-10 download and conversion
    models.py            the Flax MLP
    weights.py           pytree <-> flat weight vector; UNRAVEL for the zoo's architecture
    align.py             hidden-unit permutation alignment
    evaluate.py          functional accuracy, weight metrics, seed split, zoo loading
  stats/                 uncertainty and comparison
    bootstrap.py         out-of-bag and seed bootstraps; Interval
    metrics.py           cosine, own-versus-other specificity, KL matrices
    pair_matrix.py       the single-seed pair matrix
    report.py            JSON and Markdown result files
  predictors/            maps from source weights to predicted weights
    baselines.py         identity, mean shift, ridge, random-init and cross-seed floors
    regressor.py         flat PCA + MLP regressor
    unit_regressor.py    per-unit, permutation-equivariant regressor
    variants.py          functional loss, size conditioning; shared per-unit helpers
    trajectory.py        history along the size axis; linear extrapolation
    new_data.py          statistics of a labelled sample of the new data (levels Z0-Z3)
    cwup.py              the Conditional Weight Update Predictor
  training/              producing networks
    train_zoo.py         vmap-trained zoos; shared or independent init
    finetune.py          parallel fine-tuning, continuation, accuracy curves
    trajectory_training.py   segmented Adam with optional parameter jumps (NiNo-style loop)
    targets.py           target networks for the retrain and continuation regimes
  experiments/           one runner per experiment family, each with a `main`

scripts/remote/          run experiments on a remote GPU machine
tests/                   pytest and Hypothesis property tests
docs/                    documentation; see docs/README.md
results/                 outputs; only cpu/, gpu/ and remote/ (the archived tables) are versioned
```

## Adding an experiment

1. Put reusable pieces (a predictor, a metric, a training loop) in the lowest layer that fits,
   with a public name and a test.
2. Write the runner as `experiments/NAME.py` with a `main()` that parses its own arguments. Use
   `stats.report.write_report` for the output and `training.targets.load_targets` for the two
   target regimes.
3. Register it in `COMMANDS` in `__main__.py` with its E-number; `tests/test_launcher.py`
   fails if an experiment module is missing from the registry.
4. Log it in the [experiment log](../experiments/README.md): question, setup, result, output path.

## Checks

```bash
uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run ty check
```

The Hypothesis tests recompile JAX for each new shape, so the full suite takes a few minutes on CPU.
