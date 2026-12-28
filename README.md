# Weight Space Regressor

Can a learned model predict the weights of a network trained on many samples from the weights of
the same network trained on few? We study this in a controlled testbed: one-hidden-layer MLPs on
**MNIST** (10k to 60k images) and **CIFAR-10** (10k to 50k), with **Fashion-MNIST** as a second
task, 50 to 200 seeds per size, always against the simplest baseline: *copying the small-data
network unchanged*.

The target can be defined two ways, and they behave very differently:

- an **independent retrain** at the larger size (a separate run with its own batch order);
- a **continuation**: the small-data network trained further on the larger set for k steps.

## Findings in brief

- **From the weights alone, an independent retrain is barely predictable.** The best tuned
  predictor closes about 7% of the accuracy gap, and fine-tuning does as well or better.
- **Supervising on outputs, not weights, is what helps.** Predictors that lower weight error lose
  accuracy; a functional (distillation) loss turns that loss into a small gain.
- **Continuations are predictable on MNIST** (25–51% of the gain closed) through a learned,
  task-specific update rule that fails on another task and is weak on CIFAR-10.
- **A summary of the new data is real information.** Gradient statistics of a labelled sample
  (CWUP) beat shuffled statistics by 0.19–1.20 points, and with enough training seeds beat
  fine-tuning on the same sample on MNIST. On CIFAR-10 they win only with small labelled
  samples (512–1,024 images); fine-tuning wins from 2,048–4,096 images up.

Details, numbers and caveats: [findings](docs/research/findings.md).

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ws list                                              # experiments and their E-numbers
uv run ws run train_zoo --seeds 50 --epochs 5 --out results/zoo   # ~12 min on CPU, 20 s on GPU
uv run ws run main_pair                                     # the main experiment (E2)
uv run ws run cwup_levels --dataset cifar10 --zoo results/zoo_cifar   # one dataset switch for all
```

More in [getting started](docs/guide/getting-started.md) and
[running experiments](docs/guide/running-experiments.md).

## Documentation

| | |
|---|---|
| [docs/guide/](docs/guide/) | install and data, every experiment command, remote GPU runs, the code's layers, reproducibility |
| [docs/research/](docs/research/) | findings, method, glossary |
| [docs/experiments/](docs/experiments/README.md) | the experiment log, E1–E24, by phase |
| [docs/literature/](docs/literature/positive-results-comparison.md) | comparison with NiNo, G.pt and Theta |
| [docs/papers/](docs/papers/) | the CWUP paper and the research proposal (LaTeX and PDF) |

The full map is in [docs/README.md](docs/README.md).

## Repository

```
src/weight_space/   the package: core, stats, predictors, training, experiments, and the ws launcher
tests/              pytest and Hypothesis tests, including the package's layering rules
scripts/remote/     sync, launch, check and fetch runs on a remote GPU machine
docs/               the documentation above
results/            archived result tables (cpu/, gpu/, remote/); new runs and zoos stay untracked
```

Stack: JAX, Flax, Optax, jaxtyping, Hypothesis, uv. Checks:
`uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run ty check`.
