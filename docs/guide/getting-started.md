# Getting started

Install the project, prepare the data, train a zoo and run the first experiment.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/vitornegromonte/wsr && cd wsr
uv sync
uv run python -c "import jax; print(jax.devices())"   # confirm the device
uv run ws list                                         # the experiments and their E-numbers
```

**GPU.** On a machine with an NVIDIA GPU, install the CUDA 12 build of JAX through the `gpu`
extra, which pins the CUDA libraries in `uv.lock`:

```bash
uv sync --extra gpu
uv run --extra gpu python -c "import jax; print(jax.devices())"   # should list CudaDevice(...)
```

Pass `--extra gpu` to later `uv sync` calls as well: a plain `uv sync` makes the environment
match the lock without the extra and uninstalls the CUDA packages. (`uv run` only adds what is
missing, so it does not remove them.) When several JAX processes share one GPU, set
`XLA_PYTHON_CLIENT_PREALLOCATE=false`; otherwise the first process reserves most of the memory
and the others fail to start.

## Choose a dataset

Every command takes `--dataset` when run through the launcher (`uv run ws run NAME --dataset X`):

| dataset | input | training sizes | headline pair | data |
|---|---|---|---|---|
| `mnist` (default) | 784 | 10k to 60k | 10k → 60k | downloaded on first use |
| `fmnist` | 784 | 10k to 60k | 10k → 60k | downloaded on first use, strict IDX parsing |
| `cifar10` | 3072 | 10k to 50k | 10k → 50k | prepare once, see below |

**CIFAR-10** is prepared once. The script verifies the archive's published MD5 and parses it with
a restricted unpickler. Give it a new, empty directory for the download:

```bash
uv run python -I -m weight_space.core.prepare_cifar10 --download-dir /path/to/new/empty/dir
```

The dataset fixes module-level constants (input size, training-set sizes), so it must be chosen
before any module is imported. The launcher does this by setting the `WS_DATASET` environment
variable first; running a module directly (`python -m weight_space.experiments.NAME`) reads the
same variable.

## Train a zoo

A zoo is one trained MLP per seed and per training-set size. It is the input of every experiment.

```bash
# 50 seeds x 5 sizes. About 12 min on an 8-core CPU, 20 s on a GPU.
uv run ws run train_zoo --seeds 50 --epochs 5 --out results/zoo
uv run ws run train_zoo --dataset cifar10 --out results/zoo_cifar
# Fashion-MNIST for the transfer test: different seeds, so initialisations are unrelated to MNIST.
uv run ws run train_zoo --dataset fmnist --sizes 10000 --seeds 50 --seed-offset 1000 --out results/zoo_fmnist
```

Zoos are not versioned (`results/**/zoo*/` is git-ignored); they regenerate from the commands above.

## Run the main experiment

```bash
# Every source -> target pair, with floors and intervals. About 2 h on CPU, 10 min on a GPU.
# Resumable: finished pairs are kept in results/parts/.
uv run ws run main_pair
```

Its table lands in `results/results.md`; how to read it is in the
[method](../research/method.md#reading-the-results). Next:
[running the other experiments](running-experiments.md).
