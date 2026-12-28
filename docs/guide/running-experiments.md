# Running experiments

Every experiment is a module in `weight_space.experiments` with a `main`, run through the
launcher. `uv run ws list` prints the same table; `uv run ws run NAME --help` lists a command's
options. Each accepts `--zoo` (the input zoo) and `--out` (where to write).

| command | experiments | example |
|---|---|---|
| `train_zoo` | E1, E4 | `ws run train_zoo --independent-init --out results/zoo_indep` (E4) |
| `main_pair` | E2, E5, E13 | `ws run main_pair --align` (E5); `--dataset cifar10` (E13) |
| `shrinkage` | E3 | `ws run shrinkage` |
| `unit` | E6 | `ws run unit` |
| `variant_arms` | E7, E10 | `ws run variant_arms --arm functional` (base, functional, size, combined) |
| `learning_curve` | E8 | `ws run learning_curve` (needs a 200-seed zoo) |
| `controls` | E9 | `ws run controls` |
| `sweep`, `tuned_baseline` | E11 | `ws run sweep`; `ws run tuned_baseline` |
| `warm_start` | E12, E15 | `ws run warm_start` |
| `diagnostics` | E14 | `ws run diagnostics --mode interp` (interp, noise, databudget) |
| `size_history` | E16 | `ws run size_history --history 10000 20000 30000` |
| `specificity` | E17 | `ws run specificity` |
| `continuation` | E18 | `ws run continuation` |
| `gradient_field`, `transfer` | E19 | `ws run transfer` (needs the MNIST and Fashion-MNIST zoos) |
| `nino_style` | E20 | `ws run nino_style` |
| `cwup_levels` | E21, E22 | `ws run cwup_levels --regime continuation --k 200` |
| `cwup_tuning` | E23, E24 | `ws run cwup_tuning --dataset cifar10 --zoo results/zoo_cifar_200 --budget 512` |

All examples are prefixed with `uv run`. The exact options of each reported run are in its entry
of the [experiment log](../experiments/README.md).

## Where results go

New runs write under `results/` (the defaults of `--out`), where they stay untracked. The tables
behind the reported numbers are archived in `results/cpu/`, `results/gpu/` and `results/remote/`
(Markdown and JSON only), and only those are versioned. To archive a run, copy its `.md` and
`.json` into the matching folder and cite the path in the experiment log.

## On a remote GPU machine

`scripts/remote/` wraps the routine: copy the code, start a run on one GPU, check it, and fetch
the tables. Set the host once (an alias from `~/.ssh/config` works):

```bash
export WS_REMOTE=my-gpu-host            # WS_REMOTE_DIR defaults to ~/weight-space
scripts/remote/sync.sh                  # code only; results, data and .venv are left alone
scripts/remote/launch.sh 0 cwup_cifar ws run cwup_levels --dataset cifar10 --zoo results/zoo_cifar
scripts/remote/launch.sh 1 cwup_mnist ws run cwup_levels --zoo results/zoo_gpu
scripts/remote/status.sh cwup_cifar cwup_mnist   # running, done, or failed (exit code)
scripts/remote/fetch.sh results/cwup cwup        # .md and .json into results/remote/cwup/
```

- `launch.sh GPU NAME COMMAND...` returns at once. The log is `~/logs/NAME.log`, and the command's
  real exit code is written to `~/logs/NAME.status` when it ends.
- `status.sh` exits 0 when every named run has finished, 1 while any is running and 2 if the host
  is unreachable, so a loop such as `until scripts/remote/status.sh a b; do sleep 90; done` waits
  without mistaking a dropped connection for a finished run.
- `launch.sh` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so two runs can share a GPU.
- The remote machine needs the environment once, and again whenever `uv.lock` changes:
  `uv sync --extra gpu` in `WS_REMOTE_DIR` (never a plain `uv sync`, which removes the CUDA
  packages; see [getting started](getting-started.md#install)).
- `sync.sh` copies `pyproject.toml` and `uv.lock` but does not install anything.
