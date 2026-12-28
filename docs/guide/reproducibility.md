# Reproducibility

- **Versions** are pinned in `uv.lock` (jax 0.12.1, flax 0.12.12, optax 0.2.9, Python 3.12). The
  GPU runs used the `gpu` extra: jax-cuda12-plugin 0.12.1 with the CUDA 12.9 libraries pinned in
  the lock, on NVIDIA driver 595.
- **Seeds**: zoo seeds are `0..49` (`0..199` for the 200-seed zoos, `1000..1049` for
  Fashion-MNIST); random-init seeds start at `10_000_000`; bootstrap and sampling use fixed
  generator seeds.
- **Not in the repository**: trained zoo weights (`results/**/zoo*/`) and the CIFAR-10 archive
  (`data/cifar10.npz`). Regenerate them with the commands in
  [getting started](getting-started.md). CPU and GPU zoos agree to within 0.01 accuracy points
  but are not bit-identical.
- **Archived results**: the tables behind every reported number are in `results/cpu/` (local
  CPU runs), `results/gpu/` (the first GPU run of E2) and `results/remote/` (everything later,
  run on a 2-GPU workstation). Logs are not versioned.
- **Commands**: each entry of the [experiment log](../experiments/README.md) gives the options of
  its runs. Remote runs follow the workflow in
  [running experiments](running-experiments.md#on-a-remote-gpu-machine).
- **Method changes that affect comparability** are listed at the end of the
  [experiment log](../experiments/README.md#method-changes-that-affect-comparability).

## Renamed modules

The package was reorganised into layers after E24. Commands in older notes map as follows:

| before | now |
|---|---|
| `weight_space.run_experiment` | `ws run main_pair` |
| `weight_space.unit_experiment` | `ws run unit` |
| `weight_space.variants_experiment` | `ws run variant_arms` |
| `weight_space.controls_experiment`, `sweep_experiment`, `tuned_baseline_experiment` | `ws run controls`, `sweep`, `tuned_baseline` |
| `weight_space.h6_experiment` | `ws run warm_start` |
| `weight_space.diagnostics_experiment` | `ws run diagnostics` |
| `weight_space.trajectory_experiment` | `ws run size_history` |
| `weight_space.specificity_experiment`, `continuation_experiment` | `ws run specificity`, `continuation` |
| `weight_space.continuation_tests`, `transfer_test` | `ws run gradient_field`, `transfer` |
| `weight_space.nino_style_experiment` | `ws run nino_style` |
| `weight_space.cwup_experiment`, `cwup_tuning` | `ws run cwup_levels`, `cwup_tuning` |
| `weight_space.train_zoo`, `shrinkage`, `learning_curve`, `prepare_cifar10` | `ws run train_zoo`, `shrinkage`, `learning_curve`, `prepare_cifar10` |
| `WS_DATASET=cifar10 python -m ...` | `ws run NAME --dataset cifar10` (the variable still works) |
| `results_remote/`, `results_gpu/` | `results/remote/`, `results/gpu/` |
| `results/results.md` and other local tables | `results/cpu/` |
