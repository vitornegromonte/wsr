"""Command-line launcher: list the experiments and run one with a chosen dataset.

    uv run ws list
    uv run ws run cwup_levels --dataset cifar10 --regime retrain --zoo results/zoo_cifar
    uv run ws run train_zoo --dataset fmnist --seeds 50 --out results/zoo_fmnist

``--dataset`` must be known before any ``weight_space`` module is imported, because the dataset
fixes module-level constants (input size, training-set sizes). The launcher therefore sets
``WS_DATASET`` first and imports the module afterwards. Running a module directly with
``python -m weight_space.experiments.<name>`` still works and reads ``WS_DATASET``.
"""

from __future__ import annotations

import importlib
import os
import sys

DATASETS = ("mnist", "fmnist", "cifar10")

# name: (module, experiments in docs/experiments, one-line description)
COMMANDS: dict[str, tuple[str, str, str]] = {
    "prepare_cifar10": ("core.prepare_cifar10", "", "download and verify CIFAR-10"),
    "train_zoo": ("training.train_zoo", "E1, E4", "train a zoo of MLPs at several data sizes"),
    "main_pair": ("experiments.main_pair", "E2, E5, E13", "every size pair: baselines, regressor"),
    "shrinkage": ("experiments.shrinkage", "E3", "residual shrinkage"),
    "unit": ("experiments.unit", "E6", "per-unit regressor"),
    "variant_arms": ("experiments.variant_arms", "E7, E10", "functional loss, size input, teacher"),
    "learning_curve": ("experiments.learning_curve", "E8", "learning curve over training seeds"),
    "controls": ("experiments.controls", "E9", "fine-tuning controls"),
    "sweep": ("experiments.sweep", "E11", "sweep with clean seed splits"),
    "tuned_baseline": ("experiments.tuned_baseline", "E11", "tuned fine-tuning baseline"),
    "warm_start": ("experiments.warm_start", "E12, E15", "prediction as a warm start"),
    "diagnostics": ("experiments.diagnostics", "E14", "interpolation, noise, data budget"),
    "size_history": ("experiments.size_history", "E16", "history along the size axis"),
    "specificity": ("experiments.specificity", "E17", "seed-specificity of predictions"),
    "continuation": ("experiments.continuation", "E18", "continuation targets"),
    "gradient_field": ("experiments.gradient_field", "E19", "gradient alignment and ablations"),
    "transfer": ("experiments.transfer", "E19", "MNIST to Fashion-MNIST transfer"),
    "nino_style": ("experiments.nino_style", "E20", "NiNo-style periodic jumps"),
    "cwup_levels": ("experiments.cwup_levels", "E21, E22", "CWUP levels, losses and controls"),
    "cwup_tuning": ("experiments.cwup_tuning", "E23, E24", "held-out tuning, budget sweep"),
    "functional_floor": ("experiments.functional_floor", "", "accuracy of averaged targets"),
    "cwup_transfer": ("experiments.cwup_transfer", "", "CWUP transfer, MNIST to Fashion"),
}

USAGE = """usage: ws list
       ws run NAME [--dataset {mnist,fmnist,cifar10}] [ARGS...]
       ws run NAME --help"""


def list_commands() -> str:
    width = max(map(len, COMMANDS))
    lines = [f"{'name':<{width}}  {'experiments':<11}  description"]
    for name, (_, exps, desc) in COMMANDS.items():
        lines.append(f"{name:<{width}}  {exps:<11}  {desc}")
    return "\n".join(lines)


def split_dataset(args: list[str]) -> tuple[str | None, list[str]]:
    """Remove ``--dataset X`` or ``--dataset=X`` from ``args``; return (dataset, the rest)."""
    rest, dataset = [], None
    it = iter(args)
    for a in it:
        if a == "--dataset":
            dataset = next(it, None)
            if dataset is None:
                raise SystemExit("--dataset needs a value")
        elif a.startswith("--dataset="):
            dataset = a.split("=", 1)[1]
        else:
            rest.append(a)
    if dataset is not None and dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {dataset!r}; choose from {', '.join(DATASETS)}")
    return dataset, rest


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return
    if argv[0] == "list":
        print(list_commands())
        return
    if argv[0] != "run" or len(argv) < 2:
        raise SystemExit(USAGE)
    name = argv[1]
    if name not in COMMANDS:
        raise SystemExit(f"unknown command {name!r}; see `ws list`")
    dataset, rest = split_dataset(argv[2:])
    if dataset is not None:
        os.environ["WS_DATASET"] = dataset
    module = importlib.import_module(f"weight_space.{COMMANDS[name][0]}")
    sys.argv = [f"ws run {name}", *rest]
    module.main()


if __name__ == "__main__":
    main()
