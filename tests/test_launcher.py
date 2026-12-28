"""The ``ws`` launcher: its registry matches the package, and --dataset is parsed correctly."""

import importlib
from pathlib import Path

import pytest

from weight_space.__main__ import COMMANDS, list_commands, split_dataset

ROOT = Path(__file__).resolve().parents[1] / "src" / "weight_space"


def test_every_registered_command_has_a_main() -> None:
    for module, _, _ in COMMANDS.values():
        assert callable(importlib.import_module(f"weight_space.{module}").main)


def test_every_experiment_module_is_registered() -> None:
    registered = {m for m, _, _ in COMMANDS.values()}
    on_disk = {f"experiments.{p.stem}" for p in (ROOT / "experiments").glob("*.py")}
    assert on_disk - {"experiments.__init__"} <= registered


@pytest.mark.parametrize(
    "args,dataset,rest",
    [
        (["--regime", "retrain"], None, ["--regime", "retrain"]),
        (["--dataset", "cifar10", "--k", "4"], "cifar10", ["--k", "4"]),
        (["--k", "4", "--dataset=fmnist"], "fmnist", ["--k", "4"]),
    ],
)
def test_dataset_is_removed_from_the_arguments(args, dataset, rest) -> None:
    assert split_dataset(args) == (dataset, rest)


def test_unknown_or_missing_dataset_is_rejected() -> None:
    with pytest.raises(SystemExit):
        split_dataset(["--dataset", "imagenet"])
    with pytest.raises(SystemExit):
        split_dataset(["--dataset"])


def test_list_shows_every_command() -> None:
    text = list_commands()
    assert all(name in text for name in COMMANDS)
