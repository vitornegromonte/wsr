"""Target networks for the two regimes of the CWUP experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import MnistSplits
from weight_space.core.evaluate import load_zoo
from weight_space.training.finetune import continue_models

Regime = Literal["retrain", "continuation"]
REGIMES: tuple[Regime, ...] = ("retrain", "continuation")


def load_targets(
    regime: str, zoo: Path, src: np.ndarray, seeds: np.ndarray, splits: MnistSplits, k: int
) -> np.ndarray:
    """``retrain``: the zoo's independent runs at the large size. ``continuation``: each source
    trained ``k`` more steps on the large set."""
    if regime == "retrain":
        return load_zoo(zoo, HEADLINE[1])[0]
    if regime == "continuation":
        return continue_models(
            src, seeds, splits.x_train, splits.y_train, splits.x_test, splits.y_test, k
        )
    raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
