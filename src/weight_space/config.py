"""Dataset configuration, selected by the ``WS_DATASET`` environment variable.

``mnist`` (default) reproduces every earlier result. ``fmnist`` (Fashion-MNIST) has the same
shapes as MNIST, so one architecture fits both. ``cifar10`` switches the
input size, the training pool, the size grid, and the headline pair. CIFAR-10 has
50k training images, so the 60k size does not exist there and the largest size is
50k.

The choice is made once at import time, because the network's input size is baked
into parameter shapes and into module-level constants elsewhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    input_dim: int
    pool: int
    sizes: tuple[int, ...]
    dense_sizes: tuple[int, ...]
    headline: tuple[int, int]


_CONFIGS = {
    "mnist": DatasetConfig(
        name="mnist",
        input_dim=784,
        pool=60_000,
        sizes=(10_000, 20_000, 30_000, 40_000, 60_000),
        dense_sizes=tuple(range(5_000, 60_001, 5_000)),
        headline=(10_000, 60_000),
    ),
    "fmnist": DatasetConfig(
        name="fmnist",
        input_dim=784,
        pool=60_000,
        sizes=(10_000, 20_000, 30_000, 40_000, 60_000),
        dense_sizes=tuple(range(5_000, 60_001, 5_000)),
        headline=(10_000, 60_000),
    ),
    "cifar10": DatasetConfig(
        name="cifar10",
        input_dim=3072,
        pool=50_000,
        sizes=(10_000, 20_000, 30_000, 40_000, 50_000),
        dense_sizes=tuple(range(5_000, 50_001, 5_000)),
        headline=(10_000, 50_000),
    ),
}

DATASET = os.environ.get("WS_DATASET", "mnist").lower()
if DATASET not in _CONFIGS:
    raise ValueError(f"WS_DATASET={DATASET!r}; expected one of {sorted(_CONFIGS)}")

CONFIG = _CONFIGS[DATASET]
INPUT_DIM = CONFIG.input_dim
POOL = CONFIG.pool
SIZES = CONFIG.sizes
DENSE_SIZES = CONFIG.dense_sizes
HEADLINE = CONFIG.headline
