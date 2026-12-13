"""MNIST loading and nested training subsets.

The training pool is the official 60k MNIST training split. Subsets are built
from a single permutation, so the 10k subset is always contained in the 20k
subset, and so on. The 10k official test split is the fixed evaluation set.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import NamedTuple

import numpy as np
from jaxtyping import Float, Int

SIZES: tuple[int, ...] = (10_000, 20_000, 30_000, 40_000, 60_000)
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DEFAULT_CACHE = Path("data")


class MnistSplits(NamedTuple):
    x_train: Float[np.ndarray, "n_train 784"]
    y_train: Int[np.ndarray, " n_train"]
    x_test: Float[np.ndarray, "n_test 784"]
    y_test: Int[np.ndarray, " n_test"]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        out.write(resp.read())
    tmp.rename(dest)


def load_mnist(cache_dir: Path = DEFAULT_CACHE) -> MnistSplits:
    """Return MNIST as flat float32 pixels in [0, 1]."""
    path = cache_dir / "mnist.npz"
    if not path.exists():
        _download(MNIST_URL, path)
    with np.load(path) as f:
        x_train = f["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
        x_test = f["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
        y_train = f["y_train"].astype(np.int32)
        y_test = f["y_test"].astype(np.int32)
    return MnistSplits(x_train, y_train, x_test, y_test)


def nested_indices(seed: int, pool_size: int = 60_000) -> np.ndarray:
    """A single permutation of the pool; prefixes of it give the nested subsets."""
    return np.random.default_rng(seed).permutation(pool_size)


def subset_indices(n: int, seed: int) -> np.ndarray:
    """Indices of the size-n subset for this seed. Nested across sizes by construction."""
    if n not in SIZES:
        raise ValueError(f"n={n} is not one of the configured sizes {SIZES}")
    return nested_indices(seed)[:n]


def take_subset(
    splits: MnistSplits, n: int, seed: int
) -> tuple[Float[np.ndarray, "n 784"], Int[np.ndarray, " n"]]:
    idx = subset_indices(n, seed)
    return splits.x_train[idx], splits.y_train[idx]
