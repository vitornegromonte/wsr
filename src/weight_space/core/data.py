"""Dataset loading and nested training subsets.

The default dataset is MNIST: the training pool is the official 60k training
split and the 10k official test split is the fixed evaluation set. Setting
``WS_DATASET=cifar10`` selects CIFAR-10 instead (50k pool, 10k test), through
``weight_space.core.config``. Subsets are built from a single permutation, so the 10k
subset is always contained in the 20k subset, and so on.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path
from typing import NamedTuple

import numpy as np
from jaxtyping import Float, Int

from weight_space.core.config import DATASET, DENSE_SIZES, INPUT_DIM, POOL, SIZES

__all__ = ["DENSE_SIZES", "SIZES", "MnistSplits", "load_dataset", "load_fmnist", "load_mnist"]

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DEFAULT_CACHE = Path("data")


class MnistSplits(NamedTuple):
    """Flat float32 inputs and int labels. Used for every dataset, despite the name."""

    x_train: Float[np.ndarray, "n_train d"]
    y_train: Int[np.ndarray, " n_train"]
    x_test: Float[np.ndarray, "n_test d"]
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
        x_train = f["x_train"].reshape(-1, INPUT_DIM).astype(np.float32) / 255.0
        x_test = f["x_test"].reshape(-1, INPUT_DIM).astype(np.float32) / 255.0
        y_train = f["y_train"].astype(np.int32)
        y_test = f["y_test"].astype(np.int32)
    return MnistSplits(x_train, y_train, x_test, y_test)


def load_cifar10(cache_dir: Path = DEFAULT_CACHE) -> MnistSplits:
    """CIFAR-10 as flat float32, standardised per channel with training statistics.

    Reads ``cifar10.npz`` written by ``weight_space.core.prepare_cifar10``.
    """
    path = cache_dir / "cifar10.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run `python -m weight_space.core.prepare_cifar10` first"
        )
    with np.load(path) as f:
        x_train = f["x_train"].astype(np.float32) / 255.0  # (N, 32, 32, 3)
        x_test = f["x_test"].astype(np.float32) / 255.0
        y_train = f["y_train"].astype(np.int32)
        y_test = f["y_test"].astype(np.int32)
    # Statistics in float64: a float32 running sum over ~51M values per channel loses precision.
    mean = x_train.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = (x_train.std(axis=(0, 1, 2), dtype=np.float64) + 1e-8).astype(np.float32)
    x_train = ((x_train - mean) / std).reshape(len(x_train), -1)
    x_test = ((x_test - mean) / std).reshape(len(x_test), -1)
    return MnistSplits(x_train, y_train, x_test, y_test)


FMNIST_BASE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
FMNIST_FILES = {
    "x_train": ("train-images-idx3-ubyte.gz", 2051, 60_000),
    "y_train": ("train-labels-idx1-ubyte.gz", 2049, 60_000),
    "x_test": ("t10k-images-idx3-ubyte.gz", 2051, 10_000),
    "y_test": ("t10k-labels-idx1-ubyte.gz", 2049, 10_000),
}


def parse_idx(raw: bytes, magic: int, count: int) -> np.ndarray:
    """Parse an IDX file (the format Fashion-MNIST ships in), checking the header strictly.

    IDX is plain numbers, with no code and no pickling, but the file is downloaded data, so
    the magic number, the item count and the total length are all verified.
    """
    if len(raw) < 8:
        raise ValueError("IDX data too short")
    got_magic, got_count = struct.unpack(">II", raw[:8])
    if got_magic != magic or got_count != count:
        raise ValueError(f"unexpected IDX header: magic={got_magic}, count={got_count}")
    if magic == 2051:  # images: rows, columns follow
        rows, cols = struct.unpack(">II", raw[8:16])
        if (rows, cols) != (28, 28) or len(raw) != 16 + count * 28 * 28:
            raise ValueError("unexpected IDX image shape or length")
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, 28 * 28)
    if len(raw) != 8 + count:
        raise ValueError("unexpected IDX label length")
    return np.frombuffer(raw, dtype=np.uint8, offset=8)


def load_fmnist(cache_dir: Path = DEFAULT_CACHE) -> MnistSplits:
    """Fashion-MNIST as flat float32 pixels in [0, 1], cached under ``cache_dir/fmnist``."""
    folder = cache_dir / "fmnist"
    out = {}
    for key, (name, magic, count) in FMNIST_FILES.items():
        path = folder / name
        if not path.exists():
            _download(FMNIST_BASE + name, path)
        out[key] = parse_idx(gzip.decompress(path.read_bytes()), magic, count)
    return MnistSplits(
        out["x_train"].astype(np.float32) / 255.0,
        out["y_train"].astype(np.int32),
        out["x_test"].astype(np.float32) / 255.0,
        out["y_test"].astype(np.int32),
    )


def load_dataset(cache_dir: Path = DEFAULT_CACHE) -> MnistSplits:
    """Load the dataset selected by ``WS_DATASET`` (MNIST by default)."""
    if DATASET == "cifar10":
        return load_cifar10(cache_dir)
    if DATASET == "fmnist":
        return load_fmnist(cache_dir)
    return load_mnist(cache_dir)


def nested_indices(seed: int, pool_size: int = POOL) -> np.ndarray:
    """A single permutation of the pool; prefixes of it give the nested subsets."""
    return np.random.default_rng(seed).permutation(pool_size)


def subset_indices(n: int, seed: int) -> np.ndarray:
    """Indices of the size-n subset for this seed. Nested across sizes by construction."""
    if n not in DENSE_SIZES:
        raise ValueError(f"n={n} is not one of the configured sizes {DENSE_SIZES}")
    return nested_indices(seed)[:n]


def take_subset(
    splits: MnistSplits, n: int, seed: int
) -> tuple[Float[np.ndarray, "n d"], Int[np.ndarray, " n"]]:
    idx = subset_indices(n, seed)
    return splits.x_train[idx], splits.y_train[idx]
