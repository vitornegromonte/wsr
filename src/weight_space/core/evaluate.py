"""Metrics and baselines for predicting target-size weights from source-size weights.

Metrics
- weight MSE and cosine similarity between predicted and true flat weights.
- functional test accuracy: run the predicted network on the MNIST test set.
  This matters because different weight vectors can compute the same function.

The identity and ridge baselines live in ``weight_space.predictors.baselines``.

Models are split by seed, not by pair, so no seed appears on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from weight_space.core.data import MnistSplits
from weight_space.core.models import DEFAULT_HIDDEN
from weight_space.core.weights import UNRAVEL, flat_apply


@dataclass(frozen=True)
class Metrics:
    weight_mse: float
    cosine: float
    test_accuracy: float


def _acc_one(w: Array, x: Array, y: Array) -> Array:
    logits = flat_apply(w, x, UNRAVEL, DEFAULT_HIDDEN)
    return (logits.argmax(-1) == y).mean()


CHUNK = 32  # models evaluated per vmapped call

# Compiled once; repeated calls with the same shapes reuse the cache.
_acc_batch = jax.jit(jax.vmap(_acc_one, in_axes=(0, None, None)))


def functional_accuracy(flat: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    """Test accuracy of each row of ``flat`` (shape (K, P)) as a network."""
    x = jnp.asarray(x_test)
    y = jnp.asarray(y_test)
    # Chunk rows so the vmapped hidden activations stay in memory.
    # Every chunk is padded to CHUNK rows so the compiled function never sees a new shape.
    out = []
    for i in range(0, flat.shape[0], CHUNK):
        block = flat[i : i + CHUNK]
        n = block.shape[0]
        if n < CHUNK:
            block = np.concatenate([block, np.zeros((CHUNK - n, block.shape[1]), block.dtype)])
        out.append(np.asarray(_acc_batch(jnp.asarray(block), x, y))[:n])
    return np.concatenate(out)


def score(pred: np.ndarray, true: np.ndarray, splits: MnistSplits) -> Metrics:
    """Compare predicted and true weights, both of shape (K, P)."""
    mse = float(np.mean((pred - true) ** 2))
    num = np.sum(pred * true, axis=1)
    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1) + 1e-12
    cos = float(np.mean(num / den))
    acc = float(np.mean(functional_accuracy(pred, splits.x_test, splits.y_test)))
    return Metrics(weight_mse=mse, cosine=cos, test_accuracy=acc)


def split_by_seed(k: int, train_frac: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    n_train = min(max(int(round(k * train_frac)), 1), k - 1)
    return np.arange(n_train), np.arange(n_train, k)


def load_zoo(path: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path / f"size_{n}.npz") as f:
        return f["weights"], f["test_acc"]
