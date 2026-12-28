"""Metrics and baselines for predicting target-size weights from source-size weights.

Metrics
- weight MSE and cosine similarity between predicted and true flat weights.
- functional test accuracy: run the predicted network on the MNIST test set.
  This matters because different weight vectors can compute the same function.

Baselines
- identity: predict the source weights unchanged.
- ridge: linear map from source to target weights, fit in dual form (kernel
  ridge with a linear kernel). With ~50 models per size this is cheap and avoids
  a PCA step.

Models are split by seed, not by pair, so no seed appears on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from weight_space.core.align import align_zoo
from weight_space.core.data import MnistSplits
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flat_apply, flatten
from weight_space.predictors.regressor import fit_regressor

_, UNRAVEL = flatten(init_params(jax.random.key(0), DEFAULT_HIDDEN))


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


def identity_baseline(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Predict each target as its own source weights (same seed)."""
    return source.copy()


def ridge_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 1e-3,
) -> np.ndarray:
    """Linear map from source to target weights via dual ridge regression."""
    x_mean = x_train.mean(0)
    y_mean = y_train.mean(0)
    xc = x_train - x_mean
    yc = y_train - y_mean
    gram = xc @ xc.T
    scale = np.trace(gram) / gram.shape[0]
    dual = np.linalg.solve(gram + alpha * scale * np.eye(gram.shape[0]), yc)
    # Project test points through the training kernel: (n_test, n_train) @ (n_train, p).
    return ((x_test - x_mean) @ xc.T) @ dual + y_mean


def ridge_baseline(
    source: np.ndarray,
    target: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    alpha: float = 1e-3,
) -> np.ndarray:
    return ridge_fit_predict(source[train_idx], target[train_idx], source[test_idx], alpha)


def load_zoo(path: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path / f"size_{n}.npz") as f:
        return f["weights"], f["test_acc"]


def evaluate_pair(
    zoo_dir: Path,
    src_n: int,
    tgt_n: int,
    splits: MnistSplits,
    ridge_alpha: float = 1e-3,
    align: bool = False,
) -> dict[str, Metrics]:
    src, _ = load_zoo(zoo_dir, src_n)
    tgt, _ = load_zoo(zoo_dir, tgt_n)
    if src.shape != tgt.shape:
        raise ValueError("source and target zoos must share seeds and architecture")
    if align:
        # Same permutation as the bootstrap and mean-shift paths, so all metrics agree.
        tgt = align_zoo(src, tgt)
    train_idx, test_idx = split_by_seed(src.shape[0])
    truth = tgt[test_idx]
    # Learn the residual (target - source): with shared init, the source already
    # carries most of the target, so the models only need to predict the change.
    delta_train = tgt[train_idx] - src[train_idx]
    src_test = src[test_idx]
    ridge_pred = src_test + ridge_fit_predict(
        src[train_idx], delta_train, src_test, alpha=ridge_alpha
    )
    reg = fit_regressor(src[train_idx], delta_train)
    regressor_pred = src_test + reg.predict(src_test)
    return {
        "identity": score(identity_baseline(src_test, truth), truth, splits),
        "ridge": score(ridge_pred, truth, splits),
        "regressor": score(regressor_pred, truth, splits),
    }
