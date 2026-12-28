"""Floors and reference points for the source -> target prediction task.

- random_init: fresh random init at the target architecture, averaged over
  several initialisations (keys disjoint from the zoo's seeds).
- cross_seed_floor: predict a target model with a *different* seed's target
  model. Same size and distribution, no link to the source. This is the noise
  floor between two equally good models.
- mean_shift: predict source + mean(delta) over training seeds. No learning.
- identity: predict the source weights unchanged.
- ridge: linear map from source to target weights, fit in dual form (kernel
  ridge with a linear kernel). With ~50 models per size this is cheap and avoids
  a PCA step.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import jax
import numpy as np

from weight_space.core.align import align_zoo
from weight_space.core.data import MnistSplits
from weight_space.core.evaluate import Metrics, functional_accuracy, load_zoo, score, split_by_seed
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.predictors.regressor import fit_regressor

RANDOM_INIT_OFFSET = 10_000_000  # keeps random-init keys disjoint from zoo seeds


def random_init_flat(n_inits: int = 10) -> np.ndarray:
    """Flat weights of ``n_inits`` fresh random inits at the target architecture."""
    rows = []
    for i in range(n_inits):
        params = init_params(jax.random.key(RANDOM_INIT_OFFSET + i), DEFAULT_HIDDEN)
        rows.append(np.asarray(flatten(params)[0]))
    return np.stack(rows)


def random_init_baseline(
    truth: np.ndarray, splits: MnistSplits, n_inits: int = 10
) -> dict[str, float]:
    """Score each random init against every test target, then average over inits.

    Returns mean and sd across inits for weight MSE, cosine, and functional accuracy.
    """
    rand = random_init_flat(n_inits)
    per_init = []
    for r in rand:
        # Compare this one random model against every test target.
        pred = np.repeat(r[None], truth.shape[0], axis=0)
        m: Metrics = score(pred, truth, splits)
        per_init.append((m.weight_mse, m.cosine, m.test_accuracy))
    arr = np.asarray(per_init)
    return {
        "weight_mse_mean": float(arr[:, 0].mean()),
        "weight_mse_sd": float(arr[:, 0].std(ddof=1)),
        "cosine_mean": float(arr[:, 1].mean()),
        "cosine_sd": float(arr[:, 1].std(ddof=1)),
        "test_acc_mean": float(arr[:, 2].mean()),
        "test_acc_sd": float(arr[:, 2].std(ddof=1)),
    }


def cross_seed_floor(target: np.ndarray, splits: MnistSplits) -> Metrics:
    """Average score of predicting target_i with target_j for all i != j.

    ``target`` is the (K, P) matrix of target-size models for all seeds.
    """
    k, p = target.shape
    t = target.astype(np.float64)
    sq = (t * t).sum(1)
    dot = t @ t.T
    mse = (sq[:, None] + sq[None, :] - 2 * dot) / p  # entry (pred j, truth i)
    cos = dot / (np.sqrt(sq)[:, None] * np.sqrt(sq)[None, :] + 1e-12)
    off = ~np.eye(k, dtype=bool)
    # Accuracy depends only on the predicting model; each j predicts K-1 times.
    acc = functional_accuracy(target, splits.x_test, splits.y_test)
    return Metrics(
        weight_mse=float(np.maximum(mse, 0)[off].mean()),
        cosine=float(cos[off].mean()),
        test_accuracy=float(acc.mean()),
    )


def mean_shift_prediction(
    src: np.ndarray, tgt: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray
) -> np.ndarray:
    """source + mean training delta, applied to test sources."""
    mean_delta = (tgt[train_idx] - src[train_idx]).mean(axis=0)
    return src[test_idx] + mean_delta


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


def fit_predict_fn(
    method: str, src: np.ndarray, tgt: np.ndarray
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    delta = tgt - src

    def fit_predict(train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
        if method == "mean_shift":
            return mean_shift_prediction(src, tgt, train_idx, eval_idx)
        if method == "ridge":
            return src[eval_idx] + ridge_fit_predict(
                src[train_idx], delta[train_idx], src[eval_idx]
            )
        if method == "regressor":
            reg = fit_regressor(src[train_idx], delta[train_idx])
            return src[eval_idx] + reg.predict(src[eval_idx])
        raise ValueError(method)

    return fit_predict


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
