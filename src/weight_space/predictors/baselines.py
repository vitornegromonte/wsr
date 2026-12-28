"""Floors and reference points for the source -> target prediction task.

- random_init: fresh random init at the target architecture, averaged over
  several initialisations (keys disjoint from the zoo's seeds).
- cross_seed_floor: predict a target model with a *different* seed's target
  model. Same size and distribution, no link to the source. This is the noise
  floor between two equally good models.
- mean_shift: predict source + mean(delta) over training seeds. No learning.
"""

from __future__ import annotations

import jax
import numpy as np

from weight_space.core.data import MnistSplits
from weight_space.core.evaluate import Metrics, functional_accuracy, score
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten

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
