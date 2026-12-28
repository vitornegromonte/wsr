"""All source-seed x target-seed pairs for one size pair.

Entry (i, j) predicts target seed j's weights with source seed i's weights.
Diagonal entries (i == j) share an initialisation, so they show how much shared
init helps. Off-diagonal entries do not.

Weight MSE and cosine come from Gram matrices. Functional accuracy depends only
on the predicting (source) model, so it is computed once per row.
"""

from __future__ import annotations

import numpy as np

from weight_space.core.data import MnistSplits
from weight_space.core.evaluate import functional_accuracy
from weight_space.stats.bootstrap import per_seed_metrics


def pair_matrix(src: np.ndarray, tgt: np.ndarray, splits: MnistSplits) -> dict[str, np.ndarray]:
    """Return (K, K) arrays for weight_mse, cosine, and test_accuracy (per source row)."""
    a = src.astype(np.float64)
    b = tgt.astype(np.float64)
    p = a.shape[1]
    na = (a * a).sum(1)
    nb = (b * b).sum(1)
    dot = a @ b.T
    mse = (na[:, None] + nb[None, :] - 2 * dot) / p
    cos = dot / (np.sqrt(na)[:, None] * np.sqrt(nb)[None, :] + 1e-12)
    acc = functional_accuracy(src, splits.x_test, splits.y_test)
    return {
        "weight_mse": np.maximum(mse, 0.0),
        "cosine": cos,
        "test_accuracy": np.repeat(acc[:, None], src.shape[0], axis=1),
    }


def summarise_matrix(mat: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Mean over diagonal (shared init) and off-diagonal (different init) entries."""
    k = next(iter(mat.values())).shape[0]
    diag = np.eye(k, dtype=bool)
    out: dict[str, dict[str, float]] = {}
    for name, m in mat.items():
        out[name] = {
            "diag_mean": float(m[diag].mean()),
            "offdiag_mean": float(m[~diag].mean()),
        }
    return out


def check_consistency(src: np.ndarray, tgt: np.ndarray, splits: MnistSplits) -> float:
    """Max abs difference between the Gram-based matrix and the direct computation.

    Used in tests against a small sample to guard the algebra.
    """
    mat = pair_matrix(src, tgt, splits)
    direct = per_seed_metrics(np.repeat(src[:1], tgt.shape[0], axis=0), tgt, splits)
    return float(np.max(np.abs(mat["weight_mse"][0] - direct["weight_mse"])))
