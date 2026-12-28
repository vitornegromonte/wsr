"""Similarity and specificity metrics shared by the experiments."""

from __future__ import annotations

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity along the last axis (for 2-D inputs: between matching rows)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def own_other(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal entries and the mean of each row's off-diagonal entries."""
    k = matrix.shape[0]
    own = np.diag(matrix).copy()
    other = (matrix.sum(axis=1) - own) / (k - 1)
    return own, other


def residual_cosines(d_hat: np.ndarray, d_true: np.ndarray) -> np.ndarray:
    """K x K matrix of cos(d_hat_i, d_true_j)."""
    a, b = d_hat.astype(np.float64), d_true.astype(np.float64)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    return a @ b.T


def kl_matrix(pred_logits: np.ndarray, tgt_logits: np.ndarray) -> np.ndarray:
    """K x K matrix of mean-over-images KL(p_tgt_j || p_pred_i); logits are (K, N, C)."""

    def log_softmax(z):
        z = z.astype(np.float64)
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    lp_pred, lp_tgt = log_softmax(pred_logits), log_softmax(tgt_logits)
    p_tgt = np.exp(lp_tgt)
    n = pred_logits.shape[1]
    const = (p_tgt * lp_tgt).sum(axis=(1, 2)) / n  # (K,) over j
    cross = np.einsum("jxc,ixc->ij", p_tgt, lp_pred) / n
    return const[None, :] - cross
