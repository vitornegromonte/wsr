"""Hidden-unit permutation alignment for the one-hidden-layer MLP.

Two networks that differ only by a reordering of their hidden units compute the
same function. Before computing residuals, each target model is permuted so its
hidden units line up with the source model's units. The matching is a
Hungarian assignment on the distance between incoming weight vectors.

Only the hidden layer is permuted: its incoming kernel columns and bias, and the
matching rows of the output kernel. Output units are fixed by the class labels.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment

from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten

_, _UNRAVEL = flatten(init_params(jax.random.key(0), DEFAULT_HIDDEN))


def hidden_permutation(src_kernel: np.ndarray, tgt_kernel: np.ndarray) -> np.ndarray:
    """Permutation ``perm`` such that ``tgt_kernel[:, perm]`` best matches ``src_kernel``.

    Both kernels have shape (input, hidden). Distance is squared Euclidean between
    each source unit's incoming weights and each target unit's incoming weights.
    """
    cost = (
        (src_kernel.T**2).sum(1)[:, None]
        + (tgt_kernel.T**2).sum(1)[None, :]
        - 2 * src_kernel.T @ tgt_kernel
    )
    _, col = linear_sum_assignment(cost)
    return col


def permute_hidden(params: dict, perm: np.ndarray) -> dict:
    """Reorder the hidden units of a parameter pytree."""
    d0, d1 = params["Dense_0"], params["Dense_1"]
    return {
        "Dense_0": {"kernel": d0["kernel"][:, perm], "bias": d0["bias"][perm]},
        "Dense_1": {"kernel": d1["kernel"][perm, :], "bias": d1["bias"]},
    }


def align_flat(src_flat: np.ndarray, tgt_flat: np.ndarray) -> np.ndarray:
    """Align one target model to one source model. Both are flat weight vectors."""
    src = _UNRAVEL(jnp.asarray(src_flat))
    tgt = _UNRAVEL(jnp.asarray(tgt_flat))
    perm = hidden_permutation(
        np.asarray(src["Dense_0"]["kernel"]), np.asarray(tgt["Dense_0"]["kernel"])
    )
    aligned = permute_hidden(jax.tree_util.tree_map(np.asarray, tgt), perm)
    return np.asarray(flatten(aligned)[0])


def align_zoo(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Align every target model to the source model with the same seed (row-wise)."""
    return np.stack([align_flat(s, t) for s, t in zip(src, tgt, strict=True)])
