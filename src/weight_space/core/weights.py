"""Conversions between MLP parameter pytrees and flat weight vectors.

The regressor works on flat vectors; evaluation needs the pytree back to run the
network. ``ravel_pytree`` gives a deterministic ordering (sorted dict keys), so
the same architecture always maps to the same coordinate layout.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, PyTree

from weight_space.core.models import DEFAULT_HIDDEN, apply, init_params


def flatten(params: PyTree) -> tuple[Float[Array, " p"], Callable[[Array], PyTree]]:
    """Return the flat weight vector and a function that restores the pytree."""
    flat, unravel = ravel_pytree(params)
    return flat, unravel


def unflatten(flat: Float[Array, " p"], unravel: Callable[[Array], PyTree]) -> PyTree:
    return unravel(flat)


def flat_apply(
    flat: Float[Array, " p"],
    x: Float[Array, "batch 784"],
    unravel: Callable[[Array], PyTree],
    hidden: Sequence[int],
) -> Float[Array, "batch 10"]:
    """Run the network whose weights are given as a flat vector."""
    return apply(unravel(flat), x, hidden=hidden)


def batched_flatten(params: PyTree) -> Float[Array, "models p"]:
    """Flatten a pytree whose leaves carry a leading model axis (from vmap training)."""
    return jax.vmap(lambda p: ravel_pytree(p)[0])(params)


def flat_dim(params: PyTree) -> int:
    return int(jnp.size(ravel_pytree(params)[0]))


# Restores the default architecture's pytree from a flat vector. Every model in the zoo has this
# architecture, so one shared function serves the whole package.
_, UNRAVEL = ravel_pytree(init_params(jax.random.key(0), DEFAULT_HIDDEN))
