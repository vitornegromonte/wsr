"""Small MLP used for every model in the zoo."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import flax.linen as nn
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PyTree

from weight_space.core.config import INPUT_DIM

NUM_CLASSES = 10
DEFAULT_HIDDEN: tuple[int, ...] = (64,)


class MLP(nn.Module):
    hidden: Sequence[int] = DEFAULT_HIDDEN
    num_classes: int = NUM_CLASSES

    @nn.compact
    def __call__(self, x: Float[Array, "batch 784"]) -> Float[Array, "batch 10"]:
        for width in self.hidden:
            x = nn.relu(nn.Dense(width)(x))
        return nn.Dense(self.num_classes)(x)


def init_params(key: jax.Array, hidden: Sequence[int] = DEFAULT_HIDDEN) -> PyTree:
    """Initialise an MLP's parameter pytree from a PRNG key."""
    model = MLP(hidden=tuple(hidden))
    dummy = jnp.zeros((1, INPUT_DIM), dtype=jnp.float32)
    return model.init(key, dummy)["params"]


def apply(
    params: PyTree, x: Float[Array, "batch 784"], hidden: Sequence[int] = DEFAULT_HIDDEN
) -> Float[Array, "batch 10"]:
    # Flax's stubs type apply() loosely; without mutable collections it returns the array.
    return cast(Array, MLP(hidden=tuple(hidden)).apply({"params": params}, x))


def count_params(params: PyTree) -> int:
    return sum(leaf.size for leaf in jax.tree_util.tree_leaves(params))
