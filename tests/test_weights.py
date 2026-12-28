import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from weight_space.core.models import apply, count_params, init_params
from weight_space.core.weights import batched_flatten, flat_apply, flat_dim, flatten, unflatten

hidden_configs = st.lists(st.integers(min_value=1, max_value=48), min_size=1, max_size=2)
seeds = st.integers(min_value=0, max_value=2**16)


@settings(max_examples=8, deadline=None)
@given(hidden=hidden_configs, seed=seeds)
def test_flatten_unflatten_round_trip(hidden: list[int], seed: int) -> None:
    params = init_params(jax.random.key(seed), hidden)
    flat, unravel = flatten(params)
    restored = unflatten(flat, unravel)
    for a, b in zip(
        jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(restored), strict=True
    ):
        assert jnp.array_equal(a, b)


@settings(max_examples=8, deadline=None)
@given(hidden=hidden_configs, seed=seeds)
def test_flat_length_equals_param_count(hidden: list[int], seed: int) -> None:
    params = init_params(jax.random.key(seed), hidden)
    flat, _ = flatten(params)
    assert flat.shape == (count_params(params),)
    assert flat_dim(params) == count_params(params)


@settings(max_examples=4, deadline=None)
@given(hidden=hidden_configs, seed=seeds)
def test_flat_forward_matches_pytree_forward(hidden: list[int], seed: int) -> None:
    params = init_params(jax.random.key(seed), hidden)
    flat, unravel = flatten(params)
    x = jax.random.normal(jax.random.key(seed + 1), (5, 784))
    np.testing.assert_allclose(
        flat_apply(flat, x, unravel, hidden),
        apply(params, x, hidden),
        rtol=1e-6,
        atol=1e-6,
    )


def test_batched_flatten_stacks_models() -> None:
    keys = jax.random.split(jax.random.key(0), 4)
    stacked = jax.vmap(lambda k: init_params(k))(keys)
    flat = batched_flatten(stacked)
    assert flat.shape == (4, 50_890)
    # Each row must equal the flattening of the corresponding single model.
    single, _ = flatten(init_params(keys[2]))
    np.testing.assert_allclose(flat[2], single, rtol=0, atol=0)
