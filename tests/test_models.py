import jax
import jax.numpy as jnp
from hypothesis import given, settings
from hypothesis import strategies as st

from weight_space.core.models import INPUT_DIM, NUM_CLASSES, apply, count_params, init_params


def test_default_param_count() -> None:
    # 784*64 + 64 + 64*10 + 10
    params = init_params(jax.random.key(0))
    assert count_params(params) == 50_890


@settings(max_examples=10, deadline=None)
@given(batch=st.integers(min_value=1, max_value=64), seed=st.integers(0, 2**16))
def test_output_shape(batch: int, seed: int) -> None:
    params = init_params(jax.random.key(seed))
    x = jnp.ones((batch, INPUT_DIM), dtype=jnp.float32)
    out = apply(params, x)
    assert out.shape == (batch, NUM_CLASSES)


def test_same_key_gives_same_params() -> None:
    a = init_params(jax.random.key(3))
    b = init_params(jax.random.key(3))
    assert all(
        jnp.array_equal(x, y)
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True)
    )
