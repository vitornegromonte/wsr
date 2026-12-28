import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from weight_space.core.align import align_flat, hidden_permutation, permute_hidden
from weight_space.core.models import DEFAULT_HIDDEN, apply, init_params
from weight_space.core.weights import flatten


def _model(seed: int):
    return init_params(jax.random.key(seed), DEFAULT_HIDDEN)


@settings(max_examples=8, deadline=None)
@given(seed=st.integers(0, 2**16))
def test_permuting_hidden_units_preserves_outputs(seed: int) -> None:
    params = _model(seed)
    perm = np.random.default_rng(seed).permutation(DEFAULT_HIDDEN[0])
    permuted = permute_hidden(jax.tree_util.tree_map(np.asarray, params), perm)
    x = jax.random.normal(jax.random.key(seed + 1), (16, 784))
    np.testing.assert_allclose(
        apply(permuted, x, DEFAULT_HIDDEN), apply(params, x, DEFAULT_HIDDEN), rtol=1e-5, atol=1e-5
    )


@settings(max_examples=8, deadline=None)
@given(seed=st.integers(0, 2**16))
def test_alignment_recovers_a_permuted_copy(seed: int) -> None:
    params = jax.tree_util.tree_map(np.asarray, _model(seed))
    perm = np.random.default_rng(seed + 7).permutation(DEFAULT_HIDDEN[0])
    scrambled = permute_hidden(params, perm)
    src_flat = np.asarray(flatten(params)[0])
    aligned = align_flat(src_flat, np.asarray(flatten(scrambled)[0]))
    np.testing.assert_allclose(aligned, src_flat, rtol=0, atol=1e-6)


def test_alignment_keeps_the_function_of_the_target() -> None:
    src = jax.tree_util.tree_map(np.asarray, _model(1))
    tgt = jax.tree_util.tree_map(np.asarray, _model(2))
    tgt_flat = np.asarray(flatten(tgt)[0])
    aligned = align_flat(np.asarray(flatten(src)[0]), tgt_flat)
    _, unravel = flatten(tgt)
    x = jax.random.normal(jax.random.key(9), (32, 784))
    np.testing.assert_allclose(
        apply(unravel(jnp.asarray(aligned)), x, DEFAULT_HIDDEN),
        apply(tgt, x, DEFAULT_HIDDEN),
        rtol=1e-5,
        atol=1e-5,
    )
    # Alignment should move units toward the source: the matched kernel is closer.
    before = np.sum((src["Dense_0"]["kernel"] - tgt["Dense_0"]["kernel"]) ** 2)
    after = np.sum(
        (src["Dense_0"]["kernel"] - unravel(jnp.asarray(aligned))["Dense_0"]["kernel"]) ** 2
    )
    assert after <= before + 1e-6


def test_hidden_permutation_is_a_permutation() -> None:
    rng = np.random.default_rng(0)
    perm = hidden_permutation(rng.normal(size=(20, 64)), rng.normal(size=(20, 64)))
    assert np.array_equal(np.sort(perm), np.arange(64))
