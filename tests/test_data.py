import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from weight_space.data import SIZES, nested_indices, subset_indices

seeds = st.integers(min_value=0, max_value=2**31 - 1)


@settings(max_examples=25, deadline=None)
@given(seed=seeds)
def test_subsets_are_nested_for_any_seed(seed: int) -> None:
    for small, large in zip(SIZES[:-1], SIZES[1:], strict=True):
        assert set(subset_indices(small, seed)) <= set(subset_indices(large, seed))


@settings(max_examples=25, deadline=None)
@given(seed=seeds, n=st.sampled_from(SIZES))
def test_subset_has_exact_size_and_unique_valid_indices(seed: int, n: int) -> None:
    idx = subset_indices(n, seed)
    assert idx.shape == (n,)
    assert len(np.unique(idx)) == n
    assert idx.min() >= 0 and idx.max() < 60_000


@settings(max_examples=25, deadline=None)
@given(seed=seeds)
def test_full_pool_is_a_permutation(seed: int) -> None:
    perm = nested_indices(seed, pool_size=1_000)
    assert np.array_equal(np.sort(perm), np.arange(1_000))


def test_same_seed_is_deterministic() -> None:
    assert np.array_equal(subset_indices(10_000, 7), subset_indices(10_000, 7))


def test_different_seeds_give_different_subsets() -> None:
    assert not np.array_equal(subset_indices(10_000, 0), subset_indices(10_000, 1))


def test_unknown_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        subset_indices(15_000, 0)
