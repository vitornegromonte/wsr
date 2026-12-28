import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from weight_space.core.data import DENSE_SIZES, SIZES, nested_indices, subset_indices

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
        subset_indices(12_500, 0)


def test_dense_grid_is_nested() -> None:
    for small, large in zip(DENSE_SIZES[:-1], DENSE_SIZES[1:], strict=True):
        assert set(subset_indices(small, 5)) <= set(subset_indices(large, 5))
    assert set(SIZES) <= set(DENSE_SIZES)


def test_cifar_standardisation_is_accurate(tmp_path, monkeypatch) -> None:
    # Regression test: float32 accumulation over millions of values gave a wrong mean.
    from weight_space.core.data import load_cifar10

    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(2000, 32, 32, 3), dtype=np.uint8)
    np.savez(
        tmp_path / "cifar10.npz",
        x_train=x,
        y_train=np.zeros(2000, np.int64),
        x_test=x[:100],
        y_test=np.zeros(100, np.int64),
    )
    s = load_cifar10(tmp_path)
    per_channel = s.x_train.reshape(-1, 3)
    np.testing.assert_allclose(per_channel.mean(0), 0.0, atol=1e-3)
    np.testing.assert_allclose(per_channel.std(0), 1.0, atol=1e-3)
