import jax
import numpy as np

from weight_space.core.data import MnistSplits
from weight_space.core.models import init_params
from weight_space.core.weights import flat_dim
from weight_space.training.train_zoo import train_size


def _fake_splits(seed: int = 0) -> MnistSplits:
    rng = np.random.default_rng(seed)
    x_train = rng.random((60_000, 784), dtype=np.float32)
    y_train = rng.integers(0, 10, 60_000).astype(np.int32)
    x_test = rng.random((200, 784), dtype=np.float32)
    y_test = rng.integers(0, 10, 200).astype(np.int32)
    return MnistSplits(x_train, y_train, x_test, y_test)


def test_zoo_shapes_and_finite_weights() -> None:
    splits = _fake_splits()
    flat, acc = train_size(splits, 10_000, seeds=[0, 1], epochs=1, batch_size=256)
    assert flat.shape == (2, flat_dim(init_params(jax.random.key(0))))
    assert acc.shape == (2,)
    assert np.isfinite(flat).all()
    assert ((acc >= 0) & (acc <= 1)).all()


def test_zoo_is_deterministic_per_seed() -> None:
    splits = _fake_splits()
    a, _ = train_size(splits, 10_000, seeds=[3], epochs=1, batch_size=256)
    b, _ = train_size(splits, 10_000, seeds=[3], epochs=1, batch_size=256)
    np.testing.assert_allclose(a, b, rtol=0, atol=0)


def test_independent_init_offsets_are_distinct_and_clear_of_seeds() -> None:
    from weight_space.core.data import SIZES
    from weight_space.training.train_zoo import _size_offset

    offsets = [_size_offset(n) for n in SIZES]
    assert len(set(offsets)) == len(SIZES)
    # Seeds are small (0..49 in the experiment); each offset must lie beyond them.
    assert min(offsets) > 1_000
