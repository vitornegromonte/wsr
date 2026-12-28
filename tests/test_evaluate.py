import jax
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from weight_space.core.data import MnistSplits
from weight_space.core.evaluate import score, split_by_seed
from weight_space.core.models import init_params
from weight_space.core.weights import flatten
from weight_space.predictors.baselines import ridge_fit_predict


def _splits(n_test: int = 64, seed: int = 0) -> MnistSplits:
    rng = np.random.default_rng(seed)
    return MnistSplits(
        np.zeros((1, 784), np.float32),
        np.zeros((1,), np.int32),
        rng.random((n_test, 784), dtype=np.float32),
        rng.integers(0, 10, n_test).astype(np.int32),
    )


def _zoo(k: int, seed: int = 0) -> np.ndarray:
    keys = jax.random.split(jax.random.key(seed), k)
    return np.stack([np.asarray(flatten(init_params(key))[0]) for key in keys])


def test_perfect_prediction_scores_perfectly() -> None:
    w = _zoo(3)
    m = score(w, w, _splits())
    assert m.weight_mse == 0.0
    np.testing.assert_allclose(m.cosine, 1.0, rtol=1e-6)


@settings(max_examples=20, deadline=None)
@given(k=st.integers(min_value=2, max_value=200))
def test_split_by_seed_partitions_all_models(k: int) -> None:
    train, test = split_by_seed(k)
    assert len(train) + len(test) == k
    assert set(train).isdisjoint(test)
    assert len(train) >= 1 and len(test) >= 1


def test_ridge_recovers_exact_linear_map() -> None:
    rng = np.random.default_rng(0)
    # More training rows than input dims, so the linear map is identifiable.
    x = rng.normal(size=(80, 30))
    a = rng.normal(size=(30, 12))
    y = x @ a
    pred = ridge_fit_predict(x[:60], y[:60], x[60:], alpha=1e-10)
    np.testing.assert_allclose(pred, y[60:], rtol=1e-3, atol=1e-3)
