import jax
import numpy as np

from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.predictors.variants import fit_variant


def _zoo(sizes=(10_000, 60_000), seeds=4, seed=0):
    rng = np.random.default_rng(seed)
    base = np.stack(
        [
            np.asarray(flatten(init_params(jax.random.key(s), DEFAULT_HIDDEN))[0])
            for s in range(seeds)
        ]
    )
    return {
        n: base + (n / 1e6) * 0.01 * rng.normal(size=base.shape).astype(np.float32) for n in sizes
    }


def _probe(n=32, seed=1):
    return np.random.default_rng(seed).random((n, 784), dtype=np.float32)


def test_untrained_variant_is_identity() -> None:
    zoo = _zoo()
    reg = fit_variant(
        zoo,
        np.arange(4),
        [(10_000, 60_000)],
        _probe(),
        use_size=True,
        func_weight=1.0,
        steps=0,
    )
    src = zoo[10_000][0]
    np.testing.assert_allclose(reg.predict(src, 10_000, 60_000), src, rtol=0, atol=1e-6)


def test_functional_loss_moves_predictions_and_stays_finite() -> None:
    zoo = _zoo()
    reg = fit_variant(
        zoo,
        np.arange(4),
        [(10_000, 60_000)],
        _probe(),
        use_size=False,
        func_weight=1.0,
        steps=30,
    )
    pred = reg.predict(zoo[10_000][0], 10_000, 60_000)
    assert np.isfinite(pred).all()
    assert not np.allclose(pred, zoo[10_000][0])


def test_size_input_changes_predictions_after_training() -> None:
    zoo = _zoo(sizes=(10_000, 20_000, 60_000))
    pairs = [(10_000, 20_000), (10_000, 60_000), (20_000, 60_000)]
    reg = fit_variant(
        zoo,
        np.arange(4),
        pairs,
        _probe(),
        use_size=True,
        func_weight=0.0,
        steps=200,
    )
    src = zoo[10_000][0]
    a = reg.predict(src, 10_000, 20_000)
    b = reg.predict(src, 10_000, 60_000)
    assert not np.allclose(a, b)
