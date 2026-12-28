import jax
import numpy as np

from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.predictors.trajectory import fit_extrapolation, fit_trajectory


def _zoo(seeds=4):
    base = np.stack(
        [
            np.asarray(flatten(init_params(jax.random.key(s), DEFAULT_HIDDEN))[0])
            for s in range(seeds)
        ]
    )
    rng = np.random.default_rng(0)
    out, cur = {}, base
    for n in (10_000, 20_000, 30_000, 60_000):
        cur = cur + 0.01 * rng.normal(size=base.shape).astype(np.float32)
        out[n] = cur
    return out


def _probe(n=16):
    return np.random.default_rng(1).random((n, 784), dtype=np.float32)


def test_untrained_forecast_is_the_latest_model_with_or_without_history() -> None:
    zoo = _zoo()
    seeds = np.arange(4)
    for history in ([30_000], [10_000, 20_000, 30_000]):
        reg = fit_trajectory(zoo, seeds, history, 60_000, _probe(), 1.0, code=8, steps=0)
        flat = reg.predict([zoo[n][2] for n in history])
        np.testing.assert_allclose(flat, zoo[30_000][2], rtol=0, atol=1e-6)


def test_training_with_history_runs_and_changes_the_forecast() -> None:
    zoo = _zoo()
    history = [10_000, 20_000, 30_000]
    reg = fit_trajectory(zoo, np.arange(4), history, 60_000, _probe(), 0.0, code=8, steps=60)
    pred = reg.predict([zoo[n][1] for n in history])
    assert np.isfinite(pred).all()
    assert not np.allclose(pred, zoo[30_000][1])


def test_extrapolation_recovers_a_known_coefficient() -> None:
    zoo = _zoo()
    zoo[60_000] = zoo[30_000] + 0.5 * (zoo[30_000] - zoo[20_000])
    c = fit_extrapolation(zoo, np.arange(4), [10_000, 20_000, 30_000], 60_000)
    np.testing.assert_allclose(c, 0.5, rtol=1e-5)
