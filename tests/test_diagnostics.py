import jax
import numpy as np

from weight_space.core.data import MnistSplits
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.experiments.diagnostics import ALPHAS, run_interp, run_noise


def _splits(n=64):
    rng = np.random.default_rng(0)
    return MnistSplits(
        np.zeros((1, 784), np.float32),
        np.zeros((1,), np.int32),
        rng.random((n, 784), dtype=np.float32),
        rng.integers(0, 10, n).astype(np.int32),
    )


def _models(seed, k=3):
    return np.stack(
        [
            np.asarray(flatten(init_params(jax.random.key(seed * 100 + s), DEFAULT_HIDDEN))[0])
            for s in range(k)
        ]
    )


def test_interpolation_endpoints_match_the_models_themselves() -> None:
    src, tgt = _models(1), _models(2)
    result, _ = run_interp(src, tgt, _splits())
    from weight_space.core.evaluate import functional_accuracy

    splits = _splits()
    np.testing.assert_allclose(
        result["mean_accuracy"][0], functional_accuracy(src, splits.x_test, splits.y_test).mean()
    )
    one = ALPHAS.index(1.0)
    np.testing.assert_allclose(
        result["mean_accuracy"][one], functional_accuracy(tgt, splits.x_test, splits.y_test).mean()
    )


def test_noise_share_is_half_the_target_to_target_distance_over_the_source_distance() -> None:
    src, tgt = _models(1), _models(2)
    alt = tgt + 0.1
    result, _ = run_noise(src, tgt, alt, _splits())
    expected = ((0.1**2) / 2) / ((src - tgt) ** 2).mean(axis=1)
    np.testing.assert_allclose(
        result["noise_share_of_src_tgt_distance"], expected.mean(), rtol=1e-4
    )
