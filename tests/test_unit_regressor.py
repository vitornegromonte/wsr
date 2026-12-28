import jax
import jax.numpy as jnp
import numpy as np

from weight_space.core.align import permute_hidden
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.predictors.unit_regressor import (
    HIDDEN,
    UNIT_DIM,
    fit_unit_regressor,
    unit_features,
    units_to_flat,
)


def _flat(seed: int) -> np.ndarray:
    return np.asarray(flatten(init_params(jax.random.key(seed), DEFAULT_HIDDEN))[0])


def _data(n: int = 5):
    src = np.stack([_flat(s) for s in range(n)])
    rng = np.random.default_rng(0)
    tgt = src + 0.01 * rng.normal(size=src.shape).astype(np.float32)
    return src, tgt


def test_unit_features_round_trip() -> None:
    flat = _flat(1)
    units = unit_features(flat)
    assert units.shape == (HIDDEN, UNIT_DIM)
    np.testing.assert_allclose(units_to_flat(units, flat), flat, rtol=0, atol=1e-7)


def test_untrained_regressor_is_identity() -> None:
    src, tgt = _data()
    reg = fit_unit_regressor(src, tgt, steps=0)
    flat = _flat(3)
    np.testing.assert_allclose(reg.predict(flat), flat, rtol=0, atol=1e-6)


def test_predictions_are_permutation_equivariant() -> None:
    src, tgt = _data()
    reg = fit_unit_regressor(src, tgt, steps=200)
    params = jax.tree_util.tree_map(np.asarray, init_params(jax.random.key(4), DEFAULT_HIDDEN))
    _, unravel = flatten(params)
    perm = np.random.default_rng(1).permutation(HIDDEN)

    pred = reg.predict(np.asarray(flatten(params)[0]))
    # Permute the source's hidden units, predict, and compare with permuting the prediction.
    pred_of_permuted = reg.predict(np.asarray(flatten(permute_hidden(params, perm))[0]))
    permuted_pred = permute_hidden(unravel(jnp.asarray(pred)), perm)
    np.testing.assert_allclose(
        pred_of_permuted, np.asarray(flatten(permuted_pred)[0]), rtol=1e-4, atol=1e-4
    )
