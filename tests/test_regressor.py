import numpy as np

from weight_space.predictors.regressor import PCA, fit_regressor


def test_pca_round_trip_is_exact_for_low_rank_data() -> None:
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(3, 200))
    coeffs = rng.normal(size=(20, 3))
    x = coeffs @ basis + 5.0
    pca = PCA.fit(x, k=3)
    np.testing.assert_allclose(pca.decode(pca.encode(x)), x, rtol=1e-6, atol=1e-6)


def test_regressor_output_shape_and_fit() -> None:
    rng = np.random.default_rng(1)
    w = rng.normal(size=(24, 3))
    src = w @ rng.normal(size=(3, 300))
    tgt = src @ rng.normal(size=(300, 400)) / 10.0
    reg = fit_regressor(src[:20], tgt[:20], k=4, hidden=(32,), steps=800, lr=1e-2, weight_decay=0.0)
    pred = reg.predict(src[20:])
    assert pred.shape == (4, 400)
    assert np.isfinite(pred).all()
    fit = reg.predict(src[:20])
    rel = np.linalg.norm(fit - tgt[:20]) / np.linalg.norm(tgt[:20])
    assert rel < 0.3
