import numpy as np

from weight_space.experiments.specificity import kl_matrix, own_other, residual_cosines


def test_own_other_splits_diagonal_from_row_means() -> None:
    m = np.array([[1.0, 0.2, 0.4], [0.0, 2.0, 0.6], [0.1, 0.3, 3.0]])
    own, other = own_other(m)
    np.testing.assert_allclose(own, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(other, [0.3, 0.3, 0.2])


def test_a_generic_prediction_has_zero_residual_gap_and_an_exact_one_has_a_large_gap() -> None:
    rng = np.random.default_rng(0)
    d_true = rng.normal(size=(8, 200))
    generic = np.tile(d_true.mean(axis=0), (8, 1))  # the same change for every seed
    own_g, other_g = own_other(residual_cosines(generic, d_true))
    own_e, other_e = own_other(residual_cosines(d_true, d_true))
    # Leaving one's own seed out of the mean, a generic prediction is not closer to its own.
    assert abs((own_g - other_g).mean()) < 0.2
    np.testing.assert_allclose(own_e, 1.0, atol=1e-9)
    assert (own_e - other_e).mean() > 0.8


def test_kl_matrix_is_zero_on_the_diagonal_when_prediction_equals_target() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4, 50, 10))
    kl = kl_matrix(logits, logits)
    np.testing.assert_allclose(np.diag(kl), 0.0, atol=1e-9)
    assert (kl >= -1e-9).all()
    assert kl[0, 1] > 0
