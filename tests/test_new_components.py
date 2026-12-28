import jax
import numpy as np

from weight_space.core.data import MnistSplits
from weight_space.core.models import init_params
from weight_space.core.weights import flatten
from weight_space.predictors.baselines import mean_shift_prediction, random_init_flat
from weight_space.stats.bootstrap import interval, oob_bootstrap_diffs, per_seed_metrics
from weight_space.stats.pair_matrix import pair_matrix, summarise_matrix


def _splits(n_test: int = 40, seed: int = 0) -> MnistSplits:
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


def test_random_init_flat_shape_and_distinct() -> None:
    rand = random_init_flat(3)
    assert rand.shape == (3, 50_890)
    assert not np.array_equal(rand[0], rand[1])


def test_mean_shift_recovers_constant_delta() -> None:
    src = _zoo(6)
    tgt = src + 0.5
    pred = mean_shift_prediction(src, tgt, np.arange(4), np.arange(4, 6))
    np.testing.assert_allclose(pred, tgt[4:6], rtol=1e-6, atol=1e-6)


def test_pair_matrix_matches_direct_metrics() -> None:
    splits = _splits()
    src = _zoo(4, seed=1)
    tgt = _zoo(4, seed=2)
    mat = pair_matrix(src, tgt, splits)
    for i in range(4):
        direct = per_seed_metrics(np.repeat(src[i : i + 1], 4, axis=0), tgt, splits)
        np.testing.assert_allclose(mat["weight_mse"][i], direct["weight_mse"], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(mat["cosine"][i], direct["cosine"], rtol=1e-6, atol=1e-6)


def test_summary_separates_diagonal() -> None:
    k = 5
    mat = {"cosine": np.full((k, k), 0.1) + np.eye(k) * 0.9}
    s = summarise_matrix(mat)["cosine"]
    np.testing.assert_allclose(s["diag_mean"], 1.0)
    np.testing.assert_allclose(s["offdiag_mean"], 0.1)


def test_interval_covers_known_values() -> None:
    iv = interval(np.linspace(-1, 1, 1001))
    assert iv.low < 0 < iv.high
    np.testing.assert_allclose(iv.mean, 0.0, atol=1e-9)


def test_oob_never_trains_on_evaluated_seeds() -> None:
    splits = _splits()
    src = _zoo(8, seed=3)
    tgt = _zoo(8, seed=4)
    seen_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    def fit_predict(train_idx, eval_idx):
        seen_pairs.append((train_idx, eval_idx))
        return src[eval_idx]

    diffs = oob_bootstrap_diffs(fit_predict, src, tgt, splits, n_resamples=10, seed=0)
    assert all(len(np.intersect1d(t, e)) == 0 for t, e in seen_pairs)
    assert set(diffs) == {"weight_mse", "cosine", "test_accuracy"}
    # Predicting identity against identity must give zero difference.
    assert np.allclose(diffs["weight_mse"], 0.0)
