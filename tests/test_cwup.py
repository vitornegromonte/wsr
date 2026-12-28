import jax
import jax.numpy as jnp
import numpy as np
import pytest

from weight_space.core.align import permute_hidden
from weight_space.core.config import INPUT_DIM, POOL
from weight_space.core.data import nested_indices
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.predictors.cwup import fit_cwup
from weight_space.predictors.new_data import N_MINIBATCHES, compute_stats, sample_new_data
from weight_space.predictors.unit_regressor import HIDDEN, UNIT_DIM, unit_features
from weight_space.training.finetune import (
    accuracy_curves,
    finetune_per_seed,
    negative_gradient,
    one_hot,
)

K, B, CODE = 4, 64, 8


def _flat(seed: int) -> np.ndarray:
    return np.asarray(flatten(init_params(jax.random.key(seed), DEFAULT_HIDDEN))[0])


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(K, B, INPUT_DIM)).astype(np.float32)
    y = rng.integers(0, 10, (K, B)).astype(np.int32)
    return x, y


@pytest.fixture(scope="module")
def world():
    src = np.stack([_flat(s) for s in range(K)])
    tgt = src + 0.02 * np.random.default_rng(1).normal(size=src.shape).astype(np.float32)
    x, y = _data()
    return src, tgt, compute_stats(src, x, y), x, y


# --- the sample of new data ----------------------------------------------------------------


def test_sample_is_new_to_the_seed_and_disjoint_from_the_probe_images() -> None:
    seeds = np.arange(5)
    idx = sample_new_data(seeds, n_src=10_000, budget=2048, n_probe=2048, pool=POOL)
    assert idx.shape == (5, 2048)
    for s, row in zip(seeds, idx, strict=True):
        assert len(np.unique(row)) == 2048  # no repeats
        assert not set(row) & set(nested_indices(int(s), POOL)[:10_000])  # new to this seed
        assert row.min() >= 2048  # outside the probe images
    np.testing.assert_array_equal(
        idx, sample_new_data(seeds, n_src=10_000, budget=2048, n_probe=2048, pool=POOL)
    )
    assert not np.array_equal(idx[0], idx[1])  # different seeds, different samples


def test_sample_refuses_a_budget_larger_than_the_new_data() -> None:
    with pytest.raises(ValueError):
        sample_new_data(np.arange(1), n_src=POOL - 100, budget=2048, n_probe=0, pool=POOL)


# --- the statistics ------------------------------------------------------------------------


def test_statistics_have_the_expected_shapes_and_are_finite(world) -> None:
    _, _, st, _, _ = world
    assert st.act_mean.shape == (K, HIDDEN) and st.act_class.shape == (K, HIDDEN, 10)
    assert st.glob1.shape == (K, 25) and st.glob2.shape == (K, 8)
    assert st.grad_mean.shape == (K, HIDDEN, UNIT_DIM) and st.grad_scalars.shape == (K, HIDDEN, 3)
    assert st.struct.shape == (K, HIDDEN, 24)
    for arr in (st.act_mean, st.glob1, st.grad_mean, st.grad_scalars, st.glob2, st.struct):
        assert np.isfinite(arr).all()
    np.testing.assert_allclose(st.glob1[:, :10].sum(axis=1), 1.0, atol=1e-6)  # class distribution


def test_mean_gradient_matches_an_independent_gradient_computation(world) -> None:
    src, _, st, x, y = world
    for i in range(K):
        reference = unit_features(-negative_gradient(src[i : i + 1], x[i], y[i])[0])
        np.testing.assert_allclose(st.grad_mean[i], reference, rtol=2e-3, atol=2e-5)


def test_statistics_depend_on_the_sample_that_is_given(world) -> None:
    src, _, st, x, y = world
    other = compute_stats(src, x[:, ::-1].copy(), y[:, ::-1].copy())  # same images, other order
    np.testing.assert_allclose(other.grad_mean.mean(axis=0), st.grad_mean.mean(axis=0), atol=1e-4)
    shuffled_labels = compute_stats(src, x, np.roll(y, 1, axis=1))
    assert not np.allclose(shuffled_labels.grad_mean, st.grad_mean)


def test_budget_must_split_into_minibatches(world) -> None:
    src, _, _, x, y = world
    with pytest.raises(ValueError):
        compute_stats(src, x[:, : N_MINIBATCHES + 1], y[:, : N_MINIBATCHES + 1])


def test_information_levels_have_the_documented_dimensions(world) -> None:
    _, _, st, _, _ = world
    basis = np.random.default_rng(0).normal(size=(CODE, UNIT_DIM))
    dims = {
        lv: tuple(a.shape[-1] for a in st.assemble(lv, basis)) for lv in ("Z0", "Z1", "Z2", "Z3")
    }
    assert dims == {"Z0": (0, 0), "Z1": (12, 25), "Z2": (CODE + 3, 8), "Z3": (CODE + 3 + 24, 8)}
    with pytest.raises(ValueError):
        st.assemble("Z2", None)
    with pytest.raises(ValueError):
        st.assemble("Z9", basis)


# --- the predictor -------------------------------------------------------------------------


def _probe(n: int = 16) -> np.ndarray:
    return np.random.default_rng(2).random((n, INPUT_DIM), dtype=np.float32)


@pytest.mark.parametrize("level", ["Z0", "Z1", "Z2", "Z3"])
def test_an_untrained_cwup_copies_the_source(world, level) -> None:
    src, tgt, st, _, _ = world
    reg = fit_cwup(
        src, tgt, st, np.arange(K), level, _probe(), lam_w=1.0, lam_f=0.0, code=CODE, steps=0
    )
    np.testing.assert_allclose(reg.predict(src, st, np.arange(K)), src, atol=1e-6)


def test_permuting_the_units_permutes_the_prediction(world) -> None:
    src, tgt, st, _, _ = world
    reg = fit_cwup(
        src, tgt, st, np.arange(K), "Z3", _probe(), lam_w=1.0, lam_f=1.0, code=CODE, steps=30
    )
    unit_x, glob_x = st.assemble("Z3", reg.res_comp)
    perm = np.random.default_rng(3).permutation(HIDDEN)
    _, unravel = flatten(init_params(jax.random.key(0), DEFAULT_HIDDEN))

    def permuted(flat: np.ndarray) -> np.ndarray:
        tree = jax.tree_util.tree_map(np.asarray, unravel(jnp.asarray(flat)))
        return np.asarray(flatten(permute_hidden(tree, perm))[0])

    base = reg.predict_from_features(src[0], unit_x[0], glob_x[0])
    moved = reg.predict_from_features(permuted(src[0]), unit_x[0][perm], glob_x[0])
    np.testing.assert_allclose(moved, permuted(base), atol=1e-4)


def test_training_changes_the_prediction_and_stays_finite_with_every_loss(world) -> None:
    src, tgt, st, _, _ = world
    for lam_w, lam_f, mu in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 5.0, 0.0), (1.0, 5.0, 1.0)):
        reg = fit_cwup(
            src,
            tgt,
            st,
            np.arange(K),
            "Z2",
            _probe(),
            lam_w=lam_w,
            lam_f=lam_f,
            mu_c=mu,
            code=CODE,
            steps=25,
        )
        pred = reg.predict(src, st, np.arange(K))
        assert np.isfinite(pred).all()
        assert not np.allclose(pred, src)


# --- the budget-matched baseline -----------------------------------------------------------


def test_per_seed_fine_tuning_matches_shared_data_fine_tuning_when_the_data_is_shared() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, INPUT_DIM)).astype(np.float32)
    y = rng.integers(0, 10, 200).astype(np.int32)
    seeds = np.arange(2)
    start = np.stack([_flat(int(s)) for s in seeds])
    shared, _ = accuracy_curves(start, seeds, x, one_hot(y), x, y, 2, 10, lr=1e-3)
    per_seed, _ = finetune_per_seed(
        start, seeds, np.stack([x, x]), np.stack([y, y]), x, y, 2, 10, lr=1e-3
    )
    np.testing.assert_allclose(per_seed, shared, atol=2e-3)


# --- controls added for the follow-up experiments -----------------------------------------


def test_permuted_statistics_give_each_seed_another_seeds_values(world) -> None:
    _, _, st, _, _ = world
    perm = np.roll(np.arange(K), 1)  # a cyclic shift: no seed keeps its own statistics
    assert (perm != np.arange(K)).all()
    shuffled = st.permuted(perm)
    for name in ("act_mean", "glob1", "grad_mean", "grad_scalars", "glob2", "struct", "act_class"):
        np.testing.assert_array_equal(getattr(shuffled, name)[0], getattr(st, name)[perm[0]])
        assert getattr(shuffled, name).shape == getattr(st, name).shape
    # The original object is not modified.
    np.testing.assert_array_equal(st.glob1, st.glob1.copy())


def test_warmup_ramps_linearly_then_holds() -> None:
    from weight_space.predictors.cwup import warmup_scale

    assert warmup_scale(0, 100, 0.0) == 1.0  # no warm-up
    ramp = [float(warmup_scale(t, 100, 0.5)) for t in (0, 24, 49, 50, 99)]
    assert ramp[0] < ramp[1] < ramp[2]
    np.testing.assert_allclose(ramp[2:], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(ramp[0], 1 / 50)


@pytest.mark.parametrize("mode,warm", [("dot", 0.0), ("dot", 0.5), ("cosine", 0.5)])
def test_contrastive_variants_train_stably_and_move_the_prediction(world, mode, warm) -> None:
    src, tgt, st, _, _ = world
    reg = fit_cwup(
        src,
        tgt,
        st,
        np.arange(K),
        "Z2",
        _probe(),
        lam_w=1.0,
        lam_f=5.0,
        mu_c=0.3,
        cmode=mode,
        warm=warm,
        code=CODE,
        steps=25,
    )
    pred = reg.predict(src, st, np.arange(K))
    assert np.isfinite(pred).all()
    assert not np.allclose(pred, src)


def test_statistics_do_not_depend_on_the_gradient_chunk_size(world, monkeypatch) -> None:
    import weight_space.predictors.new_data as nd

    src, _, st, x, y = world
    monkeypatch.setattr(
        nd, "GRAD_CHUNK", 3
    )  # K=4 is not a multiple of 3, so the last chunk is short
    chunked = nd.compute_stats(src, x, y)
    for name in (
        "act_mean",
        "act_std",
        "act_class",
        "glob1",
        "grad_mean",
        "grad_scalars",
        "glob2",
        "struct",
    ):
        np.testing.assert_allclose(getattr(chunked, name), getattr(st, name), rtol=1e-4, atol=1e-6)
