import jax
import jax.numpy as jnp
import numpy as np

from weight_space.core.config import INPUT_DIM
from weight_space.core.models import DEFAULT_HIDDEN, apply, init_params
from weight_space.core.weights import flatten
from weight_space.training.finetune import accuracy_curves, one_hot, steps_to_reach


def _problem(n=1500, seed=0):
    """Labels come from a fixed random teacher network, so they are learnable."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, INPUT_DIM)).astype(np.float32)
    teacher = init_params(jax.random.key(1234), DEFAULT_HIDDEN)
    y = np.asarray(apply(teacher, jnp.asarray(x), DEFAULT_HIDDEN)).argmax(-1).astype(np.int32)
    return x, y


def _flats(seeds):
    return np.stack(
        [np.asarray(flatten(init_params(jax.random.key(int(s)), DEFAULT_HIDDEN))[0]) for s in seeds]
    )


def test_curves_have_expected_shape_and_training_helps() -> None:
    x, y = _problem()
    seeds = np.arange(3)
    curves, finals = accuracy_curves(
        _flats(seeds), seeds, x, one_hot(y), x, y, blocks=6, every=25, lr=3e-3
    )
    assert curves.shape == (3, 7)
    assert finals.shape == (3, _flats(seeds).shape[1])
    assert (curves[:, -1] > curves[:, 0] + 0.1).all()


def test_same_seed_gives_same_batches_so_results_match() -> None:
    x, y = _problem()
    flats = _flats(np.arange(2))
    a, _ = accuracy_curves(flats, np.arange(2), x, one_hot(y), x, y, blocks=2, every=10)
    # Model 0 alone, with the same seed, must follow the same trajectory as inside the batch.
    b, _ = accuracy_curves(flats[:1], np.arange(1), x, one_hot(y), x, y, blocks=2, every=10)
    np.testing.assert_allclose(a[0], b[0], atol=1e-6)


def test_per_model_soft_targets_are_accepted() -> None:
    x, y = _problem(n=600)
    seeds = np.arange(2)
    soft = np.stack([one_hot(y)] * 2).astype(np.float32)  # (K, N, C)
    curves, _ = accuracy_curves(_flats(seeds), seeds, x, soft, x, y, blocks=2, every=10)
    assert curves.shape == (2, 3)


def test_steps_to_reach_counts_and_censors() -> None:
    curves = np.array([[0.1, 0.5, 0.9, 0.95], [0.1, 0.2, 0.3, 0.4]])
    steps = steps_to_reach(curves, np.array([0.9, 0.9]), every=50)
    assert steps[0] == 100
    assert np.isnan(steps[1])


def test_key_offset_gives_a_different_batch_order_and_is_reproducible() -> None:
    x, y = _problem(n=600)
    seeds = np.arange(2)
    flats = _flats(seeds)
    args = (flats, seeds, x, one_hot(y), x, y, 2, 10)
    _, a = accuracy_curves(*args)
    _, a2 = accuracy_curves(*args)
    _, b = accuracy_curves(*args, key_offset=1)
    np.testing.assert_allclose(a, a2, atol=0)
    assert not np.allclose(a, b)
