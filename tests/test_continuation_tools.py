import struct

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from weight_space.core.config import INPUT_DIM
from weight_space.core.data import parse_idx
from weight_space.core.models import DEFAULT_HIDDEN, apply, init_params
from weight_space.core.weights import flatten
from weight_space.experiments.gradient_field import cos_rows
from weight_space.predictors.variants import fit_variant
from weight_space.training.finetune import continue_models, negative_gradient


def _idx_images(n: int, rows: int = 28, cols: int = 28) -> bytes:
    body = np.arange(n * rows * cols, dtype=np.uint8).tobytes()
    return struct.pack(">IIII", 2051, n, rows, cols) + body


def _idx_labels(n: int) -> bytes:
    return struct.pack(">II", 2049, n) + (np.arange(n) % 10).astype(np.uint8).tobytes()


def test_parse_idx_reads_valid_images_and_labels() -> None:
    imgs = parse_idx(_idx_images(5), 2051, 5)
    assert imgs.shape == (5, 784) and imgs.dtype == np.uint8
    np.testing.assert_array_equal(imgs[0, :4], [0, 1, 2, 3])
    labels = parse_idx(_idx_labels(12), 2049, 12)
    np.testing.assert_array_equal(labels, np.arange(12) % 10)


@pytest.mark.parametrize(
    "raw, magic, count",
    [
        (_idx_images(5), 2049, 5),  # wrong magic number
        (_idx_images(5), 2051, 6),  # wrong item count
        (_idx_images(5)[:-1], 2051, 5),  # truncated
        (_idx_images(5) + b"x", 2051, 5),  # trailing bytes
        (_idx_images(5, rows=14, cols=56), 2051, 5),  # wrong image shape
        (_idx_labels(5)[:-1], 2049, 5),  # truncated labels
        (b"\x00\x01", 2051, 5),  # shorter than a header
    ],
)
def test_parse_idx_rejects_malformed_data(raw: bytes, magic: int, count: int) -> None:
    with pytest.raises(ValueError):
        parse_idx(raw, magic, count)


def _problem(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, INPUT_DIM)).astype(np.float32)
    y = rng.integers(0, 10, n).astype(np.int32)
    return x, y


def _flat(seed: int) -> np.ndarray:
    return np.asarray(flatten(init_params(jax.random.key(seed), DEFAULT_HIDDEN))[0])


def test_negative_gradient_matches_a_numerical_directional_derivative() -> None:
    x, y = _problem()
    w = _flat(1)
    g = negative_gradient(w[None], x, y)[0]
    u = g / np.linalg.norm(g)
    _, unravel = flatten(init_params(jax.random.key(1), DEFAULT_HIDDEN))

    def loss(flat: np.ndarray) -> float:
        logits = apply(unravel(jnp.asarray(flat)), jnp.asarray(x), DEFAULT_HIDDEN)
        return float(optax.softmax_cross_entropy_with_integer_labels(logits, y).mean())

    eps = 1e-2
    numeric = (loss(w + eps * u) - loss(w - eps * u)) / (2 * eps)  # directional derivative of L
    # g is minus the gradient, and u points along it, so dL/du = -|g|.
    np.testing.assert_allclose(numeric, -np.linalg.norm(g), rtol=0.05)


def test_negative_gradient_is_a_descent_direction_for_every_model() -> None:
    x, y = _problem()
    flats = np.stack([_flat(s) for s in range(3)])
    g = negative_gradient(flats, x, y, chunk=2)  # chunking must not change the result
    assert g.shape == flats.shape
    np.testing.assert_allclose(g[0], negative_gradient(flats[:1], x, y)[0], rtol=1e-4, atol=1e-6)
    _, unravel = flatten(init_params(jax.random.key(0), DEFAULT_HIDDEN))

    def loss(flat: np.ndarray) -> float:
        logits = apply(unravel(jnp.asarray(flat)), jnp.asarray(x), DEFAULT_HIDDEN)
        return float(optax.softmax_cross_entropy_with_integer_labels(logits, y).mean())

    for w, d in zip(flats, g, strict=True):
        assert loss(w + 1e-3 * d / np.linalg.norm(d)) < loss(w)


def test_continue_models_moves_the_weights_and_the_offset_changes_the_path() -> None:
    x, y = _problem()
    seeds = np.arange(2)
    start = np.stack([_flat(int(s)) for s in seeds])
    a = continue_models(start, seeds, x, y, x, y, steps=50)
    b = continue_models(start, seeds, x, y, x, y, steps=50, key_offset=1)
    assert not np.allclose(a, start)
    assert not np.allclose(a, b)
    np.testing.assert_allclose(a, continue_models(start, seeds, x, y, x, y, steps=50), atol=0)


def test_cos_rows_is_one_for_parallel_rows_and_zero_for_orthogonal() -> None:
    a = np.array([[1.0, 0.0], [2.0, 2.0]])
    np.testing.assert_allclose(cos_rows(a, 3 * a), 1.0)
    np.testing.assert_allclose(
        cos_rows(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])), 0.0, atol=1e-9
    )


def test_a_fitted_regressor_applies_to_sources_from_another_zoo() -> None:
    """The transfer test fits on one task's models and predicts another task's sources."""
    rng = np.random.default_rng(0)
    train_src = np.stack([_flat(s) for s in range(4)])
    train_tgt = train_src + 0.01 * rng.normal(size=train_src.shape).astype(np.float32)
    other_src = np.stack([_flat(100 + s) for s in range(3)])  # different initialisations
    zoo = {10_000: train_src, 100_200: train_tgt}
    probe = rng.random((16, INPUT_DIM), dtype=np.float32)
    reg = fit_variant(
        zoo,
        np.arange(4),
        [(10_000, 100_200)],
        probe,
        use_size=False,
        func_weight=1.0,
        code=8,
        steps=20,
    )
    pred = np.stack([reg.predict(s, 10_000, 100_200) for s in other_src])
    assert pred.shape == other_src.shape and np.isfinite(pred).all()
    assert not np.allclose(pred, other_src)
