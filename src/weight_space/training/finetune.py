"""Fine-tune many flat-weight models in parallel and record test accuracy.

Used for two controls:

- cost-matched baselines: fine-tune the *source* model on the same few unlabelled
  or labelled probe images that the functional loss uses, for a few steps;
- the warm-start test (H6): continue training from different starting points on
  the full labelled pool and count the steps needed to reach the target accuracy.

Models are vmapped. Each model's batch sequence is keyed by its seed only, so the
same seed sees the same batches whichever starting point it begins from.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax

from weight_space.core.evaluate import UNRAVEL
from weight_space.core.models import DEFAULT_HIDDEN
from weight_space.core.weights import flat_apply


def _logits(w, x):
    return flat_apply(w, x, UNRAVEL, DEFAULT_HIDDEN)


def _acc(w, x, y):
    return (_logits(w, x).argmax(-1) == y).mean()


@partial(jax.jit, static_argnames=("blocks", "every", "batch", "lr"))
def _curves(flats, keys, x, targets, x_eval, y_eval, blocks, every, batch, lr):
    """Test accuracy before training and after each block of ``every`` steps.

    ``targets`` are soft targets: (N, C) shared by all models, or (K, N, C) per model.
    One-hot rows give ordinary cross-entropy on labels.
    """
    opt = optax.adam(lr)
    per_model_targets = targets.ndim == 3

    def one(w0, key, tgt):
        def loss(w, xb, tb):
            return -(tb * jax.nn.log_softmax(_logits(w, xb))).sum(-1).mean()

        def step(carry, k):
            w, s = carry
            idx = jax.random.randint(k, (batch,), 0, x.shape[0])
            grads = jax.grad(loss)(w, x[idx], tgt[idx])
            updates, s = opt.update(grads, s, w)
            return (optax.apply_updates(w, updates), s), None

        def block(carry, k):
            carry, _ = lax.scan(step, carry, jax.random.split(k, every))
            return carry, _acc(carry[0], x_eval, y_eval)

        carry0 = (w0, opt.init(w0))
        carry, accs = lax.scan(block, carry0, jax.random.split(key, blocks))
        return jnp.concatenate([_acc(w0, x_eval, y_eval)[None], accs]), carry[0]

    in_axes = (0, 0, 0 if per_model_targets else None)
    return jax.vmap(one, in_axes=in_axes)(flats, keys, targets)


def accuracy_curves(
    flats: np.ndarray,
    seeds: np.ndarray,
    x: np.ndarray,
    targets: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    blocks: int,
    every: int,
    batch: int = 128,
    lr: float = 1e-3,
    chunk: int = 50,
    key_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy curves, shape (K, blocks + 1), and final flat weights, shape (K, P).

    Column ``j`` is the accuracy after ``j * every`` steps. Models run in chunks so
    activations stay in memory. ``key_offset`` changes every seed's batch order (a second,
    independent continuation from the same start).
    """
    keys_all = jax.vmap(jax.random.key)(jnp.asarray(seeds) + 7_000_003 + key_offset)
    xs, xe, ye = jnp.asarray(x), jnp.asarray(x_eval), jnp.asarray(y_eval)
    curves, finals = [], []
    for i in range(0, len(flats), chunk):
        tgt = targets[i : i + chunk] if targets.ndim == 3 else targets
        c, w = _curves(
            jnp.asarray(flats[i : i + chunk]),
            keys_all[i : i + chunk],
            xs,
            jnp.asarray(tgt),
            xe,
            ye,
            blocks=blocks,
            every=every,
            batch=batch,
            lr=lr,
        )
        curves.append(np.asarray(c))
        finals.append(np.asarray(w))
    return np.concatenate(curves), np.concatenate(finals)


def one_hot(y: np.ndarray, classes: int = 10) -> np.ndarray:
    return np.eye(classes, dtype=np.float32)[y]


def steps_to_reach(curves: np.ndarray, threshold: np.ndarray, every: int) -> np.ndarray:
    """First step count at which each curve reaches its threshold; NaN if never."""
    hit = curves >= threshold[:, None]
    first = np.where(hit.any(axis=1), hit.argmax(axis=1) * every, np.nan)
    return first.astype(np.float64)


@jax.jit
def _grad_one(w, x, y):
    def loss(w):
        logits = _logits(w, x)
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    return jax.grad(loss)(w)


_grad_batch = jax.jit(jax.vmap(_grad_one, in_axes=(0, None, None)))


def negative_gradient(
    flats: np.ndarray, x: np.ndarray, y: np.ndarray, chunk: int = 10
) -> np.ndarray:
    """Minus the gradient of the mean cross-entropy over ``(x, y)``, for each flat model.

    This is the steepest-descent direction on the whole data at each model. Gradients are an
    analysis quantity here, not part of any predictor.
    """
    xs, ys = jnp.asarray(x), jnp.asarray(y)
    out = [
        -np.asarray(_grad_batch(jnp.asarray(flats[i : i + chunk]), xs, ys))
        for i in range(0, len(flats), chunk)
    ]
    return np.concatenate(out)


def continue_models(
    start: np.ndarray,
    seeds: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    steps: int,
    every: int = 25,
    lr: float = 1e-3,
    key_offset: int = 0,
) -> np.ndarray:
    """Continue training each flat model for ``steps`` steps on ``(x, y)``; returns the weights."""
    _, final = accuracy_curves(
        start,
        seeds,
        x,
        one_hot(y),
        x_eval,
        y_eval,
        max(steps // every, 1),
        every,
        lr=lr,
        key_offset=key_offset,
    )
    return final


@partial(jax.jit, static_argnames=("blocks", "every", "batch", "lr"))
def _curves_per_seed(flats, keys, xs, ys, x_eval, y_eval, blocks, every, batch, lr):
    """Like ``_curves`` but every model trains on its own data ``(xs[i], ys[i])``."""
    opt = optax.adam(lr)

    def one(w0, key, x, y):
        def loss(w, xb, yb):
            return optax.softmax_cross_entropy_with_integer_labels(_logits(w, xb), yb).mean()

        def step(carry, k):
            w, s = carry
            idx = jax.random.randint(k, (batch,), 0, x.shape[0])
            updates, s = opt.update(jax.grad(loss)(w, x[idx], y[idx]), s, w)
            return (optax.apply_updates(w, updates), s), None

        def block(carry, k):
            carry, _ = lax.scan(step, carry, jax.random.split(k, every))
            return carry, _acc(carry[0], x_eval, y_eval)

        carry, accs = lax.scan(block, (w0, opt.init(w0)), jax.random.split(key, blocks))
        return jnp.concatenate([_acc(w0, x_eval, y_eval)[None], accs]), carry[0]

    return jax.vmap(one)(flats, keys, xs, ys)


def finetune_per_seed(
    flats: np.ndarray,
    seeds: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    blocks: int,
    every: int,
    batch: int = 128,
    lr: float = 1e-3,
    chunk: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Fine-tune each model on its own labelled sample ``x[i], y[i]`` (shapes (K, B, d), (K, B)).

    Returns test-accuracy curves (K, blocks + 1) and the final flat weights. This is the
    budget-matched baseline for methods that get a sample of new data.
    """
    keys_all = jax.vmap(jax.random.key)(jnp.asarray(seeds) + 7_000_003)
    xe, ye = jnp.asarray(x_eval), jnp.asarray(y_eval)
    curves, finals = [], []
    for i in range(0, len(flats), chunk):
        c, w = _curves_per_seed(
            jnp.asarray(flats[i : i + chunk]),
            keys_all[i : i + chunk],
            jnp.asarray(x[i : i + chunk]),
            jnp.asarray(y[i : i + chunk]),
            xe,
            ye,
            blocks=blocks,
            every=every,
            batch=batch,
            lr=lr,
        )
        curves.append(np.asarray(c))
        finals.append(np.asarray(w))
    return np.concatenate(curves), np.concatenate(finals)
