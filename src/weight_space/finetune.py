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

from weight_space.evaluate import UNRAVEL
from weight_space.models import DEFAULT_HIDDEN
from weight_space.weights import flat_apply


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
) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy curves, shape (K, blocks + 1), and final flat weights, shape (K, P).

    Column ``j`` is the accuracy after ``j * every`` steps. Models run in chunks so
    activations stay in memory.
    """
    keys_all = jax.vmap(jax.random.key)(jnp.asarray(seeds) + 7_000_003)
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
