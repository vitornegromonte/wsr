"""Training in segments, with optional parameter jumps in between (a NiNo-style loop).

NiNo (Knyazev et al., ICLR 2025) trains with Adam for most steps and, every few steps, a
learned "nowcaster" predicts the parameters a number of steps ahead. The jump costs no
optimiser steps, so progress per *real* step goes up if the prediction is good.

This module provides the pieces for testing that protocol with our predictors:

- ``train_trajectories``: continuous Adam runs, recording a checkpoint after every segment
  (the training data for a time-conditioned predictor, and the no-jump reference);
- ``deploy``: the loop itself. Run ``period`` real Adam steps, optionally apply
  ``jump_fn(weights, virtual_time)``, and record test accuracy before and after each jump.

Virtual time counts real steps plus the steps each jump claims to skip. The optimiser state
is kept across segments and across jumps, as in NiNo, and every run uses the same batch
sequence per seed, so methods are matched.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax

from weight_space.core.evaluate import functional_accuracy
from weight_space.core.models import DEFAULT_HIDDEN
from weight_space.core.weights import UNRAVEL, flat_apply

KEY_OFFSET = 9_000_011


def _loss(w, xb, yb):
    logits = flat_apply(w, xb, UNRAVEL, DEFAULT_HIDDEN)
    return optax.softmax_cross_entropy_with_integer_labels(logits, yb).mean()


@partial(jax.jit, static_argnames=("steps", "batch", "lr"))
def run_segment(ws, states, keys, x, y, steps, batch, lr):
    """``steps`` Adam steps for every model, carrying the optimiser state."""
    opt = optax.adam(lr)

    def one(w, s, key):
        def step(carry, k):
            w, s = carry
            idx = jax.random.randint(k, (batch,), 0, x.shape[0])
            updates, s = opt.update(jax.grad(_loss)(w, x[idx], y[idx]), s, w)
            return (optax.apply_updates(w, updates), s), None

        (w, s), _ = lax.scan(step, (w, s), jax.random.split(key, steps))
        return w, s

    return jax.vmap(one)(ws, states, keys)


def init_states(ws, lr: float):
    return jax.vmap(optax.adam(lr).init)(ws)


def segment_keys(seeds: np.ndarray, index: int):
    """The batch-order keys for segment ``index``; identical across methods per seed."""
    base = jax.vmap(jax.random.key)(jnp.asarray(seeds) + KEY_OFFSET)
    return jax.vmap(lambda k: jax.random.fold_in(k, index))(base)


def train_trajectories(
    start: np.ndarray,
    seeds: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    n_segments: int,
    period: int,
    batch: int = 128,
    lr: float = 1e-3,
) -> np.ndarray:
    """Checkpoints (K, n_segments + 1, P): the start, then the weights after each segment."""
    xs, ys = jnp.asarray(x), jnp.asarray(y)
    ws = jnp.asarray(start)
    states = init_states(ws, lr)
    out = [np.asarray(ws)]
    for j in range(n_segments):
        ws, states = run_segment(ws, states, segment_keys(seeds, j), xs, ys, period, batch, lr)
        out.append(np.asarray(ws))
    return np.stack(out, axis=1)


JumpFn = Callable[[np.ndarray, int, np.ndarray | None], np.ndarray]


def deploy(
    start: np.ndarray,
    seeds: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_segments: int,
    period: int,
    jump_fn: JumpFn | None = None,
    horizon: int = 0,
    max_virtual: int | None = None,
    batch: int = 128,
    lr: float = 1e-3,
) -> dict:
    """Train in segments, jumping in between. Returns accuracy records and the jump times.

    ``jump_fn(weights, virtual_time, previous_weights)`` returns the jumped weights, where
    ``previous_weights`` are the weights at the previous boundary (None at the first), so
    history-based jumps such as velocity extrapolation are possible. A jump is applied only
    while ``virtual_time + horizon <= max_virtual``.
    """
    xs, ys = jnp.asarray(x), jnp.asarray(y)
    ws = jnp.asarray(start)
    states = init_states(ws, lr)
    previous: np.ndarray | None = np.asarray(ws)
    virtual = 0
    real = [0]
    acc_pre = [functional_accuracy(np.asarray(ws), x_test, y_test)]
    acc_post = [acc_pre[0]]
    jump_times: list[int] = []
    for j in range(n_segments):
        ws, states = run_segment(ws, states, segment_keys(seeds, j), xs, ys, period, batch, lr)
        virtual += period
        real.append(real[-1] + period)
        current = np.asarray(ws)
        acc_pre.append(functional_accuracy(current, x_test, y_test))
        if jump_fn is not None and max_virtual is not None and virtual + horizon <= max_virtual:
            jumped = jump_fn(current, virtual, previous)
            jump_times.append(virtual)
            previous = jumped
            ws = jnp.asarray(jumped)
            virtual += horizon
            acc_post.append(functional_accuracy(jumped, x_test, y_test))
        else:
            previous = current
            acc_post.append(acc_pre[-1])
    return {
        "real_steps": np.array(real),
        "acc_pre": np.stack(acc_pre, axis=1),  # (K, segments + 1)
        "acc_post": np.stack(acc_post, axis=1),
        "jump_times": jump_times,
        "final_weights": np.asarray(ws),
    }


def steps_to_goal(acc: np.ndarray, real_steps: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """First real-step count at which each model's accuracy reaches its goal; NaN if never."""
    hit = acc >= goal[:, None]
    first = np.where(hit.any(axis=1), real_steps[hit.argmax(axis=1)], np.nan)
    return first.astype(np.float64)
