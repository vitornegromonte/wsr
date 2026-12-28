"""Summaries of the *new* data, for the Conditional Weight Update Predictor (CWUP).

The weights-only predictor cannot know what the extra data will do (Proposition 1 in the
proposal). CWUP gives it a summary of a small sample of that data. This module draws the
sample and computes the summaries, at four information levels:

- ``Z0``: nothing. The weights-only control.
- ``Z1``: general statistics of the sample: class distribution, input statistics, the source
  network's hidden-unit activations (mean, spread, class-conditional means), mean logits,
  entropy, loss and accuracy.
- ``Z2``: statistics of the loss *gradient* of the source network over the sample: the mean
  gradient per hidden unit (projected onto the residual basis at fit time), its norm, its
  variance and agreement across minibatches, and per-layer norms and variances.
- ``Z3``: structured gradient statistics: Z2 plus, per unit, the outgoing-weight and bias
  gradients, the alignment of the gradient with the unit's own weights, class-conditional
  gradient norms, and the top eigenvalue of the gradient covariance across minibatches.

Sampling rules, enforced here and checked in the tests:

- the sample of seed ``s`` is drawn from images the seed's own small training set did *not*
  contain (positions ``n_src`` onward of the seed's permutation of the pool);
- it never overlaps the reserved probe images ``[0, n_probe)``, which the functional loss uses;
- it has the same size for every seed, and is the same labelled sample that competing methods
  (fine-tuning) get, so the supervised budget is matched.

The gradients use labels. A level that uses them (Z1 loss and accuracy, class distribution, Z2,
Z3) therefore spends the labelled budget.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import log_softmax

from weight_space.core.data import nested_indices
from weight_space.core.models import DEFAULT_HIDDEN
from weight_space.core.weights import UNRAVEL, flat_apply
from weight_space.predictors.unit_regressor import HIDDEN, IN_DIM, unit_features
from weight_space.stats.metrics import cosine

LEVELS = ("Z0", "Z1", "Z2", "Z3")
N_MINIBATCHES = 8
NUM_CLASSES = 10


def sample_new_data(
    seeds: np.ndarray, n_src: int, budget: int, n_probe: int, pool: int
) -> np.ndarray:
    """Indices (K, budget) of each seed's labelled sample of new data."""
    out = np.zeros((len(seeds), budget), dtype=np.int64)
    for i, s in enumerate(seeds):
        new = nested_indices(int(s), pool)[n_src:]
        new = new[new >= n_probe]  # keep the probe images out of every sample
        if len(new) < budget:
            raise ValueError(f"only {len(new)} new images available, need {budget}")
        out[i] = new[:budget]
    return out


def _loss(w, x, y, weights):
    logits = flat_apply(w, x, UNRAVEL, DEFAULT_HIDDEN)
    per = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    return (per * weights).sum() / jnp.maximum(weights.sum(), 1.0)


_grad = jax.grad(_loss)
# (K models) x (M minibatches): gradient of the minibatch mean loss.
_grad_minibatches = jax.jit(
    jax.vmap(
        jax.vmap(lambda w, x, y: _grad(w, x, y, jnp.ones(x.shape[0])), in_axes=(None, 0, 0)),
        in_axes=(0, 0, 0),
    )
)
# (K models) x (C classes): gradient of the mean loss over that class's samples only.
_grad_classes = jax.jit(
    jax.vmap(
        jax.vmap(
            lambda w, x, y, c: _grad(w, x, y, (y == c).astype(jnp.float32)),
            in_axes=(None, None, None, 0),
        ),
        in_axes=(0, 0, 0, None),
    )
)


@jax.jit
def _forward_stats(w, x, y):
    k1 = UNRAVEL(w)["Dense_0"]["kernel"]
    b1 = UNRAVEL(w)["Dense_0"]["bias"]
    h = jax.nn.relu(x @ k1 + b1)
    logits = flat_apply(w, x, UNRAVEL, DEFAULT_HIDDEN)
    return h, logits


_forward_batch = jax.jit(jax.vmap(_forward_stats, in_axes=(0, 0, 0)))


def _unit_layout(flats: np.ndarray) -> np.ndarray:
    """(..., P) flat gradients (or weights) -> (..., H, D) per-unit vectors."""
    lead = flats.shape[:-1]
    flat2 = flats.reshape(-1, flats.shape[-1])
    out = np.stack([unit_features(f) for f in flat2])
    return out.reshape(*lead, HIDDEN, -1)


def _gather(trees: list, k: int, m: int, select) -> np.ndarray:
    """Stack one parameter block of every (model, minibatch) gradient: (K, M, size)."""
    return np.stack([np.asarray(select(t)).reshape(-1) for t in trees]).reshape(k, m, -1)


@dataclass
class NewDataStats:
    """Per-seed statistics of the new-data sample. First axis: seeds."""

    # Z1, unit level
    act_mean: np.ndarray  # (K, H)
    act_std: np.ndarray  # (K, H)
    act_class: np.ndarray  # (K, H, 10)
    # Z1, global
    glob1: np.ndarray  # (K, 25)
    # Z2, unit level
    grad_mean: np.ndarray  # (K, H, D): raw, projected at fit time
    grad_scalars: np.ndarray  # (K, H, 3): norm, variance across minibatches, agreement
    glob2: np.ndarray  # (K, 8): per-layer gradient norms and variances
    # Z3, unit level
    struct: np.ndarray  # (K, H, 24)

    def permuted(self, perm: np.ndarray) -> NewDataStats:
        """Statistics reassigned so that seed ``i`` receives seed ``perm[i]``'s (a control)."""
        return NewDataStats(**{f.name: getattr(self, f.name)[perm] for f in fields(self)})

    def assemble(self, level: str, basis: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Per-unit features (K, H, du) and global features (K, dg) for an information level.

        ``basis`` (code, D) projects the mean gradient; it is the residual PCA basis fitted on
        the training seeds, so the predictor sees how much of the gradient lies along each
        direction it can output.
        """
        k = self.act_mean.shape[0]
        empty_u = np.zeros((k, HIDDEN, 0))
        empty_g = np.zeros((k, 0))
        if level == "Z0":
            return empty_u, empty_g
        if level == "Z1":
            unit = np.concatenate(
                [self.act_mean[..., None], self.act_std[..., None], self.act_class], axis=-1
            )
            return unit, self.glob1
        if level in ("Z2", "Z3"):
            if basis is None:
                raise ValueError("Z2/Z3 need a projection basis for the mean gradient")
            proj = self.grad_mean @ basis.T
            unit = np.concatenate([proj, self.grad_scalars], axis=-1)
            if level == "Z3":
                unit = np.concatenate([unit, self.struct], axis=-1)
            return unit, self.glob2
        raise ValueError(f"unknown level {level!r}")


GRAD_CHUNK = 20  # seeds per device call in compute_stats


def compute_stats(flats: np.ndarray, x: np.ndarray, y: np.ndarray) -> NewDataStats:
    """Statistics of each seed's sample ``(x[s], y[s])`` for its source network ``flats[s]``.

    ``x`` is (K, B, d) and ``y`` is (K, B). B must be divisible by the number of minibatches.
    """
    k, b = y.shape
    if b % N_MINIBATCHES:
        raise ValueError(f"budget {b} must be divisible by {N_MINIBATCHES}")
    # The sample stays in host memory and goes to the device a few seeds at a time: for 200 seeds of
    # 8192 CIFAR-10 images it alone takes 18.75 GiB.
    ws, xs, ys = np.asarray(flats), np.asarray(x), np.asarray(y)

    # Hidden activations and logits.
    chunks = [slice(i, i + GRAD_CHUNK) for i in range(0, k, GRAD_CHUNK)]
    forward = [_forward_batch(ws[c], xs[c], ys[c]) for c in chunks]
    h = np.concatenate([np.asarray(f[0]) for f in forward])
    logits = np.concatenate([np.asarray(f[1]) for f in forward])
    onehot = np.eye(NUM_CLASSES)[y]  # (K, B, C)
    n_c = onehot.sum(axis=1)  # (K, C)
    act_class = np.einsum("kbh,kbc->khc", h, onehot) / np.maximum(n_c[:, None, :], 1.0)
    logp = log_softmax(logits, axis=-1)
    probs = np.exp(logp)
    nll = -np.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    glob1 = np.concatenate(
        [
            n_c / b,
            x.mean(axis=(1, 2))[:, None],
            x.std(axis=(1, 2))[:, None],
            logits.mean(axis=1),
            (-(probs * logp).sum(-1)).mean(axis=1)[:, None],
            nll.mean(axis=1)[:, None],
            (logits.argmax(-1) == y).mean(axis=1)[:, None],
        ],
        axis=1,
    )

    # Gradients over minibatches.
    m = N_MINIBATCHES
    xm = xs.reshape(k, m, b // m, -1)
    ym = ys.reshape(k, m, b // m)
    # Chunked over seeds: all of them at once needs K*M*(B/M)*hidden activations per layer, which
    # does not fit on the GPU for large budgets.
    g_mb = np.concatenate(
        [
            np.asarray(
                _grad_minibatches(
                    ws[i : i + GRAD_CHUNK], xm[i : i + GRAD_CHUNK], ym[i : i + GRAD_CHUNK]
                )
            )
            for i in range(0, k, GRAD_CHUNK)
        ]
    )  # (K, M, P)
    g_units = _unit_layout(g_mb)  # (K, M, H, D)
    grad_mean = g_units.mean(axis=1)  # (K, H, D)
    norm = np.linalg.norm(grad_mean, axis=-1)
    var = g_units.var(axis=1).mean(axis=-1)
    unit_dirs = g_units / (np.linalg.norm(g_units, axis=-1, keepdims=True) + 1e-12)
    pair = (np.linalg.norm(unit_dirs.sum(axis=1), axis=-1) ** 2 - m) / (m * (m - 1))
    grad_scalars = np.stack([norm, var, pair], axis=-1)

    # Per-layer norms and variances of the minibatch gradients (W1, b1, W2, b2).
    trees = [UNRAVEL(jnp.asarray(g)) for g in g_mb.reshape(-1, g_mb.shape[-1])]
    parts = [
        _gather(trees, k, m, lambda t: t["Dense_0"]["kernel"]),
        _gather(trees, k, m, lambda t: t["Dense_0"]["bias"]),
        _gather(trees, k, m, lambda t: t["Dense_1"]["kernel"]),
        _gather(trees, k, m, lambda t: t["Dense_1"]["bias"]),
    ]
    glob2 = np.concatenate(
        [
            np.stack([np.linalg.norm(p.mean(axis=1), axis=-1) for p in parts], axis=1),
            np.stack([p.var(axis=1).sum(axis=-1) for p in parts], axis=1),
        ],
        axis=1,
    )

    # Z3: structured per-unit statistics.
    w_units = _unit_layout(flats)  # (K, H, D)
    out_row, bias = grad_mean[..., IN_DIM + 1 :], grad_mean[..., IN_DIM]
    cos_in = cosine(grad_mean[..., :IN_DIM], w_units[..., :IN_DIM])
    cos_out = cosine(out_row, w_units[..., IN_DIM + 1 :])
    classes = jnp.arange(NUM_CLASSES)
    g_cls = np.concatenate(
        [
            np.asarray(
                _grad_classes(
                    ws[i : i + GRAD_CHUNK], xs[i : i + GRAD_CHUNK], ys[i : i + GRAD_CHUNK], classes
                )
            )
            for i in range(0, k, GRAD_CHUNK)
        ]
    )  # (K, C, P)
    cls_norm = np.linalg.norm(_unit_layout(g_cls), axis=-1).transpose(0, 2, 1)  # (K, H, C)
    centred = g_units - g_units.mean(axis=1, keepdims=True)  # (K, M, H, D)
    sv = np.linalg.svd(
        centred.transpose(0, 2, 1, 3).reshape(-1, m, centred.shape[-1]), compute_uv=False
    )
    top = (sv[:, 0] ** 2 / (m - 1)).reshape(k, HIDDEN)
    struct = np.concatenate(
        [out_row, bias[..., None], cos_in[..., None], cos_out[..., None], cls_norm, top[..., None]],
        axis=-1,
    )
    return NewDataStats(
        act_mean=h.mean(axis=1),
        act_std=h.std(axis=1),
        act_class=act_class,
        glob1=glob1,
        grad_mean=grad_mean,
        grad_scalars=grad_scalars,
        glob2=glob2,
        struct=struct,
    )
