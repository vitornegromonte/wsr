"""Per-unit regressor variants: functional loss (F) and size conditioning (S).

Both variants share one training function with two switches:

- ``func_weight``: adds a functional loss. The predicted target units are turned
  into a network and its logits on unlabelled probe images are matched to the
  real target model's logits (distillation). Weight MSE stays in the loss.
- ``use_size``: adds the source and target sizes as inputs to every unit, and
  trains on whichever (source, target) size pairs are passed in.

``func_weight=0`` with one pair and ``use_size=False`` is the per-unit regressor
from ``unit_regressor``, so the baseline and both variants use the same code.
"""

from __future__ import annotations

from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax
from jaxtyping import Array

from weight_space.core.models import DEFAULT_HIDDEN
from weight_space.core.weights import UNRAVEL, flat_apply
from weight_space.predictors.unit_regressor import (
    HIDDEN,
    IN_DIM,
    UNIT_DIM,
    UnitNet,
    unit_features,
    units_to_flat,
)

Pair = tuple[int, int]


def apply_unit_net(model: UnitNet, params: Any, x):
    # Flax's stubs type apply() loosely; without mutable collections it returns the array.
    return cast(Array, model.apply({"params": params}, x))


def pca_cov(x: np.ndarray, k: int, center: bool) -> tuple[np.ndarray, np.ndarray]:
    """Top-k principal directions from the covariance matrix.

    Same subspace as an SVD of ``x``, but the cost is one (D, D) matrix product
    instead of an SVD over all N rows. ``center=False`` keeps zero as the mean.
    """
    x = x.astype(np.float64)
    mean = x.mean(axis=0) if center else np.zeros(x.shape[1])
    xc = x - mean
    cov = (xc.T @ xc) / x.shape[0]
    _, vecs = np.linalg.eigh(cov)  # ascending eigenvalues
    comps = vecs[:, ::-1][:, :k].T
    return mean, comps


def output_bias(flat: np.ndarray) -> np.ndarray:
    return np.asarray(UNRAVEL(jnp.asarray(flat))["Dense_1"]["bias"])


def teacher_logits(flats: np.ndarray, x: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Logits of each flat model on the probe images, shape (models, probes, 10)."""
    xs = jnp.asarray(x)

    def one(w):
        return flat_apply(w, xs, UNRAVEL, DEFAULT_HIDDEN)

    out = []
    for i in range(0, len(flats), chunk):
        out.append(np.asarray(jax.vmap(one)(jnp.asarray(flats[i : i + chunk]))))
    return np.concatenate(out)


def forward_units(units, b2, x):
    """Network output for unit features ``units`` (H, UNIT_DIM) on inputs ``x``."""
    k1 = units[:, :IN_DIM].T
    b1 = units[:, IN_DIM]
    k2 = units[:, IN_DIM + 1 :]
    return jax.nn.relu(x @ k1 + b1) @ k2 + b2


def _net_input(z, sizes, use_size: bool):
    if not use_size:
        return z
    tiled = jnp.broadcast_to(sizes[..., None, :], z.shape[:-1] + (2,))
    return jnp.concatenate([z, tiled], axis=-1)


@partial(
    jax.jit,
    static_argnames=(
        "steps",
        "batch",
        "probe_batch",
        "use_size",
        "func_weight",
        "code",
        "hidden",
        "lr",
        "weight_decay",
    ),
)
def train_units(
    params,
    key,
    Z,
    SZ,
    RZ,
    U,
    B2,
    T,
    X,
    res_comp,
    res_scale,
    steps,
    batch,
    probe_batch,
    use_size,
    func_weight,
    code,
    hidden,
    lr,
    weight_decay,
):
    model = UnitNet(code=code, hidden=hidden)
    opt = optax.adamw(lr, weight_decay=weight_decay)
    n_items = Z.shape[0]
    n_probe = X.shape[0]

    def loss_fn(p, idx, pidx):
        zin = _net_input(Z[idx], SZ[idx], use_size)
        flat_in = zin.reshape(-1, zin.shape[-1])
        rz = apply_unit_net(model, p, flat_in).reshape(idx.shape[0], HIDDEN, code)
        w_loss = jnp.mean((rz - RZ[idx]) ** 2)
        if func_weight == 0:
            return w_loss
        resid = (rz * res_scale) @ res_comp
        units = U[idx] + resid
        xp = X[pidx]
        logits = jax.vmap(lambda u, b: forward_units(u, b, xp))(units, B2[idx])
        teacher = jax.nn.softmax(T[idx][:, pidx])
        kd = -jnp.sum(teacher * jax.nn.log_softmax(logits), axis=-1).mean()
        return w_loss + func_weight * kd

    def step(carry, _):
        p, s, k = carry
        k, k_items, k_probe = jax.random.split(k, 3)
        idx = jax.random.randint(k_items, (batch,), 0, n_items)
        pidx = jax.random.randint(k_probe, (probe_batch,), 0, n_probe)
        loss, grads = jax.value_and_grad(loss_fn)(p, idx, pidx)
        updates, s = opt.update(grads, s, p)
        return (optax.apply_updates(p, updates), s, k), loss

    (params, _, _), losses = lax.scan(step, (params, opt.init(params), key), None, length=steps)
    return params, losses


class VariantRegressor:
    def __init__(self, mean, comp, scale, res_comp, res_scale, params, use_size, code, hidden):
        self.mean = mean
        self.comp = comp
        self.scale = scale
        self.res_comp = res_comp
        self.res_scale = res_scale
        self.params = params
        self.use_size = use_size
        self.code = code
        self.hidden = hidden

    def predict(self, src_flat: np.ndarray, n_src: int, n_tgt: int) -> np.ndarray:
        units = unit_features(src_flat)
        z = (units - self.mean) @ self.comp.T / self.scale
        sizes = np.array([np.log(n_src / 1e4), np.log(n_tgt / 1e4)], dtype=np.float32)
        zin = _net_input(jnp.asarray(z), jnp.asarray(sizes), self.use_size)
        model = UnitNet(code=self.code, hidden=self.hidden)
        rz = np.asarray(apply_unit_net(model, self.params, zin.reshape(-1, zin.shape[-1]))).reshape(
            HIDDEN, self.code
        )
        residual = (rz * self.res_scale) @ self.res_comp
        return units_to_flat(units + residual, src_flat)


def fit_variant(
    zoo: dict[int, np.ndarray],
    train_seeds: np.ndarray,
    pairs: list[Pair],
    probe_x: np.ndarray,
    use_size: bool,
    func_weight: float,
    code: int = 8,
    hidden: int = 32,
    steps: int = 1000,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch: int = 64,
    probe_batch: int = 256,
    seed: int = 0,
    teacher_shift: int = 0,
) -> VariantRegressor:
    """Fit on every (pair, training seed) item. ``zoo`` maps size -> flat weights (K, P).

    ``teacher_shift`` > 0 is a control: the functional loss then uses the target model
    of another *training* seed (the one ``teacher_shift`` places later in the list of
    training seeds) as the teacher, so the teacher carries nothing specific to this
    seed's source. Weight targets are unchanged.
    """
    cache: dict[tuple[int, int], np.ndarray] = {}

    def feats(n: int, s: int) -> np.ndarray:
        if (n, s) not in cache:
            cache[(n, s)] = unit_features(zoo[n][s])
        return cache[(n, s)]

    items = [(a, b, int(s)) for (a, b) in pairs for s in train_seeds]
    src_u = np.stack([feats(a, s) for a, _, s in items])  # (I, H, UNIT_DIM)
    tgt_u = np.stack([feats(b, s) for _, b, s in items])
    res_u = tgt_u - src_u
    sizes = np.array([[np.log(a / 1e4), np.log(b / 1e4)] for a, b, _ in items], dtype=np.float32)
    src_flat = np.stack([zoo[a][s] for a, _, s in items])
    b2 = np.stack([output_bias(f) for f in src_flat]).astype(np.float32)

    mean, comp = pca_cov(src_u.reshape(-1, UNIT_DIM), code, center=True)
    z = (src_u.reshape(-1, UNIT_DIM) - mean) @ comp.T
    scale = z.std(axis=0) + 1e-8
    z = (z / scale).reshape(len(items), HIDDEN, code)

    _, res_comp = pca_cov(res_u.reshape(-1, UNIT_DIM), code, center=False)
    rz = res_u @ res_comp.T
    res_scale = rz.reshape(-1, code).std(axis=0) + 1e-8
    rz = rz / res_scale

    if func_weight > 0:
        seeds_list = [int(t) for t in train_seeds]
        shifted = {
            t: seeds_list[(i + teacher_shift) % len(seeds_list)] for i, t in enumerate(seeds_list)
        }
        teacher_flat = np.stack([zoo[b][shifted[s]] for _, b, s in items])
        teacher = teacher_logits(teacher_flat, probe_x).astype(np.float32)
        probe = probe_x
    else:
        teacher = np.zeros((len(items), 1, 10), dtype=np.float32)
        probe = np.zeros((1, IN_DIM), dtype=np.float32)

    in_dim = code + (2 if use_size else 0)
    params = UnitNet(code=code, hidden=hidden).init(jax.random.key(seed), jnp.zeros((1, in_dim)))[
        "params"
    ]
    params, _ = train_units(
        params,
        jax.random.key(seed + 1),
        jnp.asarray(z, jnp.float32),
        jnp.asarray(sizes),
        jnp.asarray(rz, jnp.float32),
        jnp.asarray(src_u, jnp.float32),
        jnp.asarray(b2),
        jnp.asarray(teacher),
        jnp.asarray(probe),
        jnp.asarray(res_comp, jnp.float32),
        jnp.asarray(res_scale, jnp.float32),
        steps=steps,
        batch=batch,
        probe_batch=probe_batch,
        use_size=use_size,
        func_weight=float(func_weight),
        code=code,
        hidden=hidden,
        lr=lr,
        weight_decay=weight_decay,
    )
    return VariantRegressor(mean, comp, scale, res_comp, res_scale, params, use_size, code, hidden)
