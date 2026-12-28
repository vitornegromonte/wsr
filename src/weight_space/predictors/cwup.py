"""Conditional Weight Update Predictor (CWUP).

A per-unit, permutation-equivariant predictor of the weight update, conditioned on a summary of
the new data. Per hidden unit the input is the unit's code (PCA of its weights) plus the
unit's own data features and the global data features; the output is the update, in the same
residual basis as ``variants``. The output layer starts at zero, so an untrained CWUP copies the
source. With information level ``Z0`` there are no extra features and CWUP is the weights-only
predictor of E7 and E11.

Objective: ``lam_w * L_dW + lam_f * L_func + mu_c * L_contrastive``.

- ``L_dW``: squared error of the update in the residual code.
- ``L_func``: cross-entropy of the predicted network's outputs against the target network's
  output distribution on probe images (equal to the KL, up to a constant), so the target is a
  teacher during training only.
- ``L_contrastive``: InfoNCE over the *change in the network's outputs*. Each seed's predicted
  change is pulled toward its own true change and pushed from the other seeds' true changes in
  the same batch, all at the same size pair, as in Saturn. The source's own outputs are removed
  so that plain copying cannot win.

The probe images are separate from the data behind the data features (see ``new_data``).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax

from weight_space.predictors.new_data import NewDataStats
from weight_space.predictors.unit_regressor import (
    HIDDEN,
    IN_DIM,
    UNIT_DIM,
    UnitNet,
    unit_features,
    units_to_flat,
)
from weight_space.predictors.variants import (
    apply_unit_net,
    forward_units,
    output_bias,
    pca_cov,
    teacher_logits,
)


def warmup_scale(t, steps: int, warm: float):
    """Multiplier of the contrastive term at step ``t``: a linear ramp over ``warm * steps``."""
    if warm <= 0:
        return 1.0
    return jnp.minimum(1.0, (t + 1.0) / max(warm * steps, 1.0))


@partial(
    jax.jit,
    static_argnames=(
        "steps",
        "batch",
        "probe_batch",
        "code",
        "hidden",
        "lr",
        "weight_decay",
        "lam_w",
        "lam_f",
        "mu_c",
        "tau",
        "cmode",
        "warm",
    ),
)
def _train_cwup(
    params,
    key,
    Z,
    RZ,
    U,
    B2,
    T,
    S,
    X,
    res_comp,
    res_scale,
    steps,
    batch,
    probe_batch,
    code,
    hidden,
    lr,
    weight_decay,
    lam_w,
    lam_f,
    mu_c,
    tau,
    cmode,
    warm,
):  # noqa: PLR0913
    model = UnitNet(code=code, hidden=hidden)
    opt = optax.adamw(lr, weight_decay=weight_decay)
    n_items, n_probe, din = Z.shape[0], X.shape[0], Z.shape[-1]
    bs = min(batch, n_items)  # sampled without replacement, so in-batch negatives are distinct

    def loss_fn(p, idx, pidx, mu_scale):
        rz = apply_unit_net(model, p, Z[idx].reshape(-1, din)).reshape(bs, HIDDEN, code)
        total = lam_w * jnp.mean((rz - RZ[idx]) ** 2)
        if lam_f > 0 or mu_c > 0:
            units = U[idx] + (rz * res_scale) @ res_comp
            xp = X[pidx]
            logits = jax.vmap(lambda u, b: forward_units(u, b, xp))(units, B2[idx])
            teacher_logits_b = T[idx][:, pidx]
            if lam_f > 0:
                teacher = jax.nn.softmax(teacher_logits_b)
                total = (
                    total + lam_f * (-jnp.sum(teacher * jax.nn.log_softmax(logits), axis=-1)).mean()
                )
            if mu_c > 0:
                src_logits = S[idx][:, pidx]
                e_pred = (logits - src_logits).reshape(bs, -1)
                e_true = (teacher_logits_b - src_logits).reshape(bs, -1)
                if cmode == "cosine":
                    # The epsilon goes inside the root: at initialisation the predicted change is
                    # exactly zero, and the gradient of a plain norm at zero is NaN. Dividing by
                    # the predicted norm also makes the gradient blow up as that norm shrinks.
                    e_pred = e_pred / jnp.sqrt(jnp.sum(e_pred**2, axis=-1, keepdims=True) + 1e-12)
                    e_true = e_true / jnp.sqrt(jnp.sum(e_true**2, axis=-1, keepdims=True) + 1e-12)
                    sim = e_pred @ e_true.T / tau
                else:
                    # "dot": no normalisation by the predicted change, so the gradient stays finite
                    # at zero and magnitude along the true direction is rewarded. Scaled by the
                    # typical squared size of the true changes.
                    scale2 = lax.stop_gradient(jnp.mean(jnp.sum(e_true**2, axis=-1))) + 1e-12
                    sim = e_pred @ e_true.T / (tau * scale2)
                logp = jax.nn.log_softmax(sim, axis=-1)
                total = total - mu_scale * mu_c * jnp.mean(jnp.diag(logp))
        return total

    def step(carry, t):
        p, s, k = carry
        k, k_items, k_probe = jax.random.split(k, 3)
        idx = jax.random.permutation(k_items, n_items)[:bs]
        pidx = jax.random.randint(k_probe, (probe_batch,), 0, n_probe)
        grads = jax.grad(loss_fn)(p, idx, pidx, warmup_scale(t, steps, warm))
        updates, s = opt.update(grads, s, p)
        return (optax.apply_updates(p, updates), s, k), None

    (params, _, _), _ = lax.scan(step, (params, opt.init(params), key), jnp.arange(steps))
    return params


class CWUP:
    """A fitted predictor. Use ``predict`` with the new-data statistics of the seeds."""

    def __init__(
        self, level, mean, comp, scale, res_comp, res_scale, ex_mean, ex_std, params, code, hidden
    ):
        self.level, self.mean, self.comp, self.scale = level, mean, comp, scale
        self.res_comp, self.res_scale = res_comp, res_scale
        self.ex_mean, self.ex_std = ex_mean, ex_std
        self.params, self.code, self.hidden = params, code, hidden

    def predict_from_features(
        self, src_flat: np.ndarray, unit_extra: np.ndarray, glob_extra: np.ndarray
    ) -> np.ndarray:
        """Predict one network. ``unit_extra`` is (H, du), ``glob_extra`` is (dg,)."""
        units = unit_features(src_flat)
        parts = [(units - self.mean) @ self.comp.T / self.scale]
        if self.ex_mean.shape[0]:
            extra = np.concatenate([unit_extra, np.tile(glob_extra[None, :], (HIDDEN, 1))], axis=-1)
            parts.append((extra - self.ex_mean) / self.ex_std)
        zin = np.concatenate(parts, axis=-1).astype(np.float32)
        rz = np.asarray(
            apply_unit_net(
                UnitNet(code=self.code, hidden=self.hidden), self.params, jnp.asarray(zin)
            )
        )
        return units_to_flat(units + (rz * self.res_scale) @ self.res_comp, src_flat)

    def predict(self, src: np.ndarray, stats: NewDataStats, seeds: np.ndarray) -> np.ndarray:
        unit_x, glob_x = stats.assemble(self.level, self.res_comp)
        return np.stack([self.predict_from_features(src[s], unit_x[s], glob_x[s]) for s in seeds])


def fit_cwup(
    src: np.ndarray,
    tgt: np.ndarray,
    stats: NewDataStats,
    train: np.ndarray,
    level: str,
    probe_x: np.ndarray,
    lam_w: float,
    lam_f: float,
    mu_c: float = 0.0,
    tau: float = 0.1,
    cmode: str = "cosine",
    warm: float = 0.0,
    code: int = 16,
    hidden: int = 32,
    steps: int = 1000,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch: int = 64,
    probe_batch: int = 256,
    seed: int = 0,
) -> CWUP:
    """Fit on the training seeds' (source, target) pairs; ``stats`` holds every seed's summaries."""
    train = np.asarray(train)
    n = len(train)
    src_u = np.stack([unit_features(src[s]) for s in train])
    res_u = np.stack([unit_features(tgt[s]) for s in train]) - src_u

    mean, comp = pca_cov(src_u.reshape(-1, UNIT_DIM), code, center=True)
    z = (src_u.reshape(-1, UNIT_DIM) - mean) @ comp.T
    scale = z.std(axis=0) + 1e-8
    z = (z / scale).reshape(n, HIDDEN, code)
    _, res_comp = pca_cov(res_u.reshape(-1, UNIT_DIM), code, center=False)
    rz = res_u @ res_comp.T
    res_scale = rz.reshape(-1, code).std(axis=0) + 1e-8
    rz = rz / res_scale

    unit_x, glob_x = stats.assemble(level, res_comp)
    extra = np.concatenate(
        [unit_x[train], np.tile(glob_x[train][:, None, :], (1, HIDDEN, 1))], axis=-1
    )
    dx = extra.shape[-1]
    ex_mean = extra.reshape(-1, dx).mean(axis=0) if dx else np.zeros(0)
    ex_std = extra.reshape(-1, dx).std(axis=0) + 1e-6 if dx else np.ones(0)
    z_in = np.concatenate([z, (extra - ex_mean) / ex_std], axis=-1) if dx else z

    use_probe = lam_f > 0 or mu_c > 0
    if use_probe:
        teacher = teacher_logits(tgt[train], probe_x).astype(np.float32)
        source = teacher_logits(src[train], probe_x).astype(np.float32)
        probe = probe_x
    else:
        teacher = source = np.zeros((n, 1, 10), np.float32)
        probe = np.zeros((1, IN_DIM), np.float32)
    b2 = np.stack([output_bias(src[s]) for s in train]).astype(np.float32)

    params = UnitNet(code=code, hidden=hidden).init(
        jax.random.key(seed), jnp.zeros((1, z_in.shape[-1]))
    )["params"]
    params = _train_cwup(
        params,
        jax.random.key(seed + 1),
        jnp.asarray(z_in, jnp.float32),
        jnp.asarray(rz, jnp.float32),
        jnp.asarray(src_u, jnp.float32),
        jnp.asarray(b2),
        jnp.asarray(teacher),
        jnp.asarray(source),
        jnp.asarray(probe),
        jnp.asarray(res_comp, jnp.float32),
        jnp.asarray(res_scale, jnp.float32),
        steps=steps,
        batch=batch,
        probe_batch=probe_batch,
        code=code,
        hidden=hidden,
        lr=lr,
        weight_decay=weight_decay,
        lam_w=float(lam_w),
        lam_f=float(lam_f),
        mu_c=float(mu_c),
        tau=float(tau),
        cmode=cmode,
        warm=float(warm),
    )
    return CWUP(
        level, mean, comp, scale, res_comp, res_scale, ex_mean, ex_std, params, code, hidden
    )
