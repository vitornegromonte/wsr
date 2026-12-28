"""Per-unit residual regressor for the one-hidden-layer MLP.

Each hidden unit is one example: its incoming kernel column, its bias, and its
outgoing kernel row (795 numbers). One small network, shared by all units, maps a
source unit's code to the residual code of the same unit in the target. Because
the network is shared, 40 training seeds give about 40 x 64 unit examples, and
permuting the input units permutes the predicted output units.

The residual output layer is zero-initialised, so the untrained regressor
predicts exactly the source weights. Training moves away from the source only as
far as the data supports.
"""

from __future__ import annotations

from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax
from jaxtyping import Array, Float

from weight_space.core.models import DEFAULT_HIDDEN, INPUT_DIM, init_params
from weight_space.core.weights import flatten

_TEMPLATE = init_params(jax.random.key(0), DEFAULT_HIDDEN)
_, _UNRAVEL = flatten(_TEMPLATE)
HIDDEN = DEFAULT_HIDDEN[0]
IN_DIM = INPUT_DIM
UNIT_DIM = IN_DIM + 1 + 10  # incoming kernel + bias + outgoing kernel row


def unit_features(flat: np.ndarray) -> np.ndarray:
    """Per-unit features, shape (HIDDEN, UNIT_DIM)."""
    p = _UNRAVEL(jnp.asarray(flat))
    k1 = np.asarray(p["Dense_0"]["kernel"])  # (784, H)
    b1 = np.asarray(p["Dense_0"]["bias"])  # (H,)
    k2 = np.asarray(p["Dense_1"]["kernel"])  # (H, 10)
    return np.concatenate([k1.T, b1[:, None], k2], axis=1)


def units_to_flat(units: np.ndarray, template_flat: np.ndarray) -> np.ndarray:
    """Rebuild flat weights from unit features; the output bias is copied from the template."""
    template = _UNRAVEL(jnp.asarray(template_flat))
    params = {
        "Dense_0": {
            "kernel": jnp.asarray(units[:, :IN_DIM].T),
            "bias": jnp.asarray(units[:, IN_DIM]),
        },
        "Dense_1": {
            "kernel": jnp.asarray(units[:, IN_DIM + 1 :]),
            "bias": template["Dense_1"]["bias"],
        },
    }
    return np.asarray(flatten(params)[0])


class UnitNet(nn.Module):
    code: int
    hidden: int

    @nn.compact
    def __call__(self, z: Float[Array, "units code"]) -> Float[Array, "units code"]:
        h = nn.gelu(nn.Dense(self.hidden)(z))
        # Zero-initialised output: the untrained network returns zero residual.
        return nn.Dense(self.code, kernel_init=nn.initializers.zeros)(h)


@partial(jax.jit, static_argnames=("code", "hidden", "steps", "lr", "weight_decay"))
def _train(params, zs, rzs, code, hidden, steps, lr, weight_decay):
    model = UnitNet(code=code, hidden=hidden)
    opt = optax.adamw(lr, weight_decay=weight_decay)

    def loss_fn(p):
        return jnp.mean((model.apply({"params": p}, zs) - rzs) ** 2)

    def step(carry, _):
        p, s = carry
        grads = jax.grad(loss_fn)(p)
        updates, s = opt.update(grads, s, p)
        return (optax.apply_updates(p, updates), s), None

    (params, _), _ = lax.scan(step, (params, opt.init(params)), None, length=steps)
    return params


class UnitRegressor:
    """Fitted per-unit regressor. Use ``predict`` on a flat source weight vector."""

    def __init__(
        self,
        src_mean: np.ndarray,
        src_comp: np.ndarray,
        src_scale: np.ndarray,
        res_comp: np.ndarray,
        res_scale: np.ndarray,
        params,
        code: int,
        hidden: int,
    ) -> None:
        self.src_mean = src_mean
        self.src_comp = src_comp
        self.src_scale = src_scale
        self.res_comp = res_comp
        self.res_scale = res_scale
        self.params = params
        self.code = code
        self.hidden = hidden

    def predict(self, src_flat: np.ndarray) -> np.ndarray:
        units = unit_features(src_flat)
        z = (units - self.src_mean) @ self.src_comp.T / self.src_scale
        model = UnitNet(code=self.code, hidden=self.hidden)
        rz = np.asarray(model.apply({"params": self.params}, jnp.asarray(z)))
        residual = (rz * self.res_scale) @ self.res_comp  # back to unit space
        return units_to_flat(units + residual, src_flat)


def _pca(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vt[:k]


def fit_unit_regressor(
    src_train: np.ndarray,
    tgt_train: np.ndarray,
    code: int = 8,
    hidden: int = 32,
    steps: int = 2000,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> UnitRegressor:
    """Fit on seed-matched training pairs of flat weights, shapes (n_seeds, P)."""
    src_units = np.concatenate([unit_features(s) for s in src_train])
    res_units = np.concatenate(
        [unit_features(t) - unit_features(s) for s, t in zip(src_train, tgt_train, strict=True)]
    )
    src_mean, src_comp = _pca(src_units, code)
    zs = (src_units - src_mean) @ src_comp.T
    src_scale = zs.std(axis=0) + 1e-8
    zs = zs / src_scale

    # Residuals are not centred: zero is the identity, and decoding adds no mean back.
    _, _, vt = np.linalg.svd(res_units, full_matrices=False)
    res_comp = vt[:code]
    rzs = res_units @ res_comp.T
    res_scale = rzs.std(axis=0) + 1e-8
    rzs = rzs / res_scale

    params = UnitNet(code=code, hidden=hidden).init(jax.random.key(seed), jnp.asarray(zs))["params"]
    params = _train(
        params, jnp.asarray(zs), jnp.asarray(rzs), code, hidden, steps, lr, weight_decay
    )
    return UnitRegressor(src_mean, src_comp, src_scale, res_comp, res_scale, params, code, hidden)
