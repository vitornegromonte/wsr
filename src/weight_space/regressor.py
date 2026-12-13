"""PCA-compressed MLP regressor from source-size weights to target-size weights.

Pipeline
1. PCA on the source weights and on the target weights (fit on training seeds).
2. A small MLP maps source PCA coefficients to target PCA coefficients.
3. The predicted coefficients are decoded back to full flat weight vectors.

Training pairs are seed-matched: model ``s`` at size n is paired with model ``s``
at size m. With ~50 seeds this is a small dataset, so the regressor is kept small
and trained with weight decay.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax
from jaxtyping import Array, Float


def _call(model: nn.Module, params: Any, x: Array) -> Array:
    # Flax's stubs type apply() loosely; without mutable collections it returns the array.
    return cast(Array, model.apply({"params": params}, x))


@dataclass(frozen=True)
class PCA:
    mean: np.ndarray  # (p,)
    components: np.ndarray  # (k, p)

    @classmethod
    def fit(cls, x: np.ndarray, k: int) -> PCA:
        mean = x.mean(axis=0)
        # Economy SVD on the (models, p) matrix; models << p, so this is cheap.
        _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
        return cls(mean=mean, components=vt[:k])

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) @ self.components.T

    def decode(self, z: np.ndarray) -> np.ndarray:
        return z @ self.components + self.mean


class RegressorMLP(nn.Module):
    hidden: Sequence[int]
    out_dim: int

    @nn.compact
    def __call__(self, z: Float[Array, "batch k_in"]) -> Float[Array, "batch k_out"]:
        for width in self.hidden:
            z = nn.gelu(nn.Dense(width)(z))
        return nn.Dense(self.out_dim)(z)


@dataclass(frozen=True)
class Regressor:
    src_pca: PCA
    tgt_pca: PCA
    params: Any
    hidden: tuple[int, ...]
    src_scale: np.ndarray
    tgt_scale: np.ndarray

    def predict(self, src_flat: np.ndarray) -> np.ndarray:
        z = self.src_pca.encode(src_flat) / self.src_scale
        model = RegressorMLP(hidden=self.hidden, out_dim=self.tgt_scale.shape[0])
        out = np.asarray(_call(model, self.params, jnp.asarray(z)))
        return self.tgt_pca.decode(out * self.tgt_scale)


@partial(jax.jit, static_argnames=("hidden", "out_dim", "steps", "lr", "weight_decay"))
def _train(
    params: Any,
    xs: Float[Array, "n k"],
    ys: Float[Array, "n k"],
    hidden: tuple[int, ...],
    out_dim: int,
    steps: int,
    lr: float,
    weight_decay: float,
) -> Any:
    """All optimizer steps in one compiled loop (no per-step Python dispatch)."""
    model = RegressorMLP(hidden=hidden, out_dim=out_dim)
    opt = optax.adamw(lr, weight_decay=weight_decay)

    def loss_fn(p):
        return jnp.mean((_call(model, p, xs) - ys) ** 2)

    def step(carry, _):
        p, s = carry
        grads = jax.grad(loss_fn)(p)
        updates, s = opt.update(grads, s, p)
        return (optax.apply_updates(p, updates), s), None

    (params, _), _ = lax.scan(step, (params, opt.init(params)), None, length=steps)
    return params


def fit_regressor(
    src_train: np.ndarray,
    tgt_train: np.ndarray,
    k: int = 16,
    hidden: Sequence[int] = (128,),
    steps: int = 3000,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> Regressor:
    """Fit the PCA encoders and the coefficient MLP on seed-matched training pairs."""
    k = min(k, src_train.shape[0] - 1)
    src_pca = PCA.fit(src_train, k)
    tgt_pca = PCA.fit(tgt_train, k)
    z_src = src_pca.encode(src_train)
    z_tgt = tgt_pca.encode(tgt_train)
    # Per-coordinate scale keeps every PCA direction on a comparable scale.
    src_scale = z_src.std(axis=0) + 1e-8
    tgt_scale = z_tgt.std(axis=0) + 1e-8
    xs = jnp.asarray(z_src / src_scale)
    ys = jnp.asarray(z_tgt / tgt_scale)

    model = RegressorMLP(hidden=tuple(hidden), out_dim=k)
    params = model.init(jax.random.key(seed), xs)["params"]
    params = _train(params, xs, ys, tuple(hidden), k, steps, lr, weight_decay)

    return Regressor(
        src_pca=src_pca,
        tgt_pca=tgt_pca,
        params=params,
        hidden=tuple(hidden),
        src_scale=src_scale,
        tgt_scale=tgt_scale,
    )
