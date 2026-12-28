"""Forecast a larger-data model from a model's history along the dataset-size axis.

Instead of one source model, the predictor sees a short history, for example the 10k,
20k and 30k models of one seed, and forecasts the 60k model. Under shared
initialisation the hidden units of these models stay aligned, so a unit's history is
meaningful.

Per hidden unit, the input is the latest model's unit code plus the codes of the unit's
changes between consecutive history models. The network, loss and training loop are
those of ``variants`` (including the optional functional loss), so a run with a history
of length one is the ordinary per-unit regressor. That is what isolates the value of the
history.

Also here: ``fit_extrapolation``, a one-parameter linear baseline
``w_latest + c * (w_latest - w_previous)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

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
    output_bias,
    pca_cov,
    teacher_logits,
    train_units,
)


def _deltas(unit_hist: list[np.ndarray]) -> list[np.ndarray]:
    return [b - a for a, b in zip(unit_hist[:-1], unit_hist[1:], strict=True)]


class TrajectoryRegressor:
    def __init__(
        self, mean, comp, scale, d_basis, d_scale, res_comp, res_scale, params, code, hidden
    ):
        self.mean, self.comp, self.scale = mean, comp, scale
        self.d_basis, self.d_scale = d_basis, d_scale
        self.res_comp, self.res_scale = res_comp, res_scale
        self.params, self.code, self.hidden = params, code, hidden

    def _inputs(self, unit_hist: list[np.ndarray]) -> np.ndarray:
        z = [(unit_hist[-1] - self.mean) @ self.comp.T / self.scale]
        for j, d in enumerate(_deltas(unit_hist)):
            z.append(d @ self.d_basis.T / self.d_scale[j])
        return np.concatenate(z, axis=-1)

    def predict(self, history_flats: list[np.ndarray]) -> np.ndarray:
        """Forecast from one seed's history flats (earliest first); returns flat weights."""
        unit_hist = [unit_features(f) for f in history_flats]
        z = self._inputs(unit_hist)
        model = UnitNet(code=self.code, hidden=self.hidden)
        rz = np.asarray(apply_unit_net(model, self.params, jnp.asarray(z, jnp.float32)))
        residual = (rz * self.res_scale) @ self.res_comp
        return units_to_flat(unit_hist[-1] + residual, history_flats[-1])


def fit_trajectory(
    zoo: dict[int, np.ndarray],
    train_seeds: np.ndarray,
    history: list[int],
    target: int,
    probe_x: np.ndarray,
    func_weight: float,
    code: int = 16,
    hidden: int = 32,
    steps: int = 1000,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch: int = 64,
    probe_batch: int = 256,
    seed: int = 0,
) -> TrajectoryRegressor:
    """Fit on training seeds. ``history`` lists sizes, earliest first; ``target`` is larger."""
    seeds = [int(s) for s in train_seeds]
    latest = history[-1]
    hist_units = [np.stack([unit_features(zoo[n][s]) for s in seeds]) for n in history]
    tgt_u = np.stack([unit_features(zoo[target][s]) for s in seeds])
    u_latest = hist_units[-1]  # (I, H, D)
    res_u = tgt_u - u_latest
    b2 = np.stack([output_bias(zoo[latest][s]) for s in seeds]).astype(np.float32)

    mean, comp = pca_cov(u_latest.reshape(-1, UNIT_DIM), code, center=True)
    z_l = (u_latest.reshape(-1, UNIT_DIM) - mean) @ comp.T
    scale = z_l.std(axis=0) + 1e-8
    parts = [(z_l / scale).reshape(len(seeds), HIDDEN, code)]

    n = len(seeds)
    per_seed = [_deltas([h[i] for h in hist_units]) for i in range(n)]
    deltas = [np.stack([per_seed[i][j] for i in range(n)]) for j in range(len(history) - 1)]
    d_basis = np.zeros((code, UNIT_DIM))
    d_scale = []
    if deltas:
        stacked = np.concatenate([d.reshape(-1, UNIT_DIM) for d in deltas])
        _, d_basis = pca_cov(stacked, code, center=False)
        for d in deltas:
            c = d.reshape(-1, UNIT_DIM) @ d_basis.T
            sc = c.std(axis=0) + 1e-8
            d_scale.append(sc)
            parts.append((c / sc).reshape(len(seeds), HIDDEN, code))
    z = np.concatenate(parts, axis=-1)

    _, res_comp = pca_cov(res_u.reshape(-1, UNIT_DIM), code, center=False)
    rz = res_u @ res_comp.T
    res_scale = rz.reshape(-1, code).std(axis=0) + 1e-8
    rz = rz / res_scale

    if func_weight > 0:
        teacher = teacher_logits(np.stack([zoo[target][s] for s in seeds]), probe_x)
        teacher, probe = teacher.astype(np.float32), probe_x
    else:
        teacher = np.zeros((len(seeds), 1, 10), dtype=np.float32)
        probe = np.zeros((1, IN_DIM), dtype=np.float32)

    params = UnitNet(code=code, hidden=hidden).init(
        jax.random.key(seed), jnp.zeros((1, z.shape[-1]))
    )["params"]
    params, _ = train_units(
        params,
        jax.random.key(seed + 1),
        jnp.asarray(z, jnp.float32),
        jnp.zeros((len(seeds), 2), jnp.float32),
        jnp.asarray(rz, jnp.float32),
        jnp.asarray(u_latest, jnp.float32),
        jnp.asarray(b2),
        jnp.asarray(teacher),
        jnp.asarray(probe),
        jnp.asarray(res_comp, jnp.float32),
        jnp.asarray(res_scale, jnp.float32),
        steps=steps,
        batch=batch,
        probe_batch=probe_batch,
        use_size=False,
        func_weight=float(func_weight),
        code=code,
        hidden=hidden,
        lr=lr,
        weight_decay=weight_decay,
    )
    return TrajectoryRegressor(
        mean, comp, scale, d_basis, d_scale, res_comp, res_scale, params, code, hidden
    )


def fit_extrapolation(
    zoo: dict[int, np.ndarray], train_seeds: np.ndarray, history: list[int], target: int
) -> float:
    """Least-squares coefficient c in ``target - latest ~ c * (latest - previous)``."""
    latest, prev = history[-1], history[-2]
    d = np.stack([zoo[latest][s] - zoo[prev][s] for s in train_seeds]).astype(np.float64)
    r = np.stack([zoo[target][s] - zoo[latest][s] for s in train_seeds]).astype(np.float64)
    return float((d * r).sum() / (d * d).sum())
