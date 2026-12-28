"""Paired out-of-bag bootstrap over seeds, for ``method - identity`` differences.

Each resample draws K seeds with replacement. The method is fit on the drawn
seeds and scored on the seeds that were not drawn (out-of-bag), so no test seed
is ever seen in training. For each resample we take the mean per-seed difference
``method - identity`` over the out-of-bag seeds. The percentile interval over
resamples is the confidence interval.

Positive differences mean the method is worse than identity for lower-is-better
metrics. Cosine and accuracy are higher-is-better, so the sign is flipped on
report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from weight_space.core.data import MnistSplits
from weight_space.core.evaluate import functional_accuracy

METRICS = ("weight_mse", "cosine", "test_accuracy")


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n_resamples: int

    def points(self) -> dict[str, float]:
        """The interval in percentage points, for accuracy differences given as fractions."""
        return {"mean": self.mean * 100, "low": self.low * 100, "high": self.high * 100}

    def text(self) -> str:
        """``+0.26 [+0.21, +0.32]`` in percentage points."""
        return f"{self.mean * 100:+.2f} [{self.low * 100:+.2f}, {self.high * 100:+.2f}]"


def per_seed_metrics(
    pred: np.ndarray, truth: np.ndarray, splits: MnistSplits
) -> dict[str, np.ndarray]:
    """Metrics for each row, not averaged. Shapes (K,) each."""
    mse = np.mean((pred - truth) ** 2, axis=1)
    num = np.sum(pred * truth, axis=1)
    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(truth, axis=1) + 1e-12
    acc = functional_accuracy(pred, splits.x_test, splits.y_test)
    return {"weight_mse": mse, "cosine": num / den, "test_accuracy": acc}


def interval(values: np.ndarray, level: float = 0.95) -> Interval:
    alpha = (1 - level) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return Interval(
        mean=float(values.mean()), low=float(low), high=float(high), n_resamples=len(values)
    )


def oob_bootstrap_diffs(
    fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
    src: np.ndarray,
    tgt: np.ndarray,
    splits: MnistSplits,
    n_resamples: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Per-resample mean of (method - identity) over out-of-bag seeds.

    ``fit_predict(train_idx, eval_idx)`` returns predicted flat weights for
    ``eval_idx`` from a model fit on ``train_idx`` only.
    """
    rng = np.random.default_rng(seed)
    k = src.shape[0]
    out: dict[str, list[float]] = {m: [] for m in METRICS}
    for _ in range(n_resamples):
        drawn = rng.integers(0, k, size=k)
        train_idx = np.unique(drawn)
        oob = np.setdiff1d(np.arange(k), train_idx)
        if oob.size == 0:
            continue
        truth = tgt[oob]
        method = per_seed_metrics(fit_predict(train_idx, oob), truth, splits)
        ident = per_seed_metrics(src[oob], truth, splits)
        for m in METRICS:
            out[m].append(float(np.mean(method[m] - ident[m])))
    return {m: np.asarray(v) for m, v in out.items()}


def seed_bootstrap(
    diffs: np.ndarray, n_resamples: int = 2000, seed: int = 0, level: float = 0.95
) -> Interval:
    """Percentile bootstrap of the mean of per-seed differences.

    For methods with no fitting step (such as fine-tuning a source), the paired
    quantity is simply ``method - identity`` per seed, resampled over seeds.
    """
    rng = np.random.default_rng(seed)
    k = len(diffs)
    means = np.array([diffs[rng.integers(0, k, size=k)].mean() for _ in range(n_resamples)])
    return interval(means, level)
