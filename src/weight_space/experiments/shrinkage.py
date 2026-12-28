"""Residual shrinkage check.

For each pair, fit the regressor on each out-of-bag bootstrap resample and
predict ``source + lam * residual`` for several shrink factors ``lam``.

- lam = 0 is identity (the reference, so its difference is exactly zero).
- lam = 1 is the regressor from the main experiment.

If every lam > 0 is worse than identity, the predicted residual carries no
usable signal at this data scale. If a small lam beats identity, the regressor
has signal but overshoots.

Writes results/shrinkage.md and results/shrinkage.json.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from weight_space.core.data import SIZES, MnistSplits, load_dataset
from weight_space.core.evaluate import load_zoo
from weight_space.predictors.regressor import fit_regressor
from weight_space.stats.bootstrap import METRICS, interval, per_seed_metrics

LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RESAMPLES = 100


def shrink_bootstrap(
    src: np.ndarray,
    tgt: np.ndarray,
    splits: MnistSplits,
    n_resamples: int = RESAMPLES,
    seed: int = 0,
) -> dict[float, dict[str, dict]]:
    rng = np.random.default_rng(seed)
    k = src.shape[0]
    delta = tgt - src
    diffs: dict[float, dict[str, list[float]]] = {lam: {m: [] for m in METRICS} for lam in LAMBDAS}
    for _ in range(n_resamples):
        drawn = rng.integers(0, k, size=k)
        train_idx = np.unique(drawn)
        oob = np.setdiff1d(np.arange(k), train_idx)
        if oob.size == 0:
            continue
        reg = fit_regressor(src[train_idx], delta[train_idx])
        resid = reg.predict(src[oob])
        truth = tgt[oob]
        ident = per_seed_metrics(src[oob], truth, splits)
        for lam in LAMBDAS:
            pred = src[oob] + lam * resid
            m = per_seed_metrics(pred, truth, splits)
            for name in METRICS:
                diffs[lam][name].append(float(np.mean(m[name] - ident[name])))
    return {
        lam: {name: interval(np.asarray(v)).__dict__ for name, v in per.items()}
        for lam, per in diffs.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    splits = load_dataset()
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for src_n, tgt_n in combinations(SIZES, 2):
        key = f"{src_n}->{tgt_n}"
        src, _ = load_zoo(args.zoo, src_n)
        tgt, _ = load_zoo(args.zoo, tgt_n)
        results[key] = {str(lam): v for lam, v in shrink_bootstrap(src, tgt, splits).items()}
        acc = results[key]["0.5"]["test_accuracy"]
        print(key, "lam=0.5 accuracy diff", round(acc["mean"], 4), flush=True)

    (args.out / "shrinkage.json").write_text(json.dumps(results, indent=2))
    lines = [
        "## Shrinkage: source + λ·residual minus identity (95% CI)",
        "",
        "λ = 0 is identity (zero by construction). Accuracy: positive is better.",
        "",
        "| pair | λ | Δ accuracy | Δ cosine | Δ MSE |",
        "|---|---|---|---|---|",
    ]
    for key, per_lam in results.items():
        for lam in LAMBDAS:
            v = per_lam[str(lam)]
            cells = [
                f"{v[m]['mean']:+.4g} [{v[m]['low']:+.4g}, {v[m]['high']:+.4g}]"
                for m in ("test_accuracy", "cosine", "weight_mse")
            ]
            lines.append(f"| {key} | {lam} | " + " | ".join(cells) + " |")
    (args.out / "shrinkage.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out / 'shrinkage.md'}")


if __name__ == "__main__":
    main()
