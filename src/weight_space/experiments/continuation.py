"""Continuation targets: is the target definition (and horizon) part of the gap?

The positive results in the literature differ from our setup in how the target is defined.
NiNo predicts parameters a few steps ahead *along the same run*; G.pt predicts one update.
Ours is an independent retrain at a larger size, with a different batch order. This script
changes only the target. The target becomes the source *continued* on the larger training
set for ``k`` steps (Adam, fresh optimiser), for several horizons ``k``.

Per horizon it reports, with 5-fold cross-validation over seeds:

- the achievable gain ``Gamma_k`` (accuracy of the continued model minus the source);
- the order-noise share ``rho_k = 0.5 E||A - B||^2 / E||A - src||^2`` from two continuations
  ``A`` and ``B`` that differ only in batch order (the predictability ceiling);
- for each predictor, the accuracy gain over copying, the fraction of ``Gamma_k`` closed,
  the weight error relative to copying, and the cosine with the true change.

Predictors: mean shift, per-unit regressor with weight loss only, per-unit regressor with
the functional loss (teacher = the continued model), and the oracle ``B`` (a second
continuation predicting ``A``), which is what a predictor that knew everything except the
batch order could reach.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.variants import fit_variant
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import accuracy_curves, one_hot

EVERY = 25
SRC_KEY = 10_000  # arbitrary keys for the two "sizes" in the zoo dict passed to fit_variant


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--src", type=int, default=10_000)
    parser.add_argument("--horizons", type=int, nargs="+", default=[25, 50, 100, 200, 400, 800])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--func-weight", type=float, default=10.0)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--code", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000, help="regressor training steps")
    parser.add_argument("--out", type=Path, default=Path("results/continuation"))
    parser.add_argument("--tag", default="continuation")
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, args.src)
    n = src.shape[0]
    seeds = np.arange(n)
    folds = np.array_split(seeds, args.folds)
    probe = splits.x_train[: args.probe]
    targets_onehot = one_hot(splits.y_train)
    acc_src = functional_accuracy(src, splits.x_test, splits.y_test)

    results: dict[str, dict] = {}
    for k in args.horizons:
        blocks = k // EVERY
        _, a = accuracy_curves(
            src, seeds, splits.x_train, targets_onehot, splits.x_test, splits.y_test, blocks, EVERY
        )
        _, b = accuracy_curves(
            src,
            seeds,
            splits.x_train,
            targets_onehot,
            splits.x_test,
            splits.y_test,
            blocks,
            EVERY,
            key_offset=1,
        )
        acc_a = functional_accuracy(a, splits.x_test, splits.y_test)
        gamma = seed_bootstrap(acc_a - acc_src)
        d_a, d_b = a - src, b - src
        mse_copy = float(((d_a.astype(np.float64)) ** 2).mean())
        rho = 0.5 * float(((a - b).astype(np.float64) ** 2).mean()) / mse_copy
        entry: dict = {
            "gamma_points": gamma.mean * 100,
            "noise_share_rho": rho,
            "cos_two_continuations": float(_cos(d_a, d_b).mean()),
        }

        zoo = {SRC_KEY: src, 100_000 + k: a}
        pair = (SRC_KEY, 100_000 + k)
        preds = {m: np.zeros_like(src) for m in ("mean_shift", "weight_only", "functional")}
        for held in folds:
            train = np.setdiff1d(seeds, held)
            preds["mean_shift"][held] = src[held] + (a[train] - src[train]).mean(axis=0)
            for name, fw in (("weight_only", 0.0), ("functional", args.func_weight)):
                reg = fit_variant(
                    zoo,
                    train,
                    [pair],
                    probe,
                    use_size=False,
                    func_weight=fw,
                    code=args.code,
                    steps=args.steps,
                )
                for s in held:
                    preds[name][s] = reg.predict(src[s], pair[0], pair[1])
        preds["oracle_B"] = b

        entry["methods"] = {}
        for m, p in preds.items():
            gain = functional_accuracy(p, splits.x_test, splits.y_test) - acc_src
            iv = seed_bootstrap(gain)
            entry["methods"][m] = {
                "gain_points": iv.mean * 100,
                "gain_low": iv.low * 100,
                "gain_high": iv.high * 100,
                "kappa": iv.mean / gamma.mean if gamma.mean else float("nan"),
                "weight_mse_vs_copy": float(((p - a).astype(np.float64) ** 2).mean()) / mse_copy,
                "cos_with_true_change": float(_cos(p - src, d_a).mean()),
            }
        results[str(k)] = entry
        f = entry["methods"]["functional"]
        print(
            f"k={k}: gamma={entry['gamma_points']:+.2f} rho={rho:.2f} | functional "
            f"{f['gain_points']:+.2f} kappa={f['kappa']:+.2f} cos={f['cos_with_true_change']:.2f}",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(results, indent=2))
    lines = [
        f"## Continuation targets from the {args.src} source ({args.folds}-fold, {n} seeds)",
        "",
        "Target = the source continued for k steps on the larger training set. gamma is the",
        "accuracy the continuation gains (points); rho is the order-noise share; the",
        "predictors are scored against copying. oracle_B is a second continuation (the ceiling).",
        "",
        "| k | gamma | rho | method | gain [95% CI] (pts) | kappa | MSE / copy | cos(true) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, e in results.items():
        for m, r in e["methods"].items():
            lines.append(
                f"| {k} | {e['gamma_points']:+.2f} | {e['noise_share_rho']:.2f} | {m} | "
                f"{r['gain_points']:+.2f} [{r['gain_low']:+.2f}, {r['gain_high']:+.2f}] | "
                f"{r['kappa']:+.2f} | {r['weight_mse_vs_copy']:.2f} | "
                f"{r['cos_with_true_change']:.2f} |"
            )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
