"""Does a model's history along the dataset-size axis help forecast a larger model?

For each history (for example 10k, 20k, 30k) and one target size, every method is scored
against copying the LATEST model in the history (the strongest simple baseline there),
with the paired out-of-bag bootstrap over seeds:

- ``extrapolate``: ``w_latest + c (w_latest - w_previous)``, c fitted on training seeds;
- ``mean_shift``: ``w_latest`` plus the mean residual over training seeds;
- ``pair``: the per-unit regressor with the latest model only (history of length one);
- ``trajectory``: the same regressor given the whole history.

``pair`` and ``trajectory`` share architecture, loss and training loop, so their
difference is the value of the history. Both use the tuned functional setting by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import load_zoo
from weight_space.predictors.baselines import mean_shift_prediction
from weight_space.predictors.trajectory import fit_extrapolation, fit_trajectory
from weight_space.stats.bootstrap import interval, oob_bootstrap_diffs

METRICS = ("weight_mse", "cosine", "test_accuracy")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--target", type=int, default=HEADLINE[1])
    parser.add_argument(
        "--history",
        type=int,
        nargs="+",
        action="append",
        required=True,
        help="sizes, earliest first; repeat the flag for several histories",
    )
    parser.add_argument("--func-weight", type=float, default=10.0)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--code", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--resamples", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results/trajectory"))
    parser.add_argument("--tag", default="trajectory")
    args = parser.parse_args()

    splits = load_dataset()
    probe = splits.x_train[: args.probe]
    needed = sorted({n for h in args.history for n in h} | {args.target})
    zoo = {n: load_zoo(args.zoo, n)[0] for n in needed}

    results: dict[str, dict] = {}
    for history in args.history:
        key = "+".join(str(n // 1000) + "k" for n in history) + f"->{args.target // 1000}k"
        latest = history[-1]
        src, tgt = zoo[latest], zoo[args.target]

        def fit_predict_factory(method: str, history=history, latest=latest, src=src, tgt=tgt):
            def fit_predict(train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
                if method == "mean_shift":
                    return mean_shift_prediction(src, tgt, train_idx, eval_idx)
                if method == "extrapolate":
                    c = fit_extrapolation(zoo, train_idx, history, args.target)
                    prev = zoo[history[-2]]
                    return src[eval_idx] + c * (src[eval_idx] - prev[eval_idx])
                hist = history if method == "trajectory" else [latest]
                reg = fit_trajectory(
                    zoo,
                    train_idx,
                    hist,
                    args.target,
                    probe,
                    args.func_weight,
                    code=args.code,
                    steps=args.steps,
                )
                return np.stack([reg.predict([zoo[n][s] for n in hist]) for s in eval_idx])

            return fit_predict

        results[key] = {}
        methods = ["mean_shift", "pair", "trajectory"] + (
            ["extrapolate"] if len(history) > 1 else []
        )
        for method in methods:
            diffs = oob_bootstrap_diffs(
                fit_predict_factory(method), src, tgt, splits, args.resamples
            )
            results[key][method] = {m: interval(diffs[m]).__dict__ for m in METRICS}
            a = results[key][method]["test_accuracy"]
            print(
                f"{key} {method}: {a['mean'] * 100:+.2f} "
                f"[{a['low'] * 100:+.2f}, {a['high'] * 100:+.2f}]",
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(results, indent=2))
    lines = [
        "## History along the size axis, gain vs copying the latest model (95% CI, points)",
        "",
        "| history -> target | method | accuracy | cosine (x100) | weight MSE (x1e-4) |",
        "|---|---|---|---|---|",
    ]
    for key, per in results.items():
        for method, r in per.items():
            acc, cos, mse = r["test_accuracy"], r["cosine"], r["weight_mse"]
            lines.append(
                f"| {key} | {method} | {acc['mean'] * 100:+.2f} [{acc['low'] * 100:+.2f}, "
                f"{acc['high'] * 100:+.2f}] | {cos['mean'] * 100:+.2f} | {mse['mean'] * 1e4:+.3f} |"
            )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
