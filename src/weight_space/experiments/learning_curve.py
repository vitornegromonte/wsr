"""Learning curve over the number of seeds (H4), for one size pair.

Uses the first n seeds of a larger zoo (seed i's model is the same no matter how
many seeds are trained), and reports the paired out-of-bag bootstrap difference
from identity for each method at each n.

If the regressor's gap to identity shrinks toward zero, or changes sign, as n
grows, the earlier negative result is a data limit rather than a method limit.

Writes results/learning_curve.md and results/learning_curve.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import load_zoo
from weight_space.experiments.main_pair import _fit_predict_fn
from weight_space.stats.bootstrap import interval, oob_bootstrap_diffs

SEED_COUNTS = (10, 25, 50, 100, 200)
METHODS = ("mean_shift", "ridge", "regressor")
RESAMPLES = {"mean_shift": 300, "ridge": 300, "regressor": 100}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo_200"))
    parser.add_argument("--src", type=int, default=HEADLINE[0])
    parser.add_argument("--tgt", type=int, default=HEADLINE[1])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    splits = load_dataset()
    src_all, _ = load_zoo(args.zoo, args.src)
    tgt_all, _ = load_zoo(args.zoo, args.tgt)
    args.out.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for n in SEED_COUNTS:
        if n > src_all.shape[0]:
            continue
        src, tgt = src_all[:n], tgt_all[:n]
        results[str(n)] = {}
        for method in METHODS:
            diffs = oob_bootstrap_diffs(
                _fit_predict_fn(method, src, tgt),
                src,
                tgt,
                splits,
                RESAMPLES[method],
            )
            results[str(n)][method] = {m: interval(v).__dict__ for m, v in diffs.items()}
        acc = results[str(n)]["regressor"]["test_accuracy"]
        print(
            f"n={n} regressor Δacc {acc['mean']:+.4f} [{acc['low']:+.4f}, {acc['high']:+.4f}]",
            flush=True,
        )

    (args.out / "learning_curve.json").write_text(json.dumps(results, indent=2))
    lines = [
        f"## Learning curve: {args.src} → {args.tgt}, method minus identity (95% CI)",
        "",
        "Positive MSE difference = worse. Positive cosine or accuracy = better.",
        "",
        "| seeds | method | Δ MSE | Δ cosine | Δ accuracy |",
        "|---|---|---|---|---|",
    ]
    for n, per in results.items():
        for method in METHODS:
            cells = []
            for m in ("weight_mse", "cosine", "test_accuracy"):
                v = per[method][m]
                cells.append(f"{v['mean']:+.4g} [{v['low']:+.4g}, {v['high']:+.4g}]")
            lines.append(f"| {n} | {method} | " + " | ".join(cells) + " |")
    (args.out / "learning_curve.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out / 'learning_curve.md'}")


if __name__ == "__main__":
    main()
