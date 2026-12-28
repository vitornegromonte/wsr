"""Bootstrap evaluation of the per-unit regressor against identity.

Uses the same paired out-of-bag bootstrap as the main experiment, so the result
can be compared directly with the flat-PCA regressor's interval. Headline pair by
default; pass --src/--tgt for another pair.

Writes results/unit_regressor.md and results/unit_regressor.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import load_zoo
from weight_space.predictors.unit_regressor import fit_unit_regressor
from weight_space.stats.bootstrap import interval, oob_bootstrap_diffs

RESAMPLES = 100


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--src", type=int, default=HEADLINE[0])
    parser.add_argument("--tgt", type=int, default=HEADLINE[1])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, args.src)
    tgt, _ = load_zoo(args.zoo, args.tgt)

    def fit_predict(train_idx, eval_idx):
        reg = fit_unit_regressor(src[train_idx], tgt[train_idx], steps=args.steps)
        return np.stack([reg.predict(s) for s in src[eval_idx]])

    diffs = oob_bootstrap_diffs(fit_predict, src, tgt, splits, RESAMPLES)
    result = {m: interval(v).__dict__ for m, v in diffs.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    key = f"{args.src}->{args.tgt}"
    (args.out / "unit_regressor.json").write_text(json.dumps({key: result}, indent=2))
    lines = [
        f"## Per-unit regressor, {key}: method minus identity (95% CI)",
        "",
        "| metric | mean | 95% CI |",
        "|---|---|---|",
    ]
    for m in ("weight_mse", "cosine", "test_accuracy"):
        v = result[m]
        lines.append(f"| {m} | {v['mean']:+.4g} | [{v['low']:+.4g}, {v['high']:+.4g}] |")
    (args.out / "unit_regressor.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
