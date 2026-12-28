"""Tuned fine-tuning baseline, with the same budget and protocol as the sweep.

The sweep tunes the functional regressor on validation seeds and scores it once on
held-out test seeds. For a fair comparison, the simple baseline gets the same:

- the same probe images (``--probe``, labelled), the same seed splits;
- its own tuning: learning rate and step count chosen on validation seeds 30-39;
- scored once on test seeds 40-49.

Baseline: fine-tune the source model on the labelled probe images with Adam.
Metric: accuracy difference from the source model itself, in points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import load_zoo
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import accuracy_curves, one_hot

LRS = (3e-5, 1e-4, 3e-4, 1e-3)
EVERY = 5
BLOCKS = 10  # up to 50 steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--out", type=Path, default=Path("results/sweep"))
    parser.add_argument("--tag", default="tuned_baseline")
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, HEADLINE[0])
    seeds = np.arange(src.shape[0])
    px, py = splits.x_train[: args.probe], splits.y_train[: args.probe]
    val, test = np.arange(30, 40), np.arange(40, 50)

    gains = {}  # (lr, steps) -> per-seed gain for all seeds
    for lr in LRS:
        curves, _ = accuracy_curves(
            src, seeds, px, one_hot(py), splits.x_test, splits.y_test, BLOCKS, EVERY, lr=lr
        )
        for b in range(1, BLOCKS + 1):
            gains[(lr, b * EVERY)] = curves[:, b] - curves[:, 0]

    # (lr, steps, mean validation gain), best first.
    grid = sorted(
        ((lr, st, float(g[val].mean())) for (lr, st), g in gains.items()), key=lambda r: -r[2]
    )
    best_lr, best_steps, _ = grid[0]
    iv = seed_bootstrap(gains[(best_lr, best_steps)][test])
    cfg = {"lr": best_lr, "steps": best_steps}
    m, lo, hi = iv.mean * 100, iv.low * 100, iv.high * 100
    print(f"selected {cfg}: test {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "grid": [{"lr": a, "steps": b, "val_gain": c} for a, b, c in grid],
        "final": {"config": cfg, "mean": iv.mean, "low": iv.low, "high": iv.high},
    }
    (args.out / f"{args.tag}.json").write_text(json.dumps(payload, indent=2))
    lines = [
        f"## Tuned fine-tuning baseline, {HEADLINE[0]} -> {HEADLINE[1]}",
        f"{args.probe} labelled probe images. Gain vs the source model, in points.",
        "Tuned on validation seeds 30-39, scored on test seeds 40-49.",
        "",
        "| lr | steps | val gain (pts) |",
        "|---|---|---|",
    ]
    for lr, st, g in grid[:8]:
        lines.append(f"| {lr:g} | {st} | {g * 100:+.2f} |")
    lines += ["", f"Selected {cfg}: test {m:+.2f} [{lo:+.2f}, {hi:+.2f}]"]
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
