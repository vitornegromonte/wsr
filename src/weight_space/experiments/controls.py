"""Cost-matched baselines for the functional-loss regressor.

The functional loss gives the regressor teacher outputs on a few probe images. A
fair question is whether simply *fine-tuning the source* on those same images does
better. This script measures that, per seed, with a paired bootstrap against
identity (the source model itself).

Baselines (probe images are the first ``--probe`` images of the training pool):

- ``ft_labels``: fine-tune the source on the labelled probe images. Legitimate: it
  uses only information available at test time.
- ``ft_oracle_distill``: fine-tune the source to match its own true target model's
  outputs on the probe images. This is an ORACLE (it needs the target model at test
  time), shown only as a reference ceiling for the same information.

Each is run for several step counts and learning rates. The best setting on the
test seeds is reported next to the rest, which favours the baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import load_zoo
from weight_space.predictors.variants import teacher_logits
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import accuracy_curves, one_hot

STEPS = (10, 50, 200)
EVERY = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--src", type=int, default=HEADLINE[0])
    parser.add_argument("--tgt", type=int, default=HEADLINE[1])
    parser.add_argument("--probe", type=int, default=512)
    parser.add_argument("--out", type=Path, default=Path("results/controls"))
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, args.src)
    tgt, _ = load_zoo(args.zoo, args.tgt)
    seeds = np.arange(src.shape[0])
    px, py = splits.x_train[: args.probe], splits.y_train[: args.probe]
    blocks = max(STEPS) // EVERY

    rows = []

    def record(name: str, lr: float, curves: np.ndarray) -> None:
        base = curves[:, 0]  # accuracy before any step = identity
        for steps in STEPS:
            diff = curves[:, steps // EVERY] - base
            iv = seed_bootstrap(diff)
            rows.append(
                {
                    "method": name,
                    "lr": lr,
                    "steps": steps,
                    "mean": iv.mean,
                    "low": iv.low,
                    "high": iv.high,
                }
            )
            print(f"{name} lr={lr:g} steps={steps}: {iv.mean * 100:+.2f} pts", flush=True)

    labels = one_hot(py)  # (probe, 10), shared by all models
    teacher_probs = np.asarray(jax.nn.softmax(teacher_logits(tgt, px)))  # (K, probe, 10)
    for lr in (1e-4, 1e-3):
        c, _ = accuracy_curves(
            src, seeds, px, labels, splits.x_test, splits.y_test, blocks, EVERY, lr=lr
        )
        record("ft_labels", lr, c)
        c, _ = accuracy_curves(
            src,
            seeds,
            px,
            teacher_probs.astype(np.float32),
            splits.x_test,
            splits.y_test,
            blocks,
            EVERY,
            lr=lr,
        )
        record("ft_oracle_distill", lr, c)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "finetune_baselines.json").write_text(json.dumps(rows, indent=2))
    lines = [
        f"## Fine-tuning the source on {args.probe} probe images, {args.src} -> {args.tgt}",
        "",
        "Accuracy difference from the source model itself, in points (95% CI over seeds).",
        "`ft_oracle_distill` uses the true target model at test time: a ceiling, not a method.",
        "",
        "| method | lr | steps | delta accuracy [95% CI] |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['lr']:g} | {r['steps']} | "
            f"{r['mean'] * 100:+.2f} [{r['low'] * 100:+.2f}, {r['high'] * 100:+.2f}] |"
        )
    (args.out / "finetune_baselines.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
