"""Cheap diagnostics: is predicting the large-data weights possible at all?

Modes (``--mode``):

- ``interp``: accuracy along the straight path ``w_src + a (w_tgt - w_src)`` using the
  TRUE target. If accuracy dips in the middle, a partial step in the right direction
  can still lose accuracy, which would explain why shrinking a predicted residual never
  helped. Oracle: needs the target, a diagnostic and not a method.
- ``noise``: compares the target with a second target trained from the SAME
  initialisation on the SAME data in a different batch order (``--alt-zoo``). If two
  such runs differ from each other as much as the source differs from the target, part of
  the target is order noise that no predictor can know. Writes the noise share of the
  source-target distance, and the accuracy of the average of the two runs.
- ``databudget``: how much plain fine-tuning of the source gains as it is given more
  labelled data (``--pools``), tuned on validation seeds 30-39 and scored on test seeds
  40-49. This bounds what a method that sees the new data could achieve with gradient
  steps. The pools are the first n images of the training pool, so they may overlap with
  a source model's own training subset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import accuracy_curves, one_hot

ALPHAS = tuple(round(a, 2) for a in np.arange(0.0, 1.21, 0.1))
POOLS = (512, 2048, 10_000, 100_000)  # capped at the training pool size
LRS = (1e-4, 3e-4, 1e-3)
EVERY, BLOCKS = 10, 20  # up to 200 steps


def _mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean(axis=1)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def run_interp(src, tgt, splits) -> tuple[dict, list[str]]:
    mean_acc, per_seed = [], []
    for a in ALPHAS:
        acc = functional_accuracy(src + a * (tgt - src), splits.x_test, splits.y_test)
        per_seed.append(acc)
        mean_acc.append(float(acc.mean()))
    grid = np.stack(per_seed, axis=1)  # (K, alphas)
    inside = grid[:, [i for i, a in enumerate(ALPHAS) if a <= 1.0]]
    barrier = np.minimum(grid[:, 0], grid[:, ALPHAS.index(1.0)]) - inside.min(axis=1)
    result = {
        "alphas": list(ALPHAS),
        "mean_accuracy": mean_acc,
        "mean_barrier": float(barrier.mean()),
        "monotone_fraction": float((np.diff(inside, axis=1) >= -1e-4).all(axis=1).mean()),
    }
    lines = [
        "| alpha | mean accuracy (%) |",
        "|---|---|",
        *[f"| {a:g} | {m * 100:.2f} |" for a, m in zip(ALPHAS, mean_acc, strict=True)],
        "",
        f"Mean barrier (lowest point on the path below the worse endpoint): "
        f"{result['mean_barrier'] * 100:.2f} points.",
        f"Seeds whose accuracy never dips along 0 <= alpha <= 1: "
        f"{result['monotone_fraction'] * 100:.0f}%.",
    ]
    return result, lines


def run_noise(src, tgt, alt, splits) -> tuple[dict, list[str]]:
    d_st, d_ta = _mse(src, tgt), _mse(tgt, alt)
    # If target = mu + noise, E||tgt - alt||^2 = 2 sigma^2, so sigma^2 = d_ta / 2.
    noise_share = (d_ta / 2) / d_st
    acc_t = functional_accuracy(tgt, splits.x_test, splits.y_test)
    acc_a = functional_accuracy(alt, splits.x_test, splits.y_test)
    acc_avg = functional_accuracy((tgt + alt) / 2, splits.x_test, splits.y_test)
    acc_s = functional_accuracy(src, splits.x_test, splits.y_test)
    result = {
        "mse_src_tgt": float(d_st.mean()),
        "mse_tgt_alt": float(d_ta.mean()),
        "cos_src_tgt": float(_cos(src, tgt).mean()),
        "cos_tgt_alt": float(_cos(tgt, alt).mean()),
        "noise_share_of_src_tgt_distance": float(noise_share.mean()),
        "acc_source": float(acc_s.mean()),
        "acc_target": float(acc_t.mean()),
        "acc_alt_target": float(acc_a.mean()),
        "acc_average_of_two_targets": float(acc_avg.mean()),
    }
    lines = [
        "| quantity | value |",
        "|---|---|",
        f"| weight MSE, source vs target | {result['mse_src_tgt']:.3e} |",
        f"| weight MSE, target vs same-init other-order target | {result['mse_tgt_alt']:.3e} |",
        f"| cosine, source vs target | {result['cos_src_tgt']:.3f} |",
        f"| cosine, target vs other-order target | {result['cos_tgt_alt']:.3f} |",
        f"| share of source-target distance that is order noise | "
        f"{result['noise_share_of_src_tgt_distance'] * 100:.0f}% |",
        f"| accuracy: source / target / other-order target (%) | {acc_s.mean() * 100:.2f} / "
        f"{acc_t.mean() * 100:.2f} / {acc_a.mean() * 100:.2f} |",
        f"| accuracy of the weight average of the two targets (%) | {acc_avg.mean() * 100:.2f} |",
    ]
    return result, lines


def run_databudget(src, splits, pools) -> tuple[dict, list[str]]:
    seeds = np.arange(src.shape[0])
    val, test = np.arange(30, 40), np.arange(40, 50)
    rows, lines = (
        [],
        [
            "| new data (images) | selected lr | selected steps | gain on test seeds [95% CI] |",
            "|---|---|---|---|",
        ],
    )
    for n_new in pools:
        n_new = min(n_new, len(splits.x_train))
        px, py = splits.x_train[:n_new], splits.y_train[:n_new]
        best = None
        for lr in LRS:
            curves, _ = accuracy_curves(
                src, seeds, px, one_hot(py), splits.x_test, splits.y_test, BLOCKS, EVERY, lr=lr
            )
            for b in range(1, BLOCKS + 1):
                gain = curves[:, b] - curves[:, 0]
                v = float(gain[val].mean())
                if best is None or v > best[0]:
                    best = (v, lr, b * EVERY, gain)
        assert best is not None
        _, lr, steps, gain = best
        iv = seed_bootstrap(gain[test])
        rows.append(
            {
                "n_new": n_new,
                "lr": lr,
                "steps": steps,
                "mean": iv.mean,
                "low": iv.low,
                "high": iv.high,
            }
        )
        lines.append(
            f"| {n_new} | {lr:g} | {steps} | "
            f"{iv.mean * 100:+.2f} [{iv.low * 100:+.2f}, {iv.high * 100:+.2f}] |"
        )
        print(lines[-1], flush=True)
    return {"rows": rows}, lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("interp", "noise", "databudget"), required=True)
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--alt-zoo", type=Path, default=Path("results/zoo_alt"))
    parser.add_argument("--src", type=int, default=HEADLINE[0])
    parser.add_argument("--tgt", type=int, default=HEADLINE[1])
    parser.add_argument("--pools", type=int, nargs="+", default=list(POOLS))
    parser.add_argument("--out", type=Path, default=Path("results/diagnostics"))
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, args.src)
    tgt, _ = load_zoo(args.zoo, args.tgt)
    if args.mode == "interp":
        result, lines = run_interp(src, tgt, splits)
    elif args.mode == "noise":
        alt, _ = load_zoo(args.alt_zoo, args.tgt)
        result, lines = run_noise(src, tgt, alt, splits)
    else:
        result, lines = run_databudget(src, splits, args.pools)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.mode}.json").write_text(json.dumps(result, indent=2))
    header = f"## Diagnostic: {args.mode}, {args.src} -> {args.tgt}\n"
    (args.out / f"{args.mode}.md").write_text(header + "\n" + "\n".join(lines) + "\n")
    print(header + "\n".join(lines))


if __name__ == "__main__":
    main()
