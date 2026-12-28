"""Functional floor: how good a network is the weight-space optimum of a weights-only predictor?

The best predictor under squared weight error is the conditional mean E[w_m | w_n]. If the target
varies with the batch order, that mean is an average of networks, which need not be a good
network. Here the target is drawn K times per seed (same initialisation, same data, only the
batch order changes) and we measure, for j = 1..K:

- the accuracy of the weight average of the first j draws (j = 1 is one target; large j
  approaches the conditional mean given the initialisation and the data);
- the accuracy of the ensemble of their predicted probabilities (the function-space average);
- how much two draws disagree: the fraction of test images with different predicted classes, and
  the mean KL between their output distributions; the same against the source for reference.

If the weight average loses accuracy as j grows, a predictor trained on weight error aims at a
worse network by construction, and the loss at large j bounds what such a predictor can reach.

Regimes: ``retrain`` reads K zoos at the target size that differ only in batch order (the main zoo
plus ``--alt-zoos``, trained with ``train_zoo --shuffle-offset``); ``continuation`` makes K
continuations of the source for ``--k`` steps with different batch-order keys.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.variants import teacher_logits
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.stats.report import md_table, write_report
from weight_space.training.finetune import continue_models
from weight_space.training.targets import REGIMES


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def disagreement(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """Per model, the fraction of images whose predicted class differs; logits are (K, N, C)."""
    return (la.argmax(-1) != lb.argmax(-1)).mean(axis=1)


def mean_kl(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """Per model, the mean over images of KL(p_a || p_b)."""
    pa, qa, qb = np.exp(log_softmax(la)), log_softmax(la), log_softmax(lb)
    return (pa * (qa - qb)).sum(-1).mean(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--regime", choices=REGIMES, default="retrain")
    parser.add_argument("--alt-zoos", type=Path, nargs="*", default=[], help="retrain draws")
    parser.add_argument("--k", type=int, default=200, help="continuation steps")
    parser.add_argument("--draws", type=int, default=8, help="continuation draws")
    parser.add_argument("--out", type=Path, default=Path("results/functional_floor"))
    parser.add_argument("--tag", default="floor")
    args = parser.parse_args()

    splits = load_dataset()
    xt, yt = splits.x_test, splits.y_test
    src, _ = load_zoo(args.zoo, HEADLINE[0])
    seeds = np.arange(src.shape[0])
    if args.regime == "retrain":
        draws = [load_zoo(z, HEADLINE[1])[0] for z in [args.zoo, *args.alt_zoos]]
    else:
        draws = [
            continue_models(
                src, seeds, splits.x_train, splits.y_train, xt, yt, args.k, key_offset=j
            )
            for j in range(args.draws)
        ]
    n_draws = len(draws)
    if n_draws < 2:
        raise SystemExit("need at least two draws of the target")

    acc_src = functional_accuracy(src, xt, yt)
    acc = [functional_accuracy(d, xt, yt) for d in draws]
    acc_tgt = np.mean(acc, axis=0)  # per seed, mean accuracy of a single draw
    gamma = float((acc_tgt - acc_src).mean())
    logits = [teacher_logits(d, xt) for d in draws]
    src_logits = teacher_logits(src, xt)

    rows, detail = [], {}
    for j in range(1, n_draws + 1):
        avg_w = np.mean(draws[:j], axis=0)
        acc_avg = functional_accuracy(avg_w, xt, yt)
        probs = np.mean([np.exp(log_softmax(lg)) for lg in logits[:j]], axis=0)
        acc_ens = (probs.argmax(-1) == yt[None, :]).mean(axis=1)
        d_avg, d_ens = seed_bootstrap(acc_avg - acc_tgt), seed_bootstrap(acc_ens - acc_tgt)
        detail[str(j)] = {
            "acc_weight_average": float(acc_avg.mean() * 100),
            "weight_average_minus_single": d_avg.points(),
            "acc_ensemble": float(acc_ens.mean() * 100),
            "ensemble_minus_single": d_ens.points(),
            "weight_average_loss_as_share_of_gain": float(-d_avg.mean / gamma) if gamma else None,
        }
        rows.append(
            (
                str(j),
                f"{acc_avg.mean() * 100:.2f}",
                d_avg.text(),
                f"{-d_avg.mean / gamma * 100:.0f}%" if gamma else "",
                f"{acc_ens.mean() * 100:.2f}",
                d_ens.text(),
            )
        )

    pairs = list(combinations(range(n_draws), 2))
    dis = np.mean([disagreement(logits[a], logits[b]) for a, b in pairs], axis=0)
    kl = np.mean([mean_kl(logits[a], logits[b]) for a, b in pairs], axis=0)
    dis_src = np.mean([disagreement(src_logits, lg) for lg in logits], axis=0)
    kl_src = np.mean([mean_kl(lg, src_logits) for lg in logits], axis=0)
    w_dist = np.mean([((draws[a] - draws[b]) ** 2).mean(axis=1) for a, b in pairs], axis=0)
    w_src = np.mean([((d - src) ** 2).mean(axis=1) for d in draws], axis=0)

    payload = {
        "regime": args.regime,
        "k": args.k,
        "draws": n_draws,
        "acc_source": float(acc_src.mean() * 100),
        "acc_single_target": float(acc_tgt.mean() * 100),
        "gamma_points": gamma * 100,
        "by_number_of_draws": detail,
        "disagreement_between_draws": float(dis.mean()),
        "disagreement_source_vs_draw": float(dis_src.mean()),
        "kl_between_draws": float(kl.mean()),
        "kl_draw_vs_source": float(kl_src.mean()),
        "weight_mse_between_draws": float(w_dist.mean()),
        "weight_mse_source_vs_draw": float(w_src.mean()),
    }
    regime = args.regime + (f" k={args.k}" if args.regime == "continuation" else "")
    lines = [
        f"## Functional floor, {regime}, {n_draws} draws per seed",
        "",
        f"Source {acc_src.mean() * 100:.2f}%, one target draw {acc_tgt.mean() * 100:.2f}% "
        f"(gain {gamma * 100:+.2f} points). Draws share the initialisation and data and differ "
        "only in batch order. Differences are against a single draw, in points, 95% CI over seeds.",
        "",
    ]
    lines += md_table(
        (
            "draws averaged",
            "weight average acc",
            "minus one draw",
            "loss / gain",
            "ensemble acc",
            "minus one draw",
        ),
        rows,
    )
    lines += [
        "",
        *md_table(
            ("between", "disagreement", "KL", "weight MSE"),
            [
                (
                    "two draws",
                    f"{dis.mean() * 100:.2f}%",
                    f"{kl.mean():.4f}",
                    f"{w_dist.mean():.3e}",
                ),
                (
                    "source and a draw",
                    f"{dis_src.mean() * 100:.2f}%",
                    f"{kl_src.mean():.4f}",
                    f"{w_src.mean():.3e}",
                ),
            ],
        ),
    ]
    write_report(args.out, args.tag, payload, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
