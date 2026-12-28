"""CWUP experiments: does a summary of the new data let the predictor learn the update?

Internal experiments, in the order of the proposal:

1. Z1 (general statistics), 2. Z2 (gradient statistics), 3. Z3 (structured gradient statistics),
   each against the weights-only control Z0;
4. weight loss, 5. functional loss, 6. combined loss, for every level;
7. contrastive learning between seeds (combined loss plus an InfoNCE term on the change in outputs).

Two target regimes (``--regime``): ``retrain`` (an independent retrain at the larger size, where a
weights-only predictor closes about 7% of the gap) and ``continuation`` (the source continued for
``--k`` steps, where it works on MNIST).

Budget matching. Every level that uses the new data uses the same labelled sample of ``--budget``
images per seed, drawn from images outside the seed's own small training set and outside the
probe images. The fine-tuning baseline is trained on that same sample, with its learning rate and
step count chosen to favour it (best on the seeds it is scored on). The probe images for the
functional and contrastive losses are the first ``--probe`` pool images, disjoint from every
sample.

5-fold cross-validation over seeds: a seed is always predicted by a predictor that never saw it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE, POOL
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.experiments.specificity import own_other, residual_cosines
from weight_space.predictors.cwup import fit_cwup
from weight_space.predictors.new_data import LEVELS, compute_stats, sample_new_data
from weight_space.predictors.variants import teacher_logits
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import continue_models, finetune_per_seed


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--regime", choices=("retrain", "continuation"), default="retrain")
    parser.add_argument("--k", type=int, default=200, help="continuation steps")
    parser.add_argument(
        "--budget", type=int, default=2048, help="labelled new-data images per seed"
    )
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--levels", nargs="+", default=list(LEVELS))
    parser.add_argument("--contrastive-levels", nargs="*", default=list(LEVELS))
    parser.add_argument("--mu", type=float, default=1.0, help="weight of the contrastive term")
    parser.add_argument("--lam-f", type=float, default=10.0, help="weight of the functional loss")
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=("weight", "functional", "combined"),
        default=["weight", "functional", "combined"],
    )
    parser.add_argument(
        "--shuffle-stats",
        action="store_true",
        help="control: give each seed another seed's new-data statistics",
    )
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="a previous run's JSON; report the paired per-seed difference for shared configs",
    )
    parser.add_argument(
        "--contrastive-variants",
        nargs="*",
        default=[],
        help="extra contrastive runs as mode:mu, e.g. dot:0.1 cosine:0.3 (combined loss)",
    )
    parser.add_argument("--variant-levels", nargs="+", default=["Z0", "Z2"])
    parser.add_argument("--warmup", type=float, default=0.5, help="ramp fraction for variants")
    parser.add_argument("--code", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("results/cwup"))
    parser.add_argument("--tag", default="cwup")
    args = parser.parse_args()

    splits = load_dataset()
    n_src = HEADLINE[0]
    src, _ = load_zoo(args.zoo, n_src)
    n = src.shape[0]
    seeds = np.arange(n)
    folds = np.array_split(seeds, args.folds)
    probe = splits.x_train[: args.probe]
    acc_src = functional_accuracy(src, splits.x_test, splits.y_test)

    if args.regime == "retrain":
        tgt, _ = load_zoo(args.zoo, HEADLINE[1])
    else:
        tgt = continue_models(
            src, seeds, splits.x_train, splits.y_train, splits.x_test, splits.y_test, args.k
        )
    gamma = float((functional_accuracy(tgt, splits.x_test, splits.y_test) - acc_src).mean())
    d_true = tgt - src
    mse_copy = float((d_true.astype(np.float64) ** 2).mean())
    src_logits = teacher_logits(src, splits.x_test)
    tgt_logits = teacher_logits(tgt, splits.x_test)

    # The labelled new-data sample, shared by every level and by the fine-tuning baseline.
    idx = sample_new_data(seeds, n_src, args.budget, args.probe, POOL)
    bx, by = splits.x_train[idx], splits.y_train[idx]
    stats = compute_stats(src, bx, by)
    if args.shuffle_stats:
        shift = int(np.random.default_rng(0).integers(1, n))  # a cyclic shift has no fixed point
        stats = stats.permuted(np.roll(np.arange(n), shift))
        print(f"statistics shuffled across seeds (shift {shift})", flush=True)
    print(f"regime={args.regime} gamma={gamma * 100:+.2f} pts; stats ready", flush=True)

    gains: dict[str, np.ndarray] = {}
    detail: dict[str, dict] = {}

    def score(name: str, pred: np.ndarray) -> None:
        gain = functional_accuracy(pred, splits.x_test, splits.y_test) - acc_src
        gains[name] = gain
        p_logits = teacher_logits(pred, splits.x_test)
        res_gap = np.full(n, np.nan)
        logit_gap = np.full(n, np.nan)
        for held in folds:
            o, t = own_other(residual_cosines((pred - src)[held], d_true[held]))
            res_gap[held] = o - t
            dl_hat = (p_logits[held] - src_logits[held]).reshape(len(held), -1)
            dl_true = (tgt_logits[held] - src_logits[held]).reshape(len(held), -1)
            o, t = own_other(residual_cosines(dl_hat, dl_true))
            logit_gap[held] = o - t
        iv = seed_bootstrap(gain)
        detail[name] = {
            "gain_points": iv.mean * 100,
            "gain_low": iv.low * 100,
            "gain_high": iv.high * 100,
            "kappa": iv.mean / gamma if gamma else float("nan"),
            "weight_mse_vs_copy": float(((pred - tgt).astype(np.float64) ** 2).mean()) / mse_copy,
            "cos_with_true_change": float(cos_rows(pred - src, d_true).mean()),
            "residual_gap": float(np.nanmean(res_gap)),
            "logit_change_gap": float(np.nanmean(logit_gap)),
        }
        print(f"{name}: {iv.mean * 100:+.2f} pts kappa={detail[name]['kappa']:+.2f}", flush=True)

    # Baselines: mean shift (cross-validated) and budget-matched fine-tuning.
    mean_shift = np.zeros_like(src)
    for held in folds:
        train = np.setdiff1d(seeds, held)
        mean_shift[held] = src[held] + (tgt[train] - src[train]).mean(axis=0)
    score("baseline|mean_shift", mean_shift)
    best = None
    for lr in (1e-4, 3e-4, 1e-3):
        curves, finals = finetune_per_seed(
            src, seeds, bx, by, splits.x_test, splits.y_test, blocks=10, every=10, lr=lr
        )
        for b in range(1, 11):
            mean_gain = float((curves[:, b] - curves[:, 0]).mean())
            if best is None or mean_gain > best[0]:
                best = (mean_gain, lr, b * 10, curves[:, b] - curves[:, 0])
    assert best is not None
    gains["baseline|finetune"] = best[3]
    iv = seed_bootstrap(best[3])
    detail["baseline|finetune"] = {
        "gain_points": iv.mean * 100,
        "gain_low": iv.low * 100,
        "gain_high": iv.high * 100,
        "kappa": iv.mean / gamma if gamma else float("nan"),
        "setting": {"lr": best[1], "steps": best[2], "images": args.budget},
    }
    print(
        f"baseline|finetune: {iv.mean * 100:+.2f} pts (lr={best[1]}, steps={best[2]})", flush=True
    )

    losses = {"weight": (1.0, 0.0), "functional": (0.0, 1.0), "combined": (1.0, args.lam_f)}
    # (level, loss, mu, mode, warm-up fraction, name)
    configs = [
        (lv, ln, 0.0, "cosine", 0.0, f"{lv}|{ln}") for lv in args.levels for ln in args.losses
    ]
    configs += [
        (lv, "combined", args.mu, "cosine", 0.0, f"{lv}|combined+contrastive")
        for lv in args.contrastive_levels
    ]
    for variant in args.contrastive_variants:
        mode, mu_text = variant.split(":")
        configs += [
            (
                lv,
                "combined",
                float(mu_text),
                mode,
                args.warmup,
                f"{lv}|combined+contrastive-{mode}{float(mu_text):g}",
            )
            for lv in args.variant_levels
        ]
    for level, loss_name, mu, mode, warm, name in configs:
        lam_w, lam_f = losses[loss_name]
        pred = np.zeros_like(src)
        for held in folds:
            train = np.setdiff1d(seeds, held)
            reg = fit_cwup(
                src,
                tgt,
                stats,
                train,
                level,
                probe,
                lam_w=lam_w,
                lam_f=lam_f,
                mu_c=mu,
                cmode=mode,
                warm=warm,
                code=args.code,
                steps=args.steps,
            )
            pred[held] = reg.predict(src, stats, held)
        score(name, pred)

    # Paired comparisons: against the same loss at Z0, and against fine-tuning.
    for name in detail:
        if name.startswith("baseline"):
            continue
        level, rest = name.split("|")
        z0 = f"Z0|{rest}"
        if level != "Z0" and z0 in gains:
            d = seed_bootstrap(gains[name] - gains[z0])
            detail[name]["vs_Z0_points"] = {
                "mean": d.mean * 100,
                "low": d.low * 100,
                "high": d.high * 100,
            }
        d = seed_bootstrap(gains[name] - gains["baseline|finetune"])
        detail[name]["vs_finetune_points"] = {
            "mean": d.mean * 100,
            "low": d.low * 100,
            "high": d.high * 100,
        }

    if args.compare_with is not None:
        reference = json.loads(args.compare_with.read_text())["per_seed_gains"]
        for name in detail:
            if name in reference and not name.startswith("baseline"):
                d = seed_bootstrap(gains[name] - np.asarray(reference[name]))
                detail[name]["vs_reference_points"] = {
                    "mean": d.mean * 100,
                    "low": d.low * 100,
                    "high": d.high * 100,
                }

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "regime": args.regime,
        "k": args.k,
        "gamma_points": gamma * 100,
        "results": detail,
        "per_seed_gains": {k: v.tolist() for k, v in gains.items()},
    }
    (args.out / f"{args.tag}.json").write_text(json.dumps(payload, indent=2))

    def row(*cells: str) -> str:
        return "| " + " | ".join(cells) + " |"

    header = (
        "config",
        "gain [95% CI]",
        "kappa",
        "vs Z0 same loss",
        "vs fine-tune",
        "vs reference run",
        "cos(true)",
        "logit gap",
    )
    lines = [
        f"## CWUP, regime {args.regime}"
        + (f" k={args.k}" if args.regime == "continuation" else "")
        + (" (statistics shuffled across seeds)" if args.shuffle_stats else ""),
        "",
        f"Target gains {gamma * 100:+.2f} points over the source. Labelled new-data sample: "
        f"{args.budget} images per seed, shared by every level and by the fine-tuning baseline.",
        "Gains are in points over copying. 'vs' columns are paired differences, with 95% CIs.",
        "",
        row(*header),
        row(*["---"] * len(header)),
    ]

    def fmt(d: dict | None) -> str:
        return f"{d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]" if d else ""

    for name, r in detail.items():
        ci = f"{r['gain_points']:+.2f} [{r['gain_low']:+.2f}, {r['gain_high']:+.2f}]"
        lines.append(
            row(
                name,
                ci,
                f"{r['kappa']:+.2f}",
                fmt(r.get("vs_Z0_points")),
                fmt(r.get("vs_finetune_points")),
                fmt(r.get("vs_reference_points")),
                f"{r['cos_with_true_change']:.2f}" if "cos_with_true_change" in r else "",
                f"{r['logit_change_gap']:+.3f}" if "logit_change_gap" in r else "",
            )
        )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
