"""Why does the continuation regime work? Three tests of the hypothesis behind E18.

E18 found that a weights-only predictor beats copying when the target is the source
*continued* for k steps, but not when it is an independent retrain. The hypothesis (not yet
tested) is that a continuation step is mostly a function of the current weights, namely the
population gradient, which a regressor can learn across seeds for a fixed task. This script
checks three consequences, per horizon ``k``, with 5-fold cross-validation over seeds:

1. **Gradient alignment.** If the regressor learns a task-specific update rule, its predicted
   change should align with the negative loss gradient at the source on the full training
   data, as the true change does. Reported as cos(predicted change, -grad) and with
   sign(-grad), since Adam steps are closer to the latter, next to the true change's own
   alignment.
2. **Teacher ablation (E10 repeated).** The functional loss with the true teacher against
   another seed's continuation as teacher.
3. **Seed-specificity (E17 repeated).** Is the predicted change closer to its own seed's true
   change than to another's, in weights and in the network's outputs.

The gradient is an analysis quantity only; no predictor uses it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.experiments.specificity import own_other, residual_cosines
from weight_space.predictors.variants import fit_variant, teacher_logits
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import continue_models, negative_gradient

SRC_KEY = 10_000


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine between matching rows of ``a`` and ``b``."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--src", type=int, default=10_000)
    parser.add_argument("--horizons", type=int, nargs="+", default=[100, 400])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--func-weight", type=float, default=10.0)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--code", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("results/continuation_tests"))
    parser.add_argument("--tag", default="continuation_tests")
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, args.src)
    n = src.shape[0]
    seeds = np.arange(n)
    folds = np.array_split(seeds, args.folds)
    probe = splits.x_train[: args.probe]
    acc_src = functional_accuracy(src, splits.x_test, splits.y_test)
    src_logits = teacher_logits(src, splits.x_test)
    neg_grad = negative_gradient(src, splits.x_train, splits.y_train)
    sign_grad = np.sign(neg_grad)

    results: dict[str, dict] = {}
    for k in args.horizons:
        a = continue_models(
            src, seeds, splits.x_train, splits.y_train, splits.x_test, splits.y_test, k
        )
        d_true = a - src
        gamma = float((functional_accuracy(a, splits.x_test, splits.y_test) - acc_src).mean())
        a_logits = teacher_logits(a, splits.x_test)
        zoo = {SRC_KEY: src, 100_000 + k: a}
        pair = (SRC_KEY, 100_000 + k)

        preds = {
            m: np.zeros_like(src)
            for m in ("mean_shift", "weight_only", "functional", "other_teacher")
        }
        for held in folds:
            train = np.setdiff1d(seeds, held)
            preds["mean_shift"][held] = src[held] + (a[train] - src[train]).mean(axis=0)
            configs = (
                ("weight_only", 0.0, 0),
                ("functional", args.func_weight, 0),
                ("other_teacher", args.func_weight, 1),
            )
            for name, fw, shift in configs:
                reg = fit_variant(
                    zoo,
                    train,
                    [pair],
                    probe,
                    use_size=False,
                    func_weight=fw,
                    code=args.code,
                    steps=args.steps,
                    teacher_shift=shift,
                )
                for s in held:
                    preds[name][s] = reg.predict(src[s], pair[0], pair[1])

        entry: dict = {
            "gamma_points": gamma * 100,
            "true_change_cos_with_neg_grad": float(cos_rows(d_true, neg_grad).mean()),
            "true_change_cos_with_sign_grad": float(cos_rows(d_true, sign_grad).mean()),
            "methods": {},
        }
        gains = {}
        for m, p in preds.items():
            gain = functional_accuracy(p, splits.x_test, splits.y_test) - acc_src
            gains[m] = gain
            d_hat = p - src
            res_gap = np.full(n, np.nan)
            logit_gap = np.full(n, np.nan)
            p_logits = teacher_logits(p, splits.x_test)
            for held in folds:
                o, t = own_other(residual_cosines(d_hat[held], d_true[held]))
                res_gap[held] = o - t
                dl_hat = (p_logits[held] - src_logits[held]).reshape(len(held), -1)
                dl_true = (a_logits[held] - src_logits[held]).reshape(len(held), -1)
                o, t = own_other(residual_cosines(dl_hat, dl_true))
                logit_gap[held] = o - t
            iv = seed_bootstrap(gain)
            entry["methods"][m] = {
                "gain_points": iv.mean * 100,
                "gain_low": iv.low * 100,
                "gain_high": iv.high * 100,
                "kappa": iv.mean / gamma if gamma else float("nan"),
                "cos_with_true_change": float(cos_rows(d_hat, d_true).mean()),
                "cos_with_neg_grad": float(cos_rows(d_hat, neg_grad).mean()),
                "cos_with_sign_grad": float(cos_rows(d_hat, sign_grad).mean()),
                "residual_gap": seed_bootstrap(res_gap).__dict__,
                "logit_change_gap": seed_bootstrap(logit_gap).__dict__,
            }
        diff = seed_bootstrap(gains["functional"] - gains["other_teacher"])
        entry["teacher_ablation_points"] = {
            "functional_minus_other_teacher": diff.mean * 100,
            "low": diff.low * 100,
            "high": diff.high * 100,
        }
        results[str(k)] = entry
        f = entry["methods"]["functional"]
        print(
            f"k={k}: gamma={gamma * 100:+.2f}  functional {f['gain_points']:+.2f}  "
            f"cos(true)={f['cos_with_true_change']:.2f} cos(-grad)={f['cos_with_neg_grad']:.3f} "
            f"(true change: {entry['true_change_cos_with_neg_grad']:.3f}) "
            f"teacher diff {diff.mean * 100:+.3f}",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(results, indent=2))

    def row(*cells: str) -> str:
        return "| " + " | ".join(cells) + " |"

    header = (
        "k",
        "method",
        "gain [95% CI]",
        "kappa",
        "cos(true)",
        "cos(-grad)",
        "cos(sign)",
        "residual gap",
        "logit gap",
    )
    lines = [
        f"## Continuation tests from the {args.src} source ({args.folds}-fold, {n} seeds)",
        "",
        "Gain = accuracy over copying (points). cos(true) = cosine of the predicted with the true",
        "change. cos(-grad), cos(sign) = cosine with the negative full-data loss gradient at the",
        "source, and with its sign. Residual and logit gaps = own minus other seeds (positive =",
        "seed-specific). The true change's own alignment is the first row of each horizon.",
        "",
        row(*header),
        row(*["---"] * len(header)),
    ]
    for k, e in results.items():
        lines.append(
            row(
                k,
                "*true change*",
                f"{e['gamma_points']:+.2f}",
                "1.00",
                "1.00",
                f"{e['true_change_cos_with_neg_grad']:.3f}",
                f"{e['true_change_cos_with_sign_grad']:.3f}",
                "",
                "",
            )
        )
        for m, r in e["methods"].items():
            ci = f"{r['gain_points']:+.2f} [{r['gain_low']:+.2f}, {r['gain_high']:+.2f}]"
            lines.append(
                row(
                    k,
                    m,
                    ci,
                    f"{r['kappa']:+.2f}",
                    f"{r['cos_with_true_change']:.2f}",
                    f"{r['cos_with_neg_grad']:.3f}",
                    f"{r['cos_with_sign_grad']:.3f}",
                    f"{r['residual_gap']['mean']:+.3f}",
                    f"{r['logit_change_gap']['mean']:+.3f}",
                )
            )
    lines += [
        "",
        "Teacher ablation: functional (true teacher) minus (other seed's teacher), points:",
        "",
    ]
    for k, e in results.items():
        t = e["teacher_ablation_points"]
        diff = t["functional_minus_other_teacher"]
        lines.append(f"- k={k}: {diff:+.3f} [{t['low']:+.3f}, {t['high']:+.3f}]")
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
