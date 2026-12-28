"""Seed-specificity diagnostic: does a predictor use information about THIS seed?

A predictor that only learns a generic "move toward better models" produces nearly the
same change for every seed, so its output is no closer to its own seed's true target than
to another seed's. A predictor that uses seed-specific information is closer to its own.

For held-out seeds, 5-fold cross-validation (each seed is predicted by a regressor that
never saw it), and ``i`` != ``j`` within the same held-out fold, we compare

- residual space: ``cos(pred_i - src_i, tgt_j - src_j)`` for ``j = i`` (own) and ``j != i``;
- function space: ``KL(p_tgt_j || p_pred_i)`` on the test images, own and other.

``gap`` is own minus other for the cosine, and other minus own for the KL, so a positive
gap always means "closer to its own target". Others are restricted to held-out seeds of
the same fold, so no regressor has seen the seed it is compared against.

Reference points: ``mean_shift`` gives every seed the same change, so its residual gap is
zero by exchangeability; ``identity`` (copying the source) has a function-space gap that
comes only from the source already resembling its own target; ``finetune`` is a gradient
step on the same images for every seed, and the regressors are the methods under test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.variants import fit_variant, teacher_logits
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import accuracy_curves, one_hot


def own_other(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal entries and the mean of each row's off-diagonal entries."""
    k = matrix.shape[0]
    own = np.diag(matrix).copy()
    other = (matrix.sum(axis=1) - own) / (k - 1)
    return own, other


def residual_cosines(d_hat: np.ndarray, d_true: np.ndarray) -> np.ndarray:
    """K x K matrix of cos(d_hat_i, d_true_j)."""
    a, b = d_hat.astype(np.float64), d_true.astype(np.float64)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    return a @ b.T


def kl_matrix(pred_logits: np.ndarray, tgt_logits: np.ndarray) -> np.ndarray:
    """K x K matrix of mean-over-images KL(p_tgt_j || p_pred_i); logits are (K, N, C)."""

    def log_softmax(z):
        z = z.astype(np.float64)
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    lp_pred, lp_tgt = log_softmax(pred_logits), log_softmax(tgt_logits)
    p_tgt = np.exp(lp_tgt)
    n = pred_logits.shape[1]
    const = (p_tgt * lp_tgt).sum(axis=(1, 2)) / n  # (K,) over j
    cross = np.einsum("jxc,ixc->ij", p_tgt, lp_pred) / n
    return const[None, :] - cross


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--src", type=int, default=HEADLINE[0])
    parser.add_argument("--tgt", type=int, default=HEADLINE[1])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--func-weight", type=float, default=10.0)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--code", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--wo-code", type=int, default=16, help="weight-only regressor code size")
    parser.add_argument("--wo-steps", type=int, default=3000, help="weight-only regressor steps")
    parser.add_argument("--out", type=Path, default=Path("results/specificity"))
    parser.add_argument("--tag", default="specificity")
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, args.src)
    tgt, _ = load_zoo(args.zoo, args.tgt)
    n = src.shape[0]
    seeds = np.arange(n)
    zoo = {args.src: src, args.tgt: tgt}
    probe = splits.x_train[: args.probe]
    folds = np.array_split(seeds, args.folds)

    preds = {m: np.zeros_like(src) for m in ("weight_only", "functional", "other_teacher")}
    preds["mean_shift"] = np.zeros_like(src)
    for f, held in enumerate(folds):
        train = np.setdiff1d(seeds, held)
        # (name, functional weight, code size, regressor steps, teacher shift)
        configs = [
            ("weight_only", 0.0, args.wo_code, args.wo_steps, 0),
            ("functional", args.func_weight, args.code, args.steps, 0),
            ("other_teacher", args.func_weight, args.code, args.steps, 1),
        ]
        for name, fw, code, steps, shift in configs:
            reg = fit_variant(
                zoo,
                train,
                [(args.src, args.tgt)],
                probe,
                use_size=False,
                func_weight=fw,
                code=code,
                steps=steps,
                teacher_shift=shift,
            )
            for s in held:
                preds[name][s] = reg.predict(src[s], args.src, args.tgt)
        mean_delta = (tgt[train] - src[train]).mean(axis=0)
        preds["mean_shift"][held] = src[held] + mean_delta
        print(f"fold {f + 1}/{args.folds} fitted", flush=True)

    # Fine-tune baseline: 50 steps at lr 1e-4 on the same number of labelled images.
    _, ft = accuracy_curves(
        src,
        seeds,
        probe,
        one_hot(splits.y_train[: args.probe]),
        splits.x_test,
        splits.y_test,
        blocks=10,
        every=5,
        lr=1e-4,
    )
    preds["finetune"] = ft
    preds["identity"] = src.copy()

    acc_src = functional_accuracy(src, splits.x_test, splits.y_test)
    tgt_logits = teacher_logits(tgt, splits.x_test)
    src_logits = teacher_logits(src, splits.x_test)
    function_gaps: dict[str, np.ndarray] = {}
    methods = ["identity", "mean_shift", "finetune", "weight_only", "functional", "other_teacher"]
    results: dict[str, dict] = {}
    for m in methods:
        gap_r = np.full(n, np.nan)
        own_r = np.full(n, np.nan)
        oth_r = np.full(n, np.nan)
        gap_f = np.zeros(n)
        own_f = np.zeros(n)
        oth_f = np.zeros(n)
        gap_l = np.full(n, np.nan)
        pred_logits = teacher_logits(preds[m], splits.x_test)
        for held in folds:
            kl = kl_matrix(pred_logits[held], tgt_logits[held])
            o, t = own_other(kl)
            own_f[held], oth_f[held], gap_f[held] = o, t, t - o
            if m != "identity":
                # Change in the network's outputs, with the source's own outputs removed.
                dl_hat = (pred_logits[held] - src_logits[held]).reshape(len(held), -1)
                dl_true = (tgt_logits[held] - src_logits[held]).reshape(len(held), -1)
                o, t = own_other(residual_cosines(dl_hat, dl_true))
                gap_l[held] = o - t
                d_hat = preds[m][held] - src[held]
                c = residual_cosines(d_hat, tgt[held] - src[held])
                o, t = own_other(c)
                own_r[held], oth_r[held], gap_r[held] = o, t, o - t
        acc_gain = functional_accuracy(preds[m], splits.x_test, splits.y_test) - acc_src
        entry: dict = {"accuracy_gain": seed_bootstrap(acc_gain).__dict__}
        entry["function_gap"] = seed_bootstrap(gap_f).__dict__
        function_gaps[m] = gap_f
        if m != "identity":
            entry["function_gap_minus_identity"] = seed_bootstrap(
                gap_f - function_gaps["identity"]
            ).__dict__
            entry["logit_change_gap"] = seed_bootstrap(gap_l).__dict__
        entry["kl_own"], entry["kl_other"] = float(own_f.mean()), float(oth_f.mean())
        if m != "identity":
            entry["residual_gap"] = seed_bootstrap(gap_r).__dict__
            entry["cos_own"], entry["cos_other"] = float(own_r.mean()), float(oth_r.mean())
        results[m] = entry
        print(
            m,
            {
                k: (round(v["mean"], 4) if isinstance(v, dict) else round(v, 4))
                for k, v in entry.items()
            },
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(results, indent=2))
    lines = [
        f"## Seed-specificity, {args.src} -> {args.tgt} ({args.folds}-fold, 50 seeds)",
        "",
        "Positive gap = the prediction is closer to its own seed's true target than to another's.",
        "Residual gap: cos(own) - cos(other) of the weight change. Logit-change gap: the same for",
        "the change in the outputs on the test images. Function gap: KL(other) - KL(own),",
        "reported alone and as a paired difference from identity.",
        "",
        "| method | accuracy gain (pts) | residual gap [95% CI] | logit-change gap [95% CI] |",
        "|---|---|---|---|",
    ]
    for m, r in results.items():
        a = r["accuracy_gain"]
        rg, lg = r.get("residual_gap"), r.get("logit_change_gap")
        rtxt = f"{rg['mean']:+.4f} [{rg['low']:+.4f}, {rg['high']:+.4f}]" if rg else "n/a"
        ltxt = f"{lg['mean']:+.4f} [{lg['low']:+.4f}, {lg['high']:+.4f}]" if lg else "n/a"
        lines.append(f"| {m} | {a['mean'] * 100:+.2f} | {rtxt} | {ltxt} |")
    lines += [
        "",
        "| method | function gap, 1e-4 [95% CI] | minus identity's, 1e-4 [95% CI] |",
        "|---|---|---|",
    ]
    for m, r in results.items():
        fg, fd = r["function_gap"], r.get("function_gap_minus_identity")
        dtxt = (
            f"{fd['mean'] * 1e4:+.2f} [{fd['low'] * 1e4:+.2f}, {fd['high'] * 1e4:+.2f}]"
            if fd
            else "n/a"
        )
        lines.append(
            f"| {m} | {fg['mean'] * 1e4:+.2f} [{fg['low'] * 1e4:+.2f}, {fg['high'] * 1e4:+.2f}] "
            f"| {dtxt} |"
        )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
