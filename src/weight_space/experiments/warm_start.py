"""H6: are predicted weights a useful starting point for further training?

Even if a predicted model is less accurate than its source, it might be a better
place to *continue training from*. This script measures it.

Protocol (headline pair, all seeds):

1. 5-fold cross-validation over seeds: for each fold, fit the functional-loss
   regressor on the other seeds, and predict the target for the held-out seeds. Every
   seed is therefore predicted by a regressor that never saw it.
2. For every seed, fine-tune four starting points on the full labelled training pool
   with Adam (fresh optimiser, same batch sequence per seed):
   - ``scratch``: the seed's own initial weights;
   - ``source``: the small-data model (copying it);
   - ``predicted``: the regressor's prediction;
   - ``target``: the true large-data model (sanity check: already at the goal).
3. Record test accuracy every ``--every`` steps. Report accuracy at fixed budgets,
   and the steps needed to come within 0.5 points of the seed's true target accuracy.

The stopping criterion uses test accuracy, as in a measurement of progress, not as a
model-selection step. Curves that never reach the threshold are censored at the
maximum step count and the fraction that reached it is reported.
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
from weight_space.core.models import DEFAULT_HIDDEN, init_params
from weight_space.core.weights import flatten
from weight_space.predictors.variants import fit_variant
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import accuracy_curves, one_hot, steps_to_reach

MARGIN = 0.005
BUDGETS = (0, 50, 100, 250, 500, 1000, 2000)
OTHERS = ("source", "source_ft", "mean_shift", "scratch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--src", type=int, default=HEADLINE[0])
    parser.add_argument("--tgt", type=int, default=HEADLINE[1])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--func-weight", type=float, default=1.0)
    parser.add_argument("--probe", type=int, default=512)
    parser.add_argument("--reg-steps", type=int, default=1000)
    parser.add_argument("--code", type=int, default=8)
    parser.add_argument("--ft-lr", type=float, default=1e-4, help="control: brief fine-tune lr")
    parser.add_argument("--ft-steps", type=int, default=50, help="control: brief fine-tune steps")
    parser.add_argument("--ft-images", type=int, default=2048, help="control: labelled images used")
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--every", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results/h6"))
    parser.add_argument("--tag", default="h6")
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, args.src)
    tgt, _ = load_zoo(args.zoo, args.tgt)
    n = src.shape[0]
    seeds = np.arange(n)
    zoo = {args.src: src, args.tgt: tgt}
    probe = splits.x_train[: args.probe]

    predicted = np.zeros_like(src)
    mean_shift = np.zeros_like(src)
    folds = np.array_split(seeds, args.folds)
    for f, held in enumerate(folds):
        train = np.setdiff1d(seeds, held)
        reg = fit_variant(
            zoo,
            train,
            [(args.src, args.tgt)],
            probe,
            use_size=False,
            func_weight=args.func_weight,
            steps=args.reg_steps,
            code=args.code,
        )
        mean_delta = (tgt[train] - src[train]).mean(axis=0)
        for s in held:
            predicted[s] = reg.predict(src[s], args.src, args.tgt)
            mean_shift[s] = src[s] + mean_delta
        print(f"fold {f + 1}/{args.folds} fitted", flush=True)

    scratch = np.stack(
        [np.asarray(flatten(init_params(jax.random.key(int(s)), DEFAULT_HIDDEN))[0]) for s in seeds]
    )
    # Control: the source after a brief tuned fine-tune on labelled probe images. It costs
    # ft_steps extra steps, which is small next to the thousands of steps measured below.
    fx, fy = splits.x_train[: args.ft_images], splits.y_train[: args.ft_images]
    _, source_ft = accuracy_curves(
        src,
        seeds,
        fx,
        one_hot(fy),
        splits.x_test,
        splits.y_test,
        blocks=max(args.ft_steps // 5, 1),
        every=5,
        lr=args.ft_lr,
    )
    starts = {
        "scratch": scratch,
        "source": src,
        "source_ft": source_ft,
        "mean_shift": mean_shift,
        "predicted": predicted,
        "target": tgt,
    }

    blocks = args.max_steps // args.every
    targets = one_hot(splits.y_train)
    curves = {}
    for name, flats in starts.items():
        curves[name], _ = accuracy_curves(
            flats, seeds, splits.x_train, targets, splits.x_test, splits.y_test, blocks, args.every
        )
        print(
            f"{name}: start {curves[name][:, 0].mean() * 100:.2f}% "
            f"end {curves[name][:, -1].mean() * 100:.2f}%",
            flush=True,
        )

    goal = curves["target"][:, 0] - MARGIN  # each seed's true target accuracy, less the margin
    censored = float(args.max_steps + args.every)
    steps_by_method: dict[str, np.ndarray] = {}
    result: dict = {"steps_to_goal": {}, "budget_accuracy": {}}
    for name, c in curves.items():
        raw = steps_to_reach(c, goal, args.every)
        steps_by_method[name] = np.where(np.isnan(raw), censored, raw)
        result["steps_to_goal"][name] = {
            "fraction_reached": float((~np.isnan(raw)).mean()),
            "median_steps": float(np.median(steps_by_method[name])),
            "mean_steps_censored": float(steps_by_method[name].mean()),
        }
        result["budget_accuracy"][name] = {
            str(b): float(c[:, min(b // args.every, blocks)].mean()) for b in BUDGETS
        }
    # Paired differences in (censored) steps: predicted vs source, and vs scratch.
    for other in OTHERS:
        iv = seed_bootstrap(steps_by_method["predicted"] - steps_by_method[other])
        result[f"predicted_minus_{other}_steps"] = {"mean": iv.mean, "low": iv.low, "high": iv.high}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(result, indent=2))
    lines = [
        f"## H6: warm start, {args.src} -> {args.tgt}",
        f"Goal: within {MARGIN * 100:.1f} points of each seed's true target accuracy.",
        "",
        "Fine-tuned on the full labelled pool, Adam lr 1e-3, batch 128, "
        f"up to {args.max_steps} steps.",
        "",
        "| start | reached goal | median steps | mean steps (censored) |",
        "|---|---|---|---|",
    ]
    for name, r in result["steps_to_goal"].items():
        lines.append(
            f"| {name} | {r['fraction_reached'] * 100:.0f}% | {r['median_steps']:.0f} "
            f"| {r['mean_steps_censored']:.0f} |"
        )
    lines += [
        "",
        "Mean test accuracy (%) after a fixed number of steps:",
        "",
        "| start | " + " | ".join(str(b) for b in BUDGETS) + " |",
        "|---|" + "---|" * len(BUDGETS),
    ]
    for name, r in result["budget_accuracy"].items():
        lines.append(f"| {name} | " + " | ".join(f"{r[str(b)] * 100:.2f}" for b in BUDGETS) + " |")
    for other in OTHERS:
        d = result[f"predicted_minus_{other}_steps"]
        lines.append("")
        lines.append(
            f"Steps to goal, predicted minus {other}: "
            f"{d['mean']:+.0f} [{d['low']:+.0f}, {d['high']:+.0f}] (negative: faster)"
        )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
