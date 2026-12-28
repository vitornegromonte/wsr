"""Held-out tuning of CWUP and of the fine-tuning baseline, then a fair comparison.

The untuned CWUP lost narrowly to a tuned fine-tuning baseline on CIFAR-10. This tests whether
tuning closes the gap without letting either side pick settings on the data it is scored on.

Protocol (both methods identical):
* the seeds are split into ``--val`` validation seeds and the rest (report seeds);
* the test images are split in two halves: A for selection, B for reporting;
* a configuration is chosen by the mean accuracy gain of the validation seeds on half A, where CWUP
  is fitted on the report seeds only and predicts the validation seeds;
* the chosen configuration is then scored on the report seeds on half B: CWUP by 5-fold
  cross-validation over the report seeds, fine-tuning directly (it has nothing to fit across seeds).

So no reported number depends on a seed or an image that took part in choosing the settings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE, POOL
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.cwup import fit_cwup
from weight_space.predictors.new_data import compute_stats, sample_new_data
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.stats.report import md_table, write_report
from weight_space.training.finetune import finetune_per_seed
from weight_space.training.targets import REGIMES, load_targets

DEFAULT = {"code": 16, "hidden": 32, "steps": 1000, "lr": 1e-3, "weight_decay": 1e-4, "lam_f": 3.0}
SPACE = {
    "code": (8, 16, 32),
    "hidden": (32, 64, 128),
    "steps": (500, 1000, 2000),
    "lr": (3e-4, 1e-3, 3e-3),
    "weight_decay": (1e-4, 1e-3, 1e-2),
    "lam_f": (1.0, 3.0, 10.0, 30.0),
}
FT_LRS = (1e-4, 3e-4, 1e-3, 3e-3)


def split_seeds(n: int, n_val: int, rng_seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint (validation, report) seed indices, both sorted."""
    perm = np.random.default_rng(rng_seed).permutation(n)
    return np.sort(perm[:n_val]), np.sort(perm[n_val:])


def sample_configs(n: int, rng_seed: int = 0) -> list[dict]:
    """The default configuration followed by ``n`` distinct random ones from ``SPACE``."""
    rng = np.random.default_rng(rng_seed)
    out, seen = [dict(DEFAULT)], {tuple(DEFAULT.values())}
    while len(out) < n + 1:
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
        if tuple(cfg.values()) not in seen:
            seen.add(tuple(cfg.values()))
            out.append(cfg)
    return out


def choose_finetune(start, seeds, bx, by, x, y, acc_ref, lrs, max_steps, allow_zero=False):
    """Best (gain, lr, steps) of fine-tuning ``start`` on each seed's own sample, by mean accuracy
    gain over ``acc_ref`` on ``(x, y)``. Steps go in multiples of 10 up to ``max_steps``; with
    ``allow_zero`` the start itself (0 steps) is a candidate."""
    best = None
    for lr in lrs:
        curves, _ = finetune_per_seed(
            start, seeds, bx[seeds], by[seeds], x, y, blocks=max_steps // 10, every=10, lr=lr
        )
        for b in range(0 if allow_zero else 1, max_steps // 10 + 1):
            g = float((curves[:, b] - acc_ref).mean())
            if best is None or g > best[0]:
                best = (g, lr, b * 10)
    assert best is not None
    return best


def finetune_gain(start, seeds, bx, by, x, y, acc_ref, lr, steps):
    """Per-seed accuracy gain over ``acc_ref`` after ``steps`` steps from ``start``."""
    if steps == 0:
        return functional_accuracy(start, x, y) - acc_ref
    curves, _ = finetune_per_seed(
        start, seeds, bx[seeds], by[seeds], x, y, blocks=steps // 10, every=10, lr=lr
    )
    return curves[:, -1] - acc_ref


def fit_predict(src, tgt, stats, train, test, level, probe, cfg, seed=0):
    reg = fit_cwup(
        src,
        tgt,
        stats,
        train,
        level,
        probe,
        lam_w=1.0,
        lam_f=cfg["lam_f"],
        code=cfg["code"],
        hidden=cfg["hidden"],
        steps=cfg["steps"],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        seed=seed,
    )
    return reg.predict(src, stats, test)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, required=True)
    parser.add_argument("--regime", choices=REGIMES, default="retrain")
    parser.add_argument("--k", type=int, default=400)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--val", type=int, default=40)
    parser.add_argument("--trials", type=int, default=30, help="random configs per level")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--levels", nargs="+", default=["Z0", "Z2"])
    parser.add_argument(
        "--ft-lrs", type=float, nargs="+", default=list(FT_LRS), help="fine-tuning grid"
    )
    parser.add_argument("--ft-max-steps", type=int, default=200, help="fine-tuning grid")
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="also fine-tune from the tuned CWUP prediction (settings chosen on validation)",
    )
    parser.add_argument(
        "--target-draws",
        type=int,
        default=1,
        help="continuation only: train on the weight average of this many continuations",
    )
    parser.add_argument("--out", type=Path, default=Path("results/cwup_tuning"))
    parser.add_argument("--tag", default="tuning")
    args = parser.parse_args()

    splits = load_dataset()
    n_src = HEADLINE[0]
    src, _ = load_zoo(args.zoo, n_src)
    n = src.shape[0]
    seeds = np.arange(n)
    val, rep = split_seeds(n, args.val)
    half = len(splits.x_test) // 2
    xa, ya = splits.x_test[:half], splits.y_test[:half]  # selection
    xb, yb = splits.x_test[half:], splits.y_test[half:]  # reporting
    probe = splits.x_train[: args.probe]
    acc_src_a = functional_accuracy(src, xa, ya)
    acc_src_b = functional_accuracy(src, xb, yb)

    tgt = load_targets(args.regime, args.zoo, src, seeds, splits, args.k, args.target_draws)
    idx = sample_new_data(seeds, n_src, args.budget, args.probe, POOL)
    bx, by = splits.x_train[idx], splits.y_train[idx]
    stats = compute_stats(src, bx, by)
    print(f"regime={args.regime} val={len(val)} report={len(rep)}", flush=True)

    result: dict = {
        "regime": args.regime,
        "val_seeds": len(val),
        "report_seeds": len(rep),
        "target_draws": args.target_draws,
    }
    gains_b: dict[str, np.ndarray] = {}

    # --- fine-tuning: choose (lr, steps) on the validation seeds and half A.
    best = choose_finetune(
        src[val], val, bx, by, xa, ya, acc_src_a[val], args.ft_lrs, args.ft_max_steps
    )
    _, ft_lr, ft_steps = best
    print(
        f"fine-tune chosen: lr={ft_lr} steps={ft_steps} (val gain {best[0] * 100:+.2f})", flush=True
    )
    gains_b["finetune (tuned on held-out)"] = finetune_gain(
        src[rep], rep, bx, by, xb, yb, acc_src_b[rep], ft_lr, ft_steps
    )
    result["finetune"] = {
        "lr": ft_lr,
        "steps": ft_steps,
        "val_gain_points": best[0] * 100,
        "grid": {"lrs": args.ft_lrs, "max_steps": args.ft_max_steps},
    }

    # --- CWUP: random search per level, selection on validation seeds and half A.
    configs = sample_configs(args.trials)
    for level in args.levels:
        scored, best_val_pred = [], None
        for i, cfg in enumerate(configs):
            pred = fit_predict(src, tgt, stats, rep, val, level, probe, cfg)
            g = float((functional_accuracy(pred, xa, ya) - acc_src_a[val]).mean())
            if not scored or g > max(scored):
                best_val_pred = pred
            scored.append(g)
            print(f"{level} cfg {i} {cfg} val gain {g * 100:+.2f}", flush=True)
        best_i = int(np.argmax(scored))
        chosen = configs[best_i]
        print(
            f"{level} chosen: {chosen} (val gain {scored[best_i] * 100:+.2f}; "
            f"default {scored[0] * 100:+.2f})",
            flush=True,
        )
        result[level] = {
            "chosen": chosen,
            "val_gain_points": scored[best_i] * 100,
            "default_val_gain_points": scored[0] * 100,
            "all_val_gains_points": [s * 100 for s in scored],
        }
        # report: 5-fold over the report seeds, scored on half B
        for name, cfg in ((f"{level} tuned", chosen), (f"{level} default", DEFAULT)):
            pred = np.zeros_like(src[rep])
            folds = np.array_split(np.arange(len(rep)), args.folds)
            for held in folds:
                tr = np.setdiff1d(np.arange(len(rep)), held)
                p = fit_predict(src, tgt, stats, rep[tr], rep[held], level, probe, cfg)
                pred[held] = p
            gains_b[name] = functional_accuracy(pred, xb, yb) - acc_src_b[rep]
            print(f"{name}: {gains_b[name].mean() * 100:+.2f}", flush=True)
            if args.hybrid and name == f"{level} tuned":
                # Fine-tune from the prediction; settings chosen on the validation seeds' own
                # predictions (fitted on the report seeds) and half A. 0 steps is allowed.
                h = choose_finetune(
                    best_val_pred,
                    val,
                    bx,
                    by,
                    xa,
                    ya,
                    acc_src_a[val],
                    args.ft_lrs,
                    args.ft_max_steps,
                    allow_zero=True,
                )
                hname = f"{level} tuned + fine-tune"
                gains_b[hname] = finetune_gain(
                    pred, rep, bx, by, xb, yb, acc_src_b[rep], h[1], h[2]
                )
                result[level]["hybrid"] = {"lr": h[1], "steps": h[2], "val_gain_points": h[0] * 100}
                print(
                    f"{hname}: lr={h[1]} steps={h[2]} {gains_b[hname].mean() * 100:+.2f}",
                    flush=True,
                )

    gamma = float((functional_accuracy(tgt[rep], xb, yb) - acc_src_b[rep]).mean())
    ref = gains_b["finetune (tuned on held-out)"]
    rows = {}
    for name, g in gains_b.items():
        iv = seed_bootstrap(g)
        d = seed_bootstrap(g - ref)
        rows[name] = {
            "gain_points": iv.mean * 100,
            "low": iv.low * 100,
            "high": iv.high * 100,
            "vs_finetune_points": d.mean * 100,
            "vs_low": d.low * 100,
            "vs_high": d.high * 100,
        }
    result["report"] = rows
    # Per-seed gains (fractions) in the order of ``report_seed_ids``, for paired comparisons.
    result["report_seed_ids"] = rep.tolist()
    result["per_seed_gains"] = {k: v.tolist() for k, v in gains_b.items()}
    result["gamma_points"] = gamma * 100
    lines = [
        f"## Held-out tuning, regime {args.regime}",
        "",
        f"Target gains {gamma * 100:+.2f} points. Settings chosen on {len(val)} validation seeds "
        f"and test half A; scored on {len(rep)} other seeds and half B. Gains in points over "
        "copying.",
        "",
    ]
    table = []
    for name, g in gains_b.items():
        vs = "" if name.startswith("finetune") else seed_bootstrap(g - ref).text()
        table.append((name, seed_bootstrap(g).text(), vs))
    lines += md_table(("method", "gain [95% CI]", "vs tuned fine-tune"), table)
    write_report(args.out, args.tag, result, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
