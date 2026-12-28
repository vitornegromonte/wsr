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
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE, POOL
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.cwup import fit_cwup
from weight_space.predictors.new_data import compute_stats, sample_new_data
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import continue_models, finetune_per_seed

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
    parser.add_argument("--regime", choices=("retrain", "continuation"), default="retrain")
    parser.add_argument("--k", type=int, default=400)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--val", type=int, default=40)
    parser.add_argument("--trials", type=int, default=30, help="random configs per level")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--levels", nargs="+", default=["Z0", "Z2"])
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

    if args.regime == "retrain":
        tgt, _ = load_zoo(args.zoo, HEADLINE[1])
    else:
        tgt = continue_models(
            src, seeds, splits.x_train, splits.y_train, splits.x_test, splits.y_test, args.k
        )
    idx = sample_new_data(seeds, n_src, args.budget, args.probe, POOL)
    bx, by = splits.x_train[idx], splits.y_train[idx]
    stats = compute_stats(src, bx, by)
    print(f"regime={args.regime} val={len(val)} report={len(rep)}", flush=True)

    result: dict = {"regime": args.regime, "val_seeds": len(val), "report_seeds": len(rep)}
    gains_b: dict[str, np.ndarray] = {}

    # --- fine-tuning: choose (lr, steps) on the validation seeds and half A.
    best = None
    for lr in FT_LRS:
        curves, _ = finetune_per_seed(
            src[val], val, bx[val], by[val], xa, ya, blocks=20, every=10, lr=lr
        )
        for b in range(1, 21):
            g = float((curves[:, b] - curves[:, 0]).mean())
            if best is None or g > best[0]:
                best = (g, lr, b * 10)
    assert best is not None
    _, ft_lr, ft_steps = best
    print(
        f"fine-tune chosen: lr={ft_lr} steps={ft_steps} (val gain {best[0] * 100:+.2f})", flush=True
    )
    curves, _ = finetune_per_seed(
        src[rep], rep, bx[rep], by[rep], xb, yb, blocks=ft_steps // 10, every=10, lr=ft_lr
    )
    # curves were computed for the report seeds only, indexed by position in ``rep``
    gains_b["finetune (tuned on held-out)"] = curves[:, -1] - curves[:, 0]
    result["finetune"] = {"lr": ft_lr, "steps": ft_steps, "val_gain_points": best[0] * 100}

    # --- CWUP: random search per level, selection on validation seeds and half A.
    configs = sample_configs(args.trials)
    for level in args.levels:
        scored = []
        for i, cfg in enumerate(configs):
            pred = fit_predict(src, tgt, stats, rep, val, level, probe, cfg)
            g = float((functional_accuracy(pred, xa, ya) - acc_src_a[val]).mean())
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
    result["gamma_points"] = gamma * 100
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(result, indent=2))
    lines = [
        f"## Held-out tuning, regime {args.regime}",
        "",
        f"Target gains {gamma * 100:+.2f} points. Settings chosen on {len(val)} validation seeds "
        "and test "
        f"half A; scored on {len(rep)} other seeds and half B. Gains in points over copying.",
        "",
        "| method | gain [95% CI] | vs tuned fine-tune |",
        "| --- | --- | --- |",
    ]
    for name, r in rows.items():
        vs = (
            ""
            if name.startswith("finetune")
            else (f"{r['vs_finetune_points']:+.2f} [{r['vs_low']:+.2f}, {r['vs_high']:+.2f}]")
        )
        lines.append(
            f"| {name} | {r['gain_points']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}] | {vs} |"
        )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
