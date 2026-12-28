"""Hyperparameter sweep for the functional-loss regressor, with clean seed splits.

Tuning must not touch the seeds used for the final number. Splits (over 50 seeds):

- seeds 0-29: fit each configuration;
- seeds 30-39: validation, used to pick the best configuration;
- seeds 40-49: final test. The chosen configuration is refitted on seeds 0-39 and
  scored once here. Nothing about seeds 40-49 influenced the choice.

The grid varies the functional weight ``lambda``, the number of probe images, the
number of training steps, and the PCA code size. ``lambda = 0`` (weight loss only) is
included as the reference. Metric: mean accuracy difference from identity, in points.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.variants import fit_variant
from weight_space.stats.bootstrap import seed_bootstrap

LAMBDAS = (0.1, 0.3, 1.0, 3.0, 10.0)
PROBES = (64, 512, 2048)
STEPS = (1000, 3000)
CODES = (8, 16)


def _gain(src, tgt_zoo_pair, reg, seeds, splits) -> np.ndarray:
    """Per-seed accuracy difference from identity for the seeds in ``seeds``."""
    n_src, n_tgt = tgt_zoo_pair
    pred = np.stack([reg.predict(src[s], n_src, n_tgt) for s in seeds])
    base = functional_accuracy(src[seeds], splits.x_test, splits.y_test)
    return functional_accuracy(pred, splits.x_test, splits.y_test) - base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--out", type=Path, default=Path("results/sweep"))
    parser.add_argument("--tag", default="sweep")
    args = parser.parse_args()

    splits = load_dataset()
    pair = HEADLINE
    src, _ = load_zoo(args.zoo, pair[0])
    tgt, _ = load_zoo(args.zoo, pair[1])
    zoo = {pair[0]: src, pair[1]: tgt}
    fit_seeds, val_seeds = np.arange(0, 30), np.arange(30, 40)
    tune_seeds, test_seeds = np.arange(0, 40), np.arange(40, 50)

    configs = [
        {"lam": 0.0, "probe": 64, "steps": s, "code": c} for s, c in itertools.product(STEPS, CODES)
    ]
    configs += [
        {"lam": lam, "probe": p, "steps": s, "code": c}
        for lam, p, s, c in itertools.product(LAMBDAS, PROBES, STEPS, CODES)
    ]

    def fit(cfg, seeds):
        return fit_variant(
            zoo,
            seeds,
            [pair],
            splits.x_train[: cfg["probe"]],
            use_size=False,
            func_weight=cfg["lam"],
            steps=cfg["steps"],
            code=cfg["code"],
        )

    rows = []
    for i, cfg in enumerate(configs):
        gain = _gain(src, pair, fit(cfg, fit_seeds), val_seeds, splits)
        rows.append({**cfg, "val_gain": float(gain.mean())})
        print(f"[{i + 1}/{len(configs)}] {cfg} val {gain.mean() * 100:+.2f} pts", flush=True)

    best = max((r for r in rows if r["lam"] > 0), key=lambda r: r["val_gain"])
    best_cfg = {k: best[k] for k in ("lam", "probe", "steps", "code")}
    ref = max((r for r in rows if r["lam"] == 0), key=lambda r: r["val_gain"])
    ref_cfg = {k: ref[k] for k in ("lam", "probe", "steps", "code")}

    final: dict[str, dict] = {}
    for name, cfg in (("selected_functional", best_cfg), ("selected_weight_only", ref_cfg)):
        gain = _gain(src, pair, fit(cfg, tune_seeds), test_seeds, splits)
        iv = seed_bootstrap(gain)
        final[name] = {"config": cfg, "mean": iv.mean, "low": iv.low, "high": iv.high}
        print(
            f"{name} {cfg}: test {iv.mean * 100:+.2f} [{iv.low * 100:+.2f}, {iv.high * 100:+.2f}]"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps({"grid": rows, "final": final}, indent=2))
    lines = [
        f"## Sweep, {pair[0]} -> {pair[1]} (validation seeds 30-39, final test seeds 40-49)",
        "",
        "| lambda | probe | steps | code | val gain (pts) |",
        "|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: -r["val_gain"]):
        gain = r["val_gain"] * 100
        lines.append(f"| {r['lam']:g} | {r['probe']} | {r['steps']} | {r['code']} | {gain:+.2f} |")
    lines += [
        "",
        "Final test on held-out seeds 40-49 (refit on seeds 0-39), gain vs identity in points:",
        "",
    ]
    for name, f in final.items():
        m, lo, hi = (float(f[k]) * 100 for k in ("mean", "low", "high"))
        lines.append(f"- {name} {f['config']}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
