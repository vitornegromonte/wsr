"""A NiNo-style test: does a learned jump save real Adam steps?

This is the NiNo protocol (Knyazev et al., ICLR 2025) run with *our* predictors, not NiNo's own
model. Adam trains for most steps; every ``period`` steps a predictor jumps the weights ``k``
steps ahead along the run, for free. We count the real Adam steps needed to reach a goal
accuracy and compare with plain Adam.

Setup, on one dataset (MNIST by default):

- Start: the small-data source model (10k) of each seed. Goal: within 0.5 points of the
  accuracy of the seed's large-data model, as in the warm-start test.
- Trajectories: plain Adam continued from the source on the full pool, checkpointed every
  ``period`` steps up to ``--grid`` virtual steps. This is also the no-jump baseline: the
  jump runs use the same batch sequence per seed.
- Predictors, trained on checkpoint pairs (t, t + k) of the training seeds, with virtual time
  ``t`` as an input: the per-unit regressor with weight loss only and with the functional loss.
  Reference jumps: ``mean_shift`` (the average change at time t) and ``velocity`` (extrapolate
  the last segment's movement by a coefficient fitted per t, the usual nowcasting baseline).
- 5-fold cross-validation over seeds. Jumps are applied on held-out seeds only.

Reported: real steps to the goal, the paired difference from plain Adam, the speed-up, and
accuracy at fixed real-step budgets. The goal is checked on the test set, as a progress
measurement and not as model selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.variants import fit_variant
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.trajectory_training import deploy, steps_to_goal, train_trajectories

MARGIN = 0.005


def _velocity_coefficients(
    traj: np.ndarray, train: np.ndarray, times: list[int], period: int, k: int
):
    """Per-t least-squares c: the change over the next k steps ~ c * the last segment's movement."""
    coef = {}
    for t in times:
        i = t // period
        delta = (traj[train, i + k // period] - traj[train, i]).astype(np.float64)
        vel = (traj[train, i] - traj[train, i - 1]).astype(np.float64)
        coef[t] = float((delta * vel).sum() / (vel * vel).sum())
    return coef


def build_jump(name: str, k: int, mean_delta: dict, vel_coef: dict, regs: dict):
    """The jump function for one method: ``jump(weights, virtual_time, previous_weights)``."""

    def jump(w: np.ndarray, v: int, prev: np.ndarray | None) -> np.ndarray:
        if name == "mean_shift":
            return w + mean_delta[v]
        if name == "velocity":
            assert prev is not None
            return w + vel_coef[v] * (w - prev)
        return np.stack([regs[name].predict(f, v, v + k) for f in w])

    return jump


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo_gpu"))
    parser.add_argument("--period", type=int, default=100, help="real Adam steps between jumps")
    parser.add_argument("--horizons", type=int, nargs="+", default=[100, 200], help="jump length k")
    parser.add_argument("--grid", type=int, default=2000, help="virtual steps covered by training")
    parser.add_argument("--max-real", type=int, default=1500, help="real steps per deployment run")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--func-weight", type=float, default=10.0)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--code", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000, help="regressor training steps")
    parser.add_argument("--out", type=Path, default=Path("results/nino_style"))
    parser.add_argument("--tag", default="nino_style")
    args = parser.parse_args()

    splits = load_dataset()
    src, _ = load_zoo(args.zoo, HEADLINE[0])
    tgt, _ = load_zoo(args.zoo, HEADLINE[1])
    n = src.shape[0]
    seeds = np.arange(n)
    folds = np.array_split(seeds, args.folds)
    probe = splits.x_train[: args.probe]
    period = args.period
    goal = functional_accuracy(tgt, splits.x_test, splits.y_test) - MARGIN

    n_train_segments = args.grid // period
    traj = train_trajectories(src, seeds, splits.x_train, splits.y_train, n_train_segments, period)
    base_acc = np.stack(
        [
            functional_accuracy(traj[:, i], splits.x_test, splits.y_test)
            for i in range(traj.shape[1])
        ],
        axis=1,
    )
    n_deploy = args.max_real // period
    base_real = np.arange(n_deploy + 1) * period
    base_steps = steps_to_goal(base_acc[:, : n_deploy + 1], base_real, goal)
    censored = float(args.max_real + period)
    base_filled = np.where(np.isnan(base_steps), censored, base_steps)
    print(
        f"baseline: median steps to goal {np.median(base_filled):.0f}, "
        f"reached {np.mean(~np.isnan(base_steps)) * 100:.0f}%",
        flush=True,
    )

    results: dict[str, dict] = {
        "baseline": {
            "median_steps": float(np.median(base_filled)),
            "fraction_reached": float(np.mean(~np.isnan(base_steps))),
        }
    }
    budgets = [b for b in (300, 600, 900, 1200, 1500) if b <= args.max_real]
    for k in args.horizons:
        times = list(range(period, args.grid - k + 1, period))
        methods = ("mean_shift", "velocity", "weight_only", "functional")
        acc_best = {m: np.zeros((n, n_deploy + 1)) for m in methods}
        n_jumps = 0
        for held in folds:
            train = np.setdiff1d(seeds, held)
            zoo_t = {t: traj[:, t // period] for t in range(0, args.grid + 1, period)}
            pairs = [(t, t + k) for t in times]
            mean_delta = {
                t: (traj[train, (t + k) // period] - traj[train, t // period]).mean(0)
                for t in times
            }
            vel_coef = _velocity_coefficients(traj, train, times, period, k)
            regs = {}
            for name, fw in (("weight_only", 0.0), ("functional", args.func_weight)):
                regs[name] = fit_variant(
                    zoo_t,
                    train,
                    pairs,
                    probe,
                    use_size=True,
                    func_weight=fw,
                    code=args.code,
                    steps=args.steps,
                )

            for name in methods:
                out = deploy(
                    src[held],
                    held,
                    splits.x_train,
                    splits.y_train,
                    splits.x_test,
                    splits.y_test,
                    n_deploy,
                    period,
                    jump_fn=build_jump(name, k, mean_delta, vel_coef, regs),
                    horizon=k,
                    max_virtual=args.grid,
                )
                acc_best[name][held] = np.maximum(out["acc_pre"], out["acc_post"])
                n_jumps = len(out["jump_times"])
            print(f"k={k}: fold {len(folds[0])} seeds done", flush=True)

        entry: dict = {"jumps_per_run": n_jumps, "methods": {}}
        for name in methods:
            steps = steps_to_goal(acc_best[name], base_real, goal)
            filled = np.where(np.isnan(steps), censored, steps)
            diff = seed_bootstrap(filled - base_filled)
            at_budget = {
                str(b): float(
                    (acc_best[name][:, b // period] - base_acc[:, b // period]).mean() * 100
                )
                for b in budgets
            }
            entry["methods"][name] = {
                "median_steps": float(np.median(filled)),
                "fraction_reached": float(np.mean(~np.isnan(steps))),
                "steps_minus_baseline": {"mean": diff.mean, "low": diff.low, "high": diff.high},
                "speedup_median": float(np.median(base_filled) / np.median(filled)),
                "accuracy_gain_at_budget_points": at_budget,
            }
        results[str(k)] = entry
        f = entry["methods"]["functional"]
        d = f["steps_minus_baseline"]
        print(
            f"k={k}: functional median {f['median_steps']:.0f} steps "
            f"({d['mean']:+.0f} [{d['low']:+.0f}, {d['high']:+.0f}] vs plain Adam)",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(results, indent=2))
    lines = [
        f"## NiNo-style jumps, {HEADLINE[0]} source, period {period} (5-fold, {n} seeds)",
        "",
        "Real Adam steps to come within 0.5 points of the seed's large-data model, and the paired",
        "difference from plain Adam (negative = fewer steps). Accuracy columns: gain over plain",
        "Adam at the same number of real steps, in points. Baseline median: "
        f"{results['baseline']['median_steps']:.0f} steps.",
        "",
        "| k | method | median steps | reached | steps vs Adam [95% CI] | speed-up | "
        + " | ".join(f"acc @{b}" for b in budgets)
        + " |",
        "|---|---|---|---|---|---|" + "---|" * len(budgets),
    ]
    for k in args.horizons:
        for name, r in results[str(k)]["methods"].items():
            d = r["steps_minus_baseline"]
            accs = " | ".join(
                f"{r['accuracy_gain_at_budget_points'][str(b)]:+.2f}" for b in budgets
            )
            lines.append(
                f"| {k} | {name} | {r['median_steps']:.0f} | {r['fraction_reached'] * 100:.0f}% | "
                f"{d['mean']:+.0f} [{d['low']:+.0f}, {d['high']:+.0f}] | "
                f"{r['speedup_median']:.2f}x | {accs} |"
            )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
