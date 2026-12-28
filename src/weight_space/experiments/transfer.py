"""Cross-task transfer of the continuation predictor (MNIST -> Fashion-MNIST).

If the regressor of E18 has learned a *task-specific update rule* (a function of the weights
for one data distribution), a regressor trained on MNIST continuations should not predict
Fashion-MNIST continuations, while one trained on Fashion-MNIST should. If it has learned
something general about how training moves a network, the transfer should work.

Both tasks share the architecture (784 -> 64 -> 10). The Fashion-MNIST zoo uses different
seeds (``--seed-offset 1000``), so its initialisations and subsets are unrelated to MNIST's.
At test time the predictor sees only the Fashion-MNIST source weights.

Compared on Fashion-MNIST, per horizon: copying, the MNIST-trained regressor (weight loss,
functional loss), the MNIST mean shift, and the in-task references: 5-fold cross-validated
regressors and mean shift fitted on Fashion-MNIST itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.data import load_fmnist, load_mnist
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.variants import fit_variant
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.training.finetune import continue_models

SRC_KEY = 10_000


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo-a", type=Path, default=Path("results/zoo_gpu"), help="MNIST zoo")
    parser.add_argument(
        "--zoo-b", type=Path, default=Path("results/zoo_fmnist"), help="Fashion zoo"
    )
    parser.add_argument("--src", type=int, default=10_000)
    parser.add_argument("--horizons", type=int, nargs="+", default=[200])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--func-weight", type=float, default=10.0)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--code", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("results/transfer"))
    parser.add_argument("--tag", default="transfer")
    args = parser.parse_args()

    sp_a, sp_b = load_mnist(), load_fmnist()
    src_a, _ = load_zoo(args.zoo_a, args.src)
    src_b, _ = load_zoo(args.zoo_b, args.src)
    n = src_b.shape[0]
    seeds = np.arange(n)
    folds = np.array_split(seeds, args.folds)
    probe_a, probe_b = sp_a.x_train[: args.probe], sp_b.x_train[: args.probe]
    acc_src_b = functional_accuracy(src_b, sp_b.x_test, sp_b.y_test)

    results: dict[str, dict] = {}
    for k in args.horizons:
        a_a = continue_models(
            src_a,
            np.arange(src_a.shape[0]),
            sp_a.x_train,
            sp_a.y_train,
            sp_a.x_test,
            sp_a.y_test,
            k,
        )
        a_b = continue_models(src_b, seeds, sp_b.x_train, sp_b.y_train, sp_b.x_test, sp_b.y_test, k)
        gamma_b = float((functional_accuracy(a_b, sp_b.x_test, sp_b.y_test) - acc_src_b).mean())
        gamma_a = float(
            (
                functional_accuracy(a_a, sp_a.x_test, sp_a.y_test)
                - functional_accuracy(src_a, sp_a.x_test, sp_a.y_test)
            ).mean()
        )
        key = 100_000 + k
        pair = (SRC_KEY, key)
        d_true_b = a_b - src_b
        mse_copy = float((d_true_b.astype(np.float64) ** 2).mean())

        preds: dict[str, np.ndarray] = {}
        # Transfer: regressors fitted on all MNIST pairs, applied to Fashion-MNIST sources.
        zoo_a = {SRC_KEY: src_a, key: a_a}
        for name, fw in (("transfer_weight_only", 0.0), ("transfer_functional", args.func_weight)):
            reg = fit_variant(
                zoo_a,
                np.arange(src_a.shape[0]),
                [pair],
                probe_a,
                use_size=False,
                func_weight=fw,
                code=args.code,
                steps=args.steps,
            )
            preds[name] = np.stack([reg.predict(src_b[s], pair[0], pair[1]) for s in seeds])
        preds["transfer_mean_shift"] = src_b + (a_a - src_a).mean(axis=0)
        # In-task references: cross-validated on Fashion-MNIST.
        zoo_b = {SRC_KEY: src_b, key: a_b}
        for name in ("intask_weight_only", "intask_functional", "intask_mean_shift"):
            preds[name] = np.zeros_like(src_b)
        for held in folds:
            train = np.setdiff1d(seeds, held)
            preds["intask_mean_shift"][held] = src_b[held] + (a_b[train] - src_b[train]).mean(
                axis=0
            )
            for name, fw in (("intask_weight_only", 0.0), ("intask_functional", args.func_weight)):
                reg = fit_variant(
                    zoo_b,
                    train,
                    [pair],
                    probe_b,
                    use_size=False,
                    func_weight=fw,
                    code=args.code,
                    steps=args.steps,
                )
                for s in held:
                    preds[name][s] = reg.predict(src_b[s], pair[0], pair[1])

        entry: dict = {
            "gamma_fmnist_points": gamma_b * 100,
            "gamma_mnist_points": gamma_a * 100,
            "methods": {},
        }
        for m, p in preds.items():
            gain = functional_accuracy(p, sp_b.x_test, sp_b.y_test) - acc_src_b
            iv = seed_bootstrap(gain)
            entry["methods"][m] = {
                "gain_points": iv.mean * 100,
                "gain_low": iv.low * 100,
                "gain_high": iv.high * 100,
                "kappa": iv.mean / gamma_b if gamma_b else float("nan"),
                "weight_mse_vs_copy": float(((p - a_b).astype(np.float64) ** 2).mean()) / mse_copy,
                "cos_with_true_change": float(cos_rows(p - src_b, d_true_b).mean()),
            }
        results[str(k)] = entry
        t, i = entry["methods"]["transfer_functional"], entry["methods"]["intask_functional"]
        print(
            f"k={k}: gamma_F={gamma_b * 100:+.2f} | transfer functional {t['gain_points']:+.2f} "
            f"| in-task functional {i['gain_points']:+.2f}",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.tag}.json").write_text(json.dumps(results, indent=2))

    def row(*cells: str) -> str:
        return "| " + " | ".join(cells) + " |"

    header = ("k", "gamma (F-MNIST)", "method", "gain [95% CI]", "kappa", "MSE / copy", "cos(true)")
    lines = [
        f"## Transfer MNIST -> Fashion-MNIST, {args.src} source ({n} F-MNIST seeds)",
        "",
        "Scored on Fashion-MNIST. transfer_* are fitted on MNIST only; intask_* are 5-fold",
        "cross-validated on Fashion-MNIST. Gain is accuracy over copying (points).",
        "",
        row(*header),
        row(*["---"] * len(header)),
    ]
    for k, e in results.items():
        for m, r in e["methods"].items():
            ci = f"{r['gain_points']:+.2f} [{r['gain_low']:+.2f}, {r['gain_high']:+.2f}]"
            lines.append(
                row(
                    k,
                    f"{e['gamma_fmnist_points']:+.2f}",
                    m,
                    ci,
                    f"{r['kappa']:+.2f}",
                    f"{r['weight_mse_vs_copy']:.2f}",
                    f"{r['cos_with_true_change']:.2f}",
                )
            )
    (args.out / f"{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
