"""Does CWUP transfer across tasks when it sees gradient statistics? MNIST -> Fashion-MNIST.

The weights-only continuation predictor learned an update rule for one task: trained on MNIST it
lost 9.2 points on Fashion-MNIST (E19). Gradient statistics of a labelled sample of the *new*
task's data carry information about that task, which the weights do not. If CWUP uses them, a
predictor trained on MNIST could transfer at level Z2 where it fails at Z0.

Regime: continuation for ``--k`` steps (the Fashion-MNIST zoo exists only at 10k, so there is no
retrain target). CWUP is fitted on every seed of the MNIST zoo, with statistics of each seed's
MNIST sample, and predicts every Fashion-MNIST seed from its weights and statistics of its own
Fashion-MNIST sample. Each zoo's seed ids come from its file, so a seed's sample is always new to
that seed (the Fashion-MNIST zoo uses seeds 1000-1049).

Protocol on Fashion-MNIST: ``--val`` seeds and test half A choose the fine-tuning settings; the
other seeds and half B are scored. The transferred CWUP uses default settings and never sees
Fashion-MNIST. The in-task references are CWUP fitted on Fashion-MNIST report seeds by 5-fold
cross-validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from weight_space.core.config import POOL
from weight_space.core.data import MnistSplits, load_fmnist, load_mnist
from weight_space.core.evaluate import functional_accuracy
from weight_space.predictors.cwup import fit_cwup
from weight_space.predictors.new_data import NewDataStats, compute_stats, sample_new_data
from weight_space.stats.bootstrap import seed_bootstrap
from weight_space.stats.report import md_table, write_report
from weight_space.training.finetune import continue_models, finetune_per_seed

SRC = 10_000
FT_LRS = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)


def load_with_seeds(zoo: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(zoo / f"size_{SRC}.npz") as f:
        return f["weights"], f["seeds"]


def prepare(src: np.ndarray, ids: np.ndarray, sp: MnistSplits, k: int, budget: int, probe: int):
    """Continuation targets, the labelled sample and its statistics for one zoo."""
    keys = np.arange(len(src))
    tgt = continue_models(src, keys, sp.x_train, sp.y_train, sp.x_test, sp.y_test, k)
    idx = sample_new_data(ids, SRC, budget, probe, POOL)
    bx, by = sp.x_train[idx], sp.y_train[idx]
    return tgt, bx, by, compute_stats(src, bx, by)


def fit(src, tgt, stats: NewDataStats, train, level, probe_x, lam_f, steps):
    return fit_cwup(src, tgt, stats, train, level, probe_x, lam_w=1.0, lam_f=lam_f, steps=steps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo-a", type=Path, default=Path("results/zoo_200"), help="MNIST")
    parser.add_argument("--zoo-b", type=Path, default=Path("results/zoo_fmnist"), help="Fashion")
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--val", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lam-f", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--levels", nargs="+", default=["Z0", "Z2"])
    parser.add_argument("--out", type=Path, default=Path("results/cwup_transfer"))
    parser.add_argument("--tag", default="transfer")
    args = parser.parse_args()

    sp_a, sp_b = load_mnist(), load_fmnist()
    src_a, ids_a = load_with_seeds(args.zoo_a)
    src_b, ids_b = load_with_seeds(args.zoo_b)
    tgt_a, _, _, st_a = prepare(src_a, ids_a, sp_a, args.k, args.budget, args.probe)
    tgt_b, bx_b, by_b, st_b = prepare(src_b, ids_b, sp_b, args.k, args.budget, args.probe)
    probe_a, probe_b = sp_a.x_train[: args.probe], sp_b.x_train[: args.probe]

    n_b = len(src_b)
    perm = np.random.default_rng(0).permutation(n_b)
    val, rep = np.sort(perm[: args.val]), np.sort(perm[args.val :])
    half = len(sp_b.x_test) // 2
    xa, ya, xb, yb = sp_b.x_test[:half], sp_b.y_test[:half], sp_b.x_test[half:], sp_b.y_test[half:]
    acc_src_a, acc_src_b = functional_accuracy(src_b, xa, ya), functional_accuracy(src_b, xb, yb)
    gamma_b = float((functional_accuracy(tgt_b[rep], xb, yb) - acc_src_b[rep]).mean())
    gamma_a = float(
        (
            functional_accuracy(tgt_a, sp_a.x_test, sp_a.y_test)
            - functional_accuracy(src_a, sp_a.x_test, sp_a.y_test)
        ).mean()
    )
    print(f"gamma MNIST {gamma_a * 100:+.2f}, Fashion {gamma_b * 100:+.2f}", flush=True)

    gains: dict[str, np.ndarray] = {}
    # Fine-tuning on each Fashion seed's own sample, chosen on validation seeds and half A.
    best = None
    for lr in FT_LRS:
        curves, _ = finetune_per_seed(
            src_b[val], val, bx_b[val], by_b[val], xa, ya, blocks=40, every=10, lr=lr
        )
        for b in range(1, 41):
            g = float((curves[:, b] - acc_src_a[val]).mean())
            if best is None or g > best[0]:
                best = (g, lr, b * 10)
    assert best is not None
    curves, _ = finetune_per_seed(
        src_b[rep], rep, bx_b[rep], by_b[rep], xb, yb, blocks=best[2] // 10, every=10, lr=best[1]
    )
    gains["fine-tune, same sample"] = curves[:, -1] - acc_src_b[rep]
    ft_gain = gains["fine-tune, same sample"].mean() * 100
    print(f"fine-tune lr={best[1]} steps={best[2]}: {ft_gain:+.2f}", flush=True)

    for level in args.levels:
        reg = fit(src_a, tgt_a, st_a, np.arange(len(src_a)), level, probe_a, args.lam_f, args.steps)
        pred = reg.predict(src_b, st_b, rep)
        gains[f"{level} trained on MNIST"] = functional_accuracy(pred, xb, yb) - acc_src_b[rep]
        pred_in = np.zeros_like(src_b[rep])
        for held in np.array_split(np.arange(len(rep)), args.folds):
            tr = np.setdiff1d(np.arange(len(rep)), held)
            r = fit(src_b, tgt_b, st_b, rep[tr], level, probe_b, args.lam_f, args.steps)
            pred_in[held] = r.predict(src_b, st_b, rep[held])
        gains[f"{level} trained on Fashion (5-fold)"] = (
            functional_accuracy(pred_in, xb, yb) - acc_src_b[rep]
        )
        for name in (f"{level} trained on MNIST", f"{level} trained on Fashion (5-fold)"):
            print(f"{name}: {gains[name].mean() * 100:+.2f}", flush=True)

    payload: dict = {
        "k": args.k,
        "budget": args.budget,
        "gamma_mnist_points": gamma_a * 100,
        "gamma_fashion_points": gamma_b * 100,
        "finetune": {"lr": best[1], "steps": best[2]},
        "results": {},
        "per_seed_gains": {k: v.tolist() for k, v in gains.items()},
    }
    rows = []
    for name, g in gains.items():
        iv = seed_bootstrap(g)
        payload["results"][name] = iv.points()
        rows.append((name, iv.text(), f"{iv.mean / gamma_b:+.2f}" if gamma_b else ""))
    pairs = []
    for level in args.levels:
        t, i = gains[f"{level} trained on MNIST"], gains[f"{level} trained on Fashion (5-fold)"]
        pairs.append((f"{level}: MNIST-trained minus in-task", seed_bootstrap(t - i).text()))
    if {"Z0", "Z2"} <= set(args.levels):
        d = gains["Z2 trained on MNIST"] - gains["Z0 trained on MNIST"]
        pairs.append(("transferred Z2 minus transferred Z0", seed_bootstrap(d).text()))
        d = gains["Z2 trained on MNIST"] - gains["fine-tune, same sample"]
        pairs.append(("transferred Z2 minus fine-tune", seed_bootstrap(d).text()))
    payload["paired"] = dict(pairs)
    lines = [
        f"## CWUP transfer, MNIST -> Fashion-MNIST, continuation k={args.k}",
        "",
        f"Fashion-MNIST continuation gains {gamma_b * 100:+.2f} points "
        f"(MNIST {gamma_a * 100:+.2f}). "
        f"Labelled sample {args.budget} images per seed. Scored on {len(rep)} Fashion seeds and "
        f"test half B; fine-tuning chosen on {len(val)} other seeds and half A.",
        "",
        *md_table(("method", "gain [95% CI]", "kappa"), rows),
        "",
        *md_table(("paired difference", "points [95% CI]"), pairs),
    ]
    write_report(args.out, args.tag, payload, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
