"""P8 step 0: export networks and test data for the Theta experiments (run in the project env).

Theta is a PyTorch package, so the Theta scripts run in a separate environment and read plain
NumPy files. This writes, for one dataset:

    x_test, y_test        test images (same preprocessing as the experiments) and labels
    src                   the 10k-image zoo, flat JAX weights (K, P)
    tgt_retrain           the independent retrains at the large size (K, P)
    tgt_cont              the sources continued for --k steps on the large set (K, P)
    tgt_cont_avg          with --draws: the weight average of that many such continuations
    test_acc_src          accuracies computed here, as a check of the PyTorch conversion
    x_train, y_train, sample_idx, n_probe
                          with --budget: the training pool and each seed's labelled sample of new
                          images (same rule as CWUP), disjoint from the first n_probe images

Usage (from the project directory, dataset via the launcher's variable):
    WS_DATASET=cifar10 uv run python scripts/theta/export_for_theta.py \
        --zoo results/zoo_cifar --k 400 --out ~/theta_work/cifar10.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from weight_space.core.config import DATASET, HEADLINE, POOL
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.predictors.new_data import sample_new_data
from weight_space.training.finetune import continue_models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True, help="continuation steps")
    parser.add_argument("--budget", type=int, default=0, help="labelled images per seed")
    parser.add_argument(
        "--draws",
        type=int,
        default=1,
        help="also save the weight average of this many continuations",
    )
    parser.add_argument("--probe", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sp = load_dataset()
    src, _ = load_zoo(args.zoo, HEADLINE[0])
    tgt, _ = load_zoo(args.zoo, HEADLINE[1])
    seeds = np.arange(len(src))
    cont = continue_models(src, seeds, sp.x_train, sp.y_train, sp.x_test, sp.y_test, args.k)
    extra = {}
    if args.draws > 1:
        runs = [cont] + [
            continue_models(
                src, seeds, sp.x_train, sp.y_train, sp.x_test, sp.y_test, args.k, key_offset=j
            )
            for j in range(1, args.draws)
        ]
        extra["tgt_cont_avg"] = np.mean(runs, axis=0).astype(np.float32)
        extra["draws"] = args.draws
    if args.budget:
        with np.load(args.zoo / f"size_{HEADLINE[0]}.npz") as f:
            ids = f["seeds"]
        extra |= {
            "x_train": sp.x_train.astype(np.float32),
            "y_train": sp.y_train.astype(np.int64),
            "sample_idx": sample_new_data(ids, HEADLINE[0], args.budget, args.probe, POOL),
            "n_probe": args.probe,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        dataset=DATASET,
        k=args.k,
        x_test=sp.x_test.astype(np.float32),
        y_test=sp.y_test.astype(np.int64),
        src=src.astype(np.float32),
        tgt_retrain=tgt.astype(np.float32),
        tgt_cont=cont.astype(np.float32),
        test_acc_src=functional_accuracy(src, sp.x_test, sp.y_test),
        test_acc_retrain=functional_accuracy(tgt, sp.x_test, sp.y_test),
        test_acc_cont=functional_accuracy(cont, sp.x_test, sp.y_test),
        **extra,
    )
    print(f"wrote {args.out}: {DATASET}, {len(src)} seeds, P={src.shape[1]}")


if __name__ == "__main__":
    main()
