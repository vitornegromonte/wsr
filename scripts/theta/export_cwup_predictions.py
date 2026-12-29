"""Control step 0: re-create the weight-space CWUP predictions of P2b (project env, JAX).

P2b did not save its predictions, only their gains. This refits the same predictor with the
configuration P2b chose for the budget (read from its JSON), on the same split, target and sample:
the report seeds predicted by 5-fold cross-validation over the report seeds, the validation seeds
predicted by a fit on all report seeds. The gain of these predictions on test half B should match
P2b's "Z2 tuned" row; it is printed as a check.

Usage: WS_DATASET=cifar10 uv run python scripts/theta/export_cwup_predictions.py \
    --zoo results/zoo_cifar_200 --p2b results/hybrid_budget_wide/continuation_b512.json \
    --budget 512 --out ~/theta_work/cwup_pred_b512.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE, POOL
from weight_space.core.data import load_dataset
from weight_space.core.evaluate import functional_accuracy, load_zoo
from weight_space.experiments.cwup_tuning import fit_predict, split_seeds
from weight_space.predictors.new_data import compute_stats, sample_new_data
from weight_space.training.targets import load_targets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zoo", type=Path, required=True)
    ap.add_argument("--p2b", type=Path, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--k", type=int, default=400)
    ap.add_argument("--probe", type=int, default=2048)
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    p2b = json.loads(args.p2b.read_text())
    cfg = p2b["Z2"]["chosen"]
    sp = load_dataset()
    src, _ = load_zoo(args.zoo, HEADLINE[0])
    n = len(src)
    seeds = np.arange(n)
    val, rep = split_seeds(n, args.val)
    assert rep.tolist() == p2b["report_seed_ids"], "split differs from P2b"
    tgt = load_targets("continuation", args.zoo, src, seeds, sp, args.k)
    idx = sample_new_data(seeds, HEADLINE[0], args.budget, args.probe, POOL)
    stats = compute_stats(src, sp.x_train[idx], sp.y_train[idx])
    probe = sp.x_train[: args.probe]

    pred = src.copy()
    pred[val] = fit_predict(src, tgt, stats, rep, val, "Z2", probe, cfg)
    for held in np.array_split(np.arange(len(rep)), args.folds):
        train = rep[np.setdiff1d(np.arange(len(rep)), held)]
        pred[rep[held]] = fit_predict(src, tgt, stats, train, rep[held], "Z2", probe, cfg)

    half = len(sp.y_test) // 2
    xb, yb = sp.x_test[half:], sp.y_test[half:]
    gain = (functional_accuracy(pred[rep], xb, yb) - functional_accuracy(src[rep], xb, yb)).mean()
    ref = p2b["report"]["Z2 tuned"]["gain_points"]
    print(f"re-created Z2 gain on half B {gain * 100:+.2f} (P2b {ref:+.2f}); config {cfg}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, pred=pred.astype(np.float32), budget=args.budget, config=json.dumps(cfg))


if __name__ == "__main__":
    main()
