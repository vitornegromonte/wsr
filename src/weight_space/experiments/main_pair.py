"""Full experiment: every source -> target pair in M, with floors and intervals.

For each pair (src, tgt) it reports:
- point metrics on the seed split (identity, mean-shift, ridge, regressor);
- paired out-of-bag bootstrap CIs for each method minus identity;
- the 50x50 single-seed pair matrix, summarised as diagonal vs off-diagonal.

Per target size it reports the random-init baseline (10 fresh inits) and the
cross-seed noise floor.

Writes results/results.json and results/results.md.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np

from weight_space.core.align import align_zoo
from weight_space.core.config import HEADLINE
from weight_space.core.data import SIZES, MnistSplits, load_dataset
from weight_space.core.evaluate import (
    evaluate_pair,
    load_zoo,
    ridge_fit_predict,
    score,
    split_by_seed,
)
from weight_space.predictors.baselines import (
    cross_seed_floor,
    mean_shift_prediction,
    random_init_baseline,
)
from weight_space.predictors.regressor import fit_regressor
from weight_space.stats.bootstrap import interval, oob_bootstrap_diffs
from weight_space.stats.pair_matrix import pair_matrix, summarise_matrix

LINEAR_RESAMPLES = 300
REGRESSOR_RESAMPLES = 100


def _fit_predict_fn(
    method: str, src: np.ndarray, tgt: np.ndarray
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    delta = tgt - src

    def fit_predict(train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
        if method == "mean_shift":
            return mean_shift_prediction(src, tgt, train_idx, eval_idx)
        if method == "ridge":
            return src[eval_idx] + ridge_fit_predict(
                src[train_idx], delta[train_idx], src[eval_idx]
            )
        if method == "regressor":
            reg = fit_regressor(src[train_idx], delta[train_idx])
            return src[eval_idx] + reg.predict(src[eval_idx])
        raise ValueError(method)

    return fit_predict


def run_pair(zoo: Path, src_n: int, tgt_n: int, splits: MnistSplits, align: bool = False) -> dict:
    src, _ = load_zoo(zoo, src_n)
    tgt, _ = load_zoo(zoo, tgt_n)
    if align:
        # Permute target hidden units to match the source before computing residuals.
        tgt = align_zoo(src, tgt)
    train_idx, test_idx = split_by_seed(src.shape[0])

    # Point metrics on the fixed seed split (comparable to earlier results).
    point = {m: asdict(v) for m, v in evaluate_pair(zoo, src_n, tgt_n, splits, align=align).items()}
    truth = tgt[test_idx]
    ms = mean_shift_prediction(src, tgt, train_idx, test_idx)
    point["mean_shift"] = asdict(score(ms, truth, splits))

    # Paired OOB bootstrap intervals for each method minus identity.
    intervals: dict[str, dict] = {}
    for method, n_res in (
        ("mean_shift", LINEAR_RESAMPLES),
        ("ridge", LINEAR_RESAMPLES),
        ("regressor", REGRESSOR_RESAMPLES),
    ):
        diffs = oob_bootstrap_diffs(_fit_predict_fn(method, src, tgt), src, tgt, splits, n_res)
        intervals[method] = {m: asdict(interval(v)) for m, v in diffs.items()}

    matrix = summarise_matrix(pair_matrix(src, tgt, splits))
    return {"point": point, "intervals_vs_identity": intervals, "pair_matrix": matrix}


def run_target_floors(zoo: Path, n: int, splits: MnistSplits) -> dict:
    tgt, _ = load_zoo(zoo, n)
    return {
        "random_init": random_init_baseline(tgt, splits, n_inits=10),
        "cross_seed_floor": asdict(cross_seed_floor(tgt, splits)),
    }


def _markdown(results: dict) -> str:
    lines = [
        "## Point metrics on the seed split (test seeds)",
        "",
        "| pair | method | weight MSE | cosine | functional test acc |",
        "|---|---|---|---|---|",
    ]
    for key, r in results["pairs"].items():
        bold = key == f"{HEADLINE[0]}->{HEADLINE[1]}"
        for method, m in r["point"].items():
            name = f"**{key}**" if bold else key
            lines.append(
                f"| {name} | {method} | {m['weight_mse']:.3e} | {m['cosine']:.4f} "
                f"| {m['test_accuracy']:.4f} |"
            )
    lines += [
        "",
        "## Paired OOB bootstrap: method minus identity (95% CI)",
        "",
        "Positive MSE difference = worse than identity. Positive cosine or accuracy = better.",
        "",
        "| pair | method | Δ MSE | Δ cosine | Δ accuracy |",
        "|---|---|---|---|---|",
    ]
    for key, r in results["pairs"].items():
        for method, iv in r["intervals_vs_identity"].items():
            cells = []
            for m in ("weight_mse", "cosine", "test_accuracy"):
                v = iv[m]
                cells.append(f"{v['mean']:+.4g} [{v['low']:+.4g}, {v['high']:+.4g}]")
            lines.append(f"| {key} | {method} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Single-seed pair matrix: shared init (diagonal) vs different init",
        "",
        "| pair | metric | diagonal mean | off-diagonal mean |",
        "|---|---|---|---|",
    ]
    for key, r in results["pairs"].items():
        for m, v in r["pair_matrix"].items():
            lines.append(f"| {key} | {m} | {v['diag_mean']:.4g} | {v['offdiag_mean']:.4g} |")
    lines += [
        "",
        "## Floors per target size",
        "",
        "| target | random init (mean ± sd over 10) | cross-seed floor |",
        "|---|---|---|",
    ]
    for n, f in results["floors"].items():
        r = f["random_init"]
        c = f["cross_seed_floor"]
        lines.append(
            f"| {n} | acc {r['test_acc_mean']:.4f} ± {r['test_acc_sd']:.4f}, "
            f"cos {r['cosine_mean']:.4f} ± {r['cosine_sd']:.4f} "
            f"| acc {c['test_accuracy']:.4f}, cos {c['cosine']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--align", action="store_true", help="align target hidden units to source first"
    )
    args = parser.parse_args()

    splits = load_dataset()
    args.out.mkdir(parents=True, exist_ok=True)

    # Each unit of work is saved as soon as it finishes; reruns skip saved units.
    cache = args.out / "parts"
    cache.mkdir(parents=True, exist_ok=True)

    pairs: dict[str, dict] = {}
    for src_n, tgt_n in combinations(SIZES, 2):
        key = f"{src_n}->{tgt_n}"
        part = cache / f"pair_{src_n}_{tgt_n}.json"
        if part.exists():
            pairs[key] = json.loads(part.read_text())
            print(key, "loaded from cache", flush=True)
            continue
        pairs[key] = run_pair(args.zoo, src_n, tgt_n, splits, align=args.align)
        part.write_text(json.dumps(pairs[key], indent=2))
        print(key, "done", flush=True)

    floors: dict[str, dict] = {}
    for n in SIZES:
        part = cache / f"floor_{n}.json"
        if part.exists():
            floors[str(n)] = json.loads(part.read_text())
            continue
        floors[str(n)] = run_target_floors(args.zoo, n, splits)
        part.write_text(json.dumps(floors[str(n)], indent=2))
        print(f"floor {n} done", flush=True)
    results = {"pairs": pairs, "floors": floors}

    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    (args.out / "results.md").write_text(_markdown(results))
    print(f"wrote {args.out / 'results.md'}")


if __name__ == "__main__":
    main()
