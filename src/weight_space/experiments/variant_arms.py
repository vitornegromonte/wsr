"""Bootstrap evaluation of the regressor variants at 10k -> 60k.

Arms:
- base: per-unit regressor, weight loss only, one pair (the reference).
- functional: same as base, plus the functional (distillation) loss.
- size: size-conditioned regressor, trained on every pair from the dense grid.
- combined: size-conditioned regressor with the functional loss.

Each arm runs separately (``--arm``), so the arms can run in parallel. Each
writes results/variants/<arm>.json and results/variants/<arm>.md. All arms use
the same paired out-of-bag bootstrap and the same 10k -> 60k headline pair.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from weight_space.core.config import HEADLINE
from weight_space.core.data import DENSE_SIZES, load_dataset
from weight_space.core.evaluate import load_zoo
from weight_space.predictors.variants import fit_variant
from weight_space.stats.bootstrap import interval, oob_bootstrap_diffs

ARMS = ("base", "functional", "size", "combined")
RESAMPLES = 100
PROBE_IMAGES = 512


def _arm_config(arm: str) -> dict:
    if arm == "base":
        return {"pairs": [HEADLINE], "use_size": False, "func_weight": 0.0}
    if arm == "functional":
        return {"pairs": [HEADLINE], "use_size": False, "func_weight": 1.0}
    if arm == "size":
        pairs = list(combinations(DENSE_SIZES, 2))
        return {"pairs": pairs, "use_size": True, "func_weight": 0.0}
    if arm == "combined":
        pairs = list(combinations(DENSE_SIZES, 2))
        return {"pairs": pairs, "use_size": True, "func_weight": 1.0}
    raise ValueError(arm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--zoo", type=Path, default=Path("results/zoo_dense"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--out", type=Path, default=Path("results/variants"))
    parser.add_argument("--func-weight", type=float, default=None, help="override lambda")
    parser.add_argument("--probe", type=int, default=PROBE_IMAGES, help="number of probe images")
    parser.add_argument(
        "--teacher-shift", type=int, default=0, help="control: use another seed's teacher"
    )
    parser.add_argument("--code", type=int, default=8)
    parser.add_argument("--tag", default=None, help="output file stem (default: the arm name)")
    args = parser.parse_args()

    cfg = _arm_config(args.arm)
    if args.func_weight is not None:
        cfg["func_weight"] = args.func_weight
    tag = args.tag or args.arm
    splits = load_dataset()
    probe = splits.x_train[: args.probe]
    zoo = {n: load_zoo(args.zoo, n)[0] for n in DENSE_SIZES}
    src = zoo[HEADLINE[0]]
    tgt = zoo[HEADLINE[1]]

    def fit_predict(train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
        reg = fit_variant(
            zoo,
            train_idx,
            cfg["pairs"],
            probe,
            use_size=cfg["use_size"],
            func_weight=cfg["func_weight"],
            steps=args.steps,
            code=args.code,
            teacher_shift=args.teacher_shift,
        )
        return np.stack([reg.predict(s, HEADLINE[0], HEADLINE[1]) for s in src[eval_idx]])

    diffs = oob_bootstrap_diffs(fit_predict, src, tgt, splits, args.resamples)
    result = {m: interval(v).__dict__ for m, v in diffs.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{tag}.json").write_text(json.dumps(result, indent=2))
    lines = [
        f"## {tag}: {HEADLINE[0]} -> {HEADLINE[1]}, method minus identity (95% CI)",
        "",
        "| metric | mean | 95% CI |",
        "|---|---|---|",
    ]
    for m in ("weight_mse", "cosine", "test_accuracy"):
        v = result[m]
        lines.append(f"| {m} | {v['mean']:+.4g} | [{v['low']:+.4g}, {v['high']:+.4g}] |")
    (args.out / f"{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
