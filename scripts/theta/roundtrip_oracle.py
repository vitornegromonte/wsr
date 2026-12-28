"""P8 step 2: is Theta's latent space usable for our networks?

Round trip, oracle, latent mean shift.

Stopping criterion of P8: if even the *true* latent update, applied with residual decoding, does
not recover most of the accuracy the target gains, a latent predictor has nothing to aim at.

Per seed, with z = Enc(w) (posterior mean, null description, our LAPE vectors):
- round trip: accuracy of Dec(Enc(w)) and its relative weight error;
- direct oracle: accuracy of Dec(Enc(w*)) for the target w*;
- residual oracle: w + Dec(Enc(w*)) - Dec(Enc(w)), the true latent change applied as a residual,
  which returns w exactly when the change is zero. Reported as the fraction of the target's gain
  it recovers, with its cosine to the true weight change;
- latent mean shift (5-fold over seeds): w + Dec(z + mean Δz_train) - Dec(z), against the weight
  mean shift w + mean Δw_train. The simplest latent predictor.

Usage (Theta env): python roundtrip_oracle.py --data cifar10.npz --lape lape.safetensors \
    --theta SNAPSHOT --out results/cifar10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from common import accuracy, flat_to_state, make_mlp, state_to_flat
from safetensors.torch import load_file
from theta import WeightSpacePipeline
from theta.pipeline_weight_space import EncodedModel


def boot(v: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def fmt(v: np.ndarray, scale: float = 100) -> str:
    m, lo, hi = boot(v * scale)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--lape", type=Path, required=True)
    parser.add_argument("--theta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    d = np.load(args.data)
    src = d["src"]
    d_in = (src.shape[1] - 64 - 10 - 640) // 64
    x = torch.from_numpy(d["x_test"]).cuda()
    y = torch.from_numpy(d["y_test"]).cuda()
    acc = lambda w: accuracy(w, x, y, d_in)  # noqa: E731
    acc_src = acc(src)
    # The conversion must reproduce the accuracies computed in the JAX environment. JAX multiplies
    # matrices in reduced precision on the GPU by default, which flips up to 4 of 10,000 images; a
    # wrong conversion (a transposed kernel, say) would change thousands.
    worst = np.abs(acc_src - d["test_acc_src"]).max()
    assert worst < 1e-3, f"PyTorch conversion mismatch: accuracy differs by {worst:.4f}"

    raw = load_file(args.lape)
    lape = {k.split("/", 1)[1]: v for k, v in raw.items() if k.startswith(f"{d_in}/")}
    pipe = WeightSpacePipeline.from_pretrained(str(args.theta)).to("cuda")
    model = make_mlp(d_in)
    ref_state = flat_to_state(src[0], d_in)

    def encode(flats: np.ndarray) -> list[torch.Tensor]:
        out = []
        for flat in flats:
            model.load_state_dict(flat_to_state(flat, d_in))
            enc = pipe.encode(model, lape=lape)
            assert len(enc.latents) == 1, "expected one window per network"
            out.append(enc.latents[0])
        return out

    def decode(latents: list[torch.Tensor]) -> np.ndarray:
        return np.stack(
            [
                state_to_flat(
                    pipe.decode(
                        EncodedModel(latents=[z], state_dict=ref_state), lape=lape
                    ).state_dict
                )
                for z in latents
            ]
        )

    z_src = encode(src)
    dec_src = decode(z_src)
    rel_err = np.linalg.norm(dec_src - src, axis=1) / np.linalg.norm(src, axis=1)
    acc_rt = acc(dec_src)
    lines = [
        f"## Theta-200M on our MLPs: {str(d['dataset'])}",
        "",
        f"{len(src)} seeds, {src.shape[1]} weights per network, latent "
        f"{tuple(z_src[0].shape)} per network. Accuracy differences in points, 95% bootstrap CI.",
        "",
        "| quantity | value |",
        "| --- | --- |",
        f"| source accuracy | {acc_src.mean() * 100:.2f}% |",
        f"| round trip Dec(Enc(w)) accuracy | {acc_rt.mean() * 100:.2f}% "
        f"({fmt(acc_rt - acc_src)}) |",
        f"| round trip relative weight error | {rel_err.mean():.3f} |",
    ]
    payload: dict = {
        "dataset": str(d["dataset"]),
        "acc_source": float(acc_src.mean() * 100),
        "acc_roundtrip": float(acc_rt.mean() * 100),
        "roundtrip_rel_weight_error": float(rel_err.mean()),
    }

    seeds = np.arange(len(src))
    folds = np.array_split(seeds, args.folds)
    for regime, key in (("retrain", "tgt_retrain"), ("continuation", "tgt_cont")):
        tgt = d[key]
        acc_tgt = acc(tgt)
        gamma = acc_tgt - acc_src
        z_tgt = encode(tgt)
        dec_tgt = decode(z_tgt)
        oracle = src + dec_tgt - dec_src
        acc_dir, acc_or = acc(dec_tgt), acc(oracle)
        frac = (acc_or - acc_src).mean() / gamma.mean()

        def row(name: str, a: np.ndarray, gamma: np.ndarray = gamma) -> str:
            share = (a - acc_src).mean() / gamma.mean()
            return f"| {name} | {fmt(a - acc_src)} | {share:.0%} |"

        cos_or = cos_rows(dec_tgt - dec_src, tgt - src)
        norm_ratio = np.linalg.norm(dec_tgt - dec_src, axis=1) / np.linalg.norm(tgt - src, axis=1)

        lat_ms, w_ms = np.zeros_like(src), np.zeros_like(src)
        dz = torch.stack(z_tgt) - torch.stack(z_src)
        for held in folds:
            train = np.setdiff1d(seeds, held)
            mean_dz = dz[train].mean(0)
            lat_ms[held] = src[held] + decode([z_src[i] + mean_dz for i in held]) - dec_src[held]
            w_ms[held] = src[held] + (tgt[train] - src[train]).mean(0)
        acc_lms, acc_wms = acc(lat_ms), acc(w_ms)
        k = f" k={int(d['k'])}" if regime == "continuation" else ""
        lines += [
            "",
            f"### {regime}{k}: target gains {gamma.mean() * 100:+.2f} points",
            "",
            "| method | gain over source | fraction of target gain |",
            "| --- | --- | --- |",
            row("direct oracle Dec(Enc(w*))", acc_dir),
            row("residual oracle w + Dec(Enc(w*)) − Dec(Enc(w))", acc_or),
            row("latent mean shift (5-fold)", acc_lms),
            row("weight mean shift (5-fold)", acc_wms),
            "",
            f"Residual oracle change vs true change: cosine {cos_or.mean():.3f}, norm ratio "
            f"{np.median(norm_ratio):.2f} (median).",
        ]
        payload[regime] = {
            "gamma_points": float(gamma.mean() * 100),
            "direct_oracle_gain": boot((acc_dir - acc_src) * 100),
            "residual_oracle_gain": boot((acc_or - acc_src) * 100),
            "residual_oracle_fraction": float(frac),
            "residual_oracle_cosine": float(cos_or.mean()),
            "residual_oracle_norm_ratio_median": float(np.median(norm_ratio)),
            "latent_mean_shift_gain": boot((acc_lms - acc_src) * 100),
            "weight_mean_shift_gain": boot((acc_wms - acc_src) * 100),
        }
        print(f"{regime}: residual oracle recovers {frac:.0%}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "roundtrip_oracle.json").write_text(json.dumps(payload, indent=2))
    (args.out / "roundtrip_oracle.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
