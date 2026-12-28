"""P8 step 2, smoke test: prediction and fine-tuning in Theta's latent space (Theta env, torch).

Small on purpose: 50 networks, one sample size, one regime (continuation), short grids. It checks
that both pipelines work and gives a first reading; it is not a result to report.

A network is a point in latent space through residual decoding, W(z) = w + Dec(z) - Dec(Enc(w)),
which returns the source exactly at z = Enc(w).

- Fine-tuning: Adam on z ("latent") against Adam on the weights ("weights"), same minibatches of
  the seed's own labelled sample, same number of steps.
- Prediction: one small network shared by all latent tokens maps a token to its change, with a
  zero-initialised output (untrained = copying). Z0 sees the token only; Z2 also sees the gradient
  of the sample loss with respect to that token. Trained on the true latent change, alone ("mse")
  or with the functional loss through the frozen decoder ("mse+func"). 5-fold over seeds.
- Both: fine-tuning that starts from the prediction.

Protocol: ``--val`` seeds and test half A choose the predictor variant, learning rates and steps;
the other seeds and half B are scored.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import CLASSES, HIDDEN, flat_to_state
from safetensors.torch import load_file
from theta import WeightSpacePipeline
from torch import nn

DEV = "cuda"
TOK = 256
WEIGHT_LRS = (3e-5, 1e-4, 3e-4, 1e-3)
LATENT_LRS = (1e-3, 3e-3, 1e-2, 3e-2)


def boot(v: np.ndarray, n: int = 2000) -> list[float]:
    m = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(axis=1)
    return [float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def fmt(v: np.ndarray) -> str:
    m, lo, hi = boot(v * 100)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


class Layout:
    """Batched, differentiable map from Theta's tokens (B, T, 256) to the MLP's four tensors."""

    def __init__(self, d_in: int) -> None:
        self.d_in, self.per_row = d_in, math.ceil(d_in / TOK)
        sizes = [HIDDEN * self.per_row, 1, CLASSES, 1]  # 0.weight, 0.bias, 2.weight, 2.bias
        self.bounds = np.cumsum([0, *sizes])
        self.layer = torch.repeat_interleave(torch.arange(4), torch.tensor(sizes)).to(DEV)

    def weights(self, tok: torch.Tensor) -> tuple[torch.Tensor, ...]:
        b, (s0, s1, s2, s3, s4) = tok.shape[0], self.bounds
        w0 = tok[:, s0:s1].reshape(b, HIDDEN, -1)[..., : self.d_in]
        return w0, tok[:, s1:s2, :HIDDEN], tok[:, s2:s3, :HIDDEN], tok[:, s3:s4, :CLASSES]

    def logits(self, tok: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """``x`` is (N, d), shared, or (B, N, d), per network; returns (B, N, C)."""
        w0, b0, w1, b1 = self.weights(tok)
        h = torch.relu(x @ w0.transpose(1, 2) + b0)
        return h @ w1.transpose(1, 2) + b1


class Theta:
    """Frozen Theta for one architecture, with the window cropped to the valid tokens."""

    def __init__(self, path: Path, state: dict[str, torch.Tensor], lape: dict) -> None:
        self.pipe = WeightSpacePipeline.from_pretrained(str(path)).to(DEV)
        self.pipe.model.requires_grad_(False)
        self.lape = lape
        win = self.pipe.prepare_state(state, lape)[0]
        self.n = int(win.mask.any(dim=-1).sum())
        self.pos = win.pos[: self.n]
        self.signals = {k: v[: self.n] for k, v in win.signals.items()}
        self.mask = win.mask[: self.n].to(DEV)

    def tokens(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.pipe.prepare_state(state, self.lape)[0].tokens[: self.n]

    def encode(self, toks: torch.Tensor) -> torch.Tensor:
        k = len(toks)
        z = self.pipe.model.encode(list(toks.cpu()), [self.pos] * k, signals=[self.signals] * k)
        return torch.stack([t.clone() for t in z]).float().to(DEV)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        sig = {k: v.expand(len(z), *v.shape) for k, v in self.signals.items()}
        out = self.pipe.model.decode(z, self.pos, signals=sig)
        return out.to(DEV).float() * self.mask


class TokenNet(nn.Module):
    def __init__(self, d_feat: int, d_out: int, hidden: int = 256) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(d_feat + 4, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.head = nn.Linear(hidden, d_out)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, f: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        one = F.one_hot(layer, 4).to(f.dtype).expand(*f.shape[:2], 4)
        return self.head(self.body(torch.cat([f, one], dim=-1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--lape", type=Path, required=True)
    ap.add_argument("--theta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=int, default=10)
    ap.add_argument("--ft-steps", type=int, default=200)
    ap.add_argument("--fit-steps", type=int, default=400)
    ap.add_argument("--lam-f", type=float, default=3.0)
    ap.add_argument("--chunk", type=int, default=10, help="networks fine-tuned together")
    args = ap.parse_args()
    t0 = time.time()

    d = np.load(args.data)
    src, tgt = d["src"], d["tgt_cont"]
    k = len(src)
    d_in = (src.shape[1] - 64 - 10 - 640) // 64
    xt, yt = torch.from_numpy(d["x_test"]).to(DEV), torch.from_numpy(d["y_test"]).to(DEV)
    xtr, ytr = torch.from_numpy(d["x_train"]).to(DEV), torch.from_numpy(d["y_train"]).to(DEV)
    sample = torch.from_numpy(d["sample_idx"]).to(DEV)  # (K, B), new to each seed
    probe = xtr[: int(d["n_probe"])]  # disjoint from every sample
    half = len(yt) // 2
    lay = Layout(d_in)
    raw = load_file(args.lape)
    lape = {n.split("/", 1)[1]: v for n, v in raw.items() if n.startswith(f"{d_in}/")}
    th = Theta(args.theta, flat_to_state(src[0], d_in), lape)

    @torch.no_grad()
    def correct(tok: torch.Tensor) -> np.ndarray:
        """(K, 2) accuracy on test halves A and B."""
        hits = torch.cat([(lay.logits(t[None], xt)[0].argmax(-1) == yt)[None] for t in tok])
        return (
            torch.stack([hits[:, :half].float().mean(1), hits[:, half:].float().mean(1)], 1)
            .cpu()
            .numpy()
        )

    w_src = torch.stack([th.tokens(flat_to_state(f, d_in)) for f in src]).to(DEV)
    w_tgt = torch.stack([th.tokens(flat_to_state(f, d_in)) for f in tgt]).to(DEV)
    acc0, acc_t = correct(w_src), correct(w_tgt)
    assert abs(acc0.mean() - d["test_acc_src"].mean()) < 1e-3, "token layout mismatch"
    z_src, z_tgt = th.encode(w_src), th.encode(w_tgt)
    with torch.no_grad():
        dec_src = th.decode(z_src)

    def residual(z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return w_src[ids] + th.decode(z) - dec_src[ids]

    everyone = torch.arange(k, device=DEV)
    with torch.no_grad():
        same = residual(z_src, everyone)
        oracle = residual(z_tgt, everyone)
    copy_err = float((same - w_src).abs().max())
    print(
        f"{th.n} tokens; residual decoding at z0 differs from the source by {copy_err:.1e}",
        flush=True,
    )

    # --- features and prediction
    def sample_gradient(ids: torch.Tensor) -> torch.Tensor:
        z = z_src[ids].clone().requires_grad_(True)
        lg = lay.logits(residual(z, ids), xtr[sample[ids]])
        loss = F.cross_entropy(lg.flatten(0, 1), ytr[sample[ids]].flatten(), reduction="sum")
        return torch.autograd.grad(loss / sample.shape[1], z)[0]

    grads = torch.cat([sample_gradient(c) for c in everyone.split(5)])
    dz = z_tgt - z_src
    with torch.no_grad():
        teacher = torch.cat([lay.logits(t[None], probe) for t in w_tgt]).softmax(-1)

    def predict(level: str, func: bool) -> torch.Tensor:
        """Out-of-fold predicted latents for every seed."""
        feats = [z_src] if level == "Z0" else [z_src, grads]
        out = torch.zeros_like(z_src)
        for fold in np.array_split(np.arange(k), 5):
            held = torch.as_tensor(fold, device=DEV)
            train = torch.as_tensor(np.setdiff1d(np.arange(k), fold), device=DEV)
            norm = [(f - f[train].mean((0, 1))) / (f[train].std((0, 1)) + 1e-8) for f in feats]
            x, scale = torch.cat(norm, -1), dz[train].std((0, 1)) + 1e-8
            torch.manual_seed(0)
            net = TokenNet(x.shape[-1], dz.shape[-1]).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
            gen = torch.Generator(device=DEV).manual_seed(0)
            for _ in range(args.fit_steps):
                ids = train[torch.randperm(len(train), generator=gen, device=DEV)[:8]]
                step = net(x[ids], lay.layer)
                loss = ((step - dz[ids] / scale) ** 2).mean()
                if func:
                    p = torch.randint(len(probe), (256,), generator=gen, device=DEV)
                    lg = lay.logits(residual(z_src[ids] + step * scale, ids), probe[p])
                    loss = (
                        loss - args.lam_f * (teacher[ids][:, p] * lg.log_softmax(-1)).sum(-1).mean()
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                out[held] = z_src[held] + net(x[held], lay.layer) * scale
        return out

    # --- fine-tuning
    def finetune(space: str, z_start: torch.Tensor, ids: torch.Tensor, lr: float, steps: int):
        """Accuracy on halves A and B after 0, 20, 40, ... steps: (len(ids), steps/20 + 1, 2)."""
        curves = []
        for c in ids.split(args.chunk):
            with torch.no_grad():
                w0 = residual(z_start[c], c)
            p = (z_start[c] if space == "latent" else w0).clone().requires_grad_(True)
            opt = torch.optim.Adam([p], lr=lr)
            gens = [torch.Generator(device=DEV).manual_seed(int(i)) for i in c]
            net = (lambda q, c=c: residual(q, c)) if space == "latent" else (lambda q: q * th.mask)
            acc = [correct(w0)]
            for t in range(1, steps + 1):
                pick = torch.stack(
                    [torch.randint(sample.shape[1], (128,), generator=g, device=DEV) for g in gens]
                )
                b = torch.gather(sample[c], 1, pick)
                lg = lay.logits(net(p), xtr[b])
                loss = F.cross_entropy(lg.flatten(0, 1), ytr[b].flatten(), reduction="sum") / 128
                opt.zero_grad(set_to_none=True)
                loss.backward()  # a sum over networks, so each network gets its own gradient
                opt.step()
                if t % 20 == 0:
                    with torch.no_grad():
                        acc.append(correct(net(p)))
            curves.append(np.stack(acc, 1))
        return np.concatenate(curves)

    perm = np.random.default_rng(0).permutation(k)
    val = torch.as_tensor(np.sort(perm[: args.val]), device=DEV)
    rep = torch.as_tensor(np.sort(perm[args.val :]), device=DEV)
    vi, ri = val.cpu().numpy(), rep.cpu().numpy()
    gains = {"target (continuation)": (acc_t - acc0)[ri, 1]}
    gains["oracle, true latent change"] = (correct(oracle) - acc0)[ri, 1]
    info: dict = {}

    preds, val_gain = {}, {}
    for level in ("Z0", "Z2"):
        for func in (False, True):
            name = f"latent predictor {level}, {'mse+func' if func else 'mse'}"
            z = predict(level, func)
            with torch.no_grad():
                a = correct(residual(z, everyone))
            preds[name], val_gain[name] = z, float((a - acc0)[vi, 0].mean())
            gains[name] = (a - acc0)[ri, 1]
            cos = F.cosine_similarity((z - z_src).flatten(1), dz.flatten(1)).mean().item()
            info[name] = {"cos_latent_change": cos, "val_gain_points": val_gain[name] * 100}
            print(
                f"[{time.time() - t0:.0f}s] {name}: {gains[name].mean() * 100:+.2f}, cos {cos:.2f}",
                flush=True,
            )
    best = max(val_gain, key=val_gain.__getitem__)

    for start, z_start in (("source", z_src), ("prediction", preds[best])):
        for space, lrs in (("weights", WEIGHT_LRS), ("latent", LATENT_LRS)):
            choice = None
            for lr in lrs:
                curve = (
                    finetune(space, z_start, val, lr, args.ft_steps)[..., 0] - acc0[vi, 0][:, None]
                )
                j = int(curve.mean(0).argmax())
                if choice is None or curve.mean(0)[j] > choice[0]:
                    choice = (float(curve.mean(0)[j]), lr, j * 20)
            _, lr, steps = choice
            t1 = time.time()
            end = finetune(space, z_start, rep, lr, steps)[:, -1, 1]
            name = f"fine-tune {space} from {start}"
            gains[name] = end - acc0[ri, 1]
            info[name] = {"lr": lr, "steps": steps, "seconds_report_run": time.time() - t1}
            print(
                f"[{time.time() - t0:.0f}s] {name}: lr {lr} steps {steps} "
                f"{gains[name].mean() * 100:+.2f}",
                flush=True,
            )

    pairs = {
        "latent minus weights, from source": (
            "fine-tune latent from source",
            "fine-tune weights from source",
        ),
        "latent minus weights, from prediction": (
            "fine-tune latent from prediction",
            "fine-tune weights from prediction",
        ),
        "prediction start minus source start, weights": (
            "fine-tune weights from prediction",
            "fine-tune weights from source",
        ),
        "best predictor minus fine-tune weights": (best, "fine-tune weights from source"),
    }
    lines = [
        f"## Theta latent smoke test: {d['dataset']}, continuation k={int(d['k'])}",
        "",
        f"Smoke test: {len(ri)} report seeds (half B), settings chosen on {len(vi)} others "
        f"(half A), {sample.shape[1]} labelled images per seed, at most {args.ft_steps} steps. "
        "Points over copying.",
        "",
        "| method | gain [95% CI] | setting |",
        "| --- | --- | --- |",
    ]
    for n, g in gains.items():
        s = info.get(n, {})
        note = f"lr {s['lr']:g}, {s['steps']} steps" if "lr" in s else ""
        note = f"latent cosine {s['cos_latent_change']:.2f}" if "cos_latent_change" in s else note
        lines.append(f"| {n}{' (used as start)' if n == best else ''} | {fmt(g)} | {note} |")
    lines += ["", "| paired difference | points [95% CI] |", "| --- | --- |"]
    lines += [f"| {n} | {fmt(gains[a] - gains[b])} |" for n, (a, b) in pairs.items()]
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": str(d["dataset"]),
        "best_predictor": best,
        "copy_error": copy_err,
        "gains_points": {n: boot(g * 100) for n, g in gains.items()},
        "paired_points": {n: boot((gains[a] - gains[b]) * 100) for n, (a, b) in pairs.items()},
        "info": info,
        "seconds": time.time() - t0,
    }
    (args.out / "latent_smoke.json").write_text(json.dumps(payload, indent=2))
    (args.out / "latent_smoke.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
