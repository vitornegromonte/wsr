"""Control: does the hybrid's advantage come from the prediction, or from moving the start at all?

The latent predictor without data information (Z0) barely changes accuracy (+0.01 points), yet
fine-tuning from it beats fine-tuning from the source by about as much as the predictor with data
information. So: is it the prediction, or just a perturbation of the start? Fine-tuning (same
protocol as P2: settings on 40 validation seeds and test half A, report on 160 seeds and half B)
from these starts:

weight space, with the weight-space CWUP prediction W_c of P2b (re-created):
  source             W_n
  CWUP               W_c
  CWUP, other seed   W_n + (W_c - W_n) of another seed (right kind of change, wrong network)
  CWUP, mean         W_n + the mean predicted change (one direction for every seed)
  random             W_n + isotropic noise with the same norm as W_c - W_n, per seed
latent space, with the latent Z0 prediction z_c (refitted; it does not use the sample):
  latent Z0          W_n + D(z_c) - D(z_n)
  latent random      W_n + D(z_n + r) - D(z_n), r isotropic with the norm of z_c - z_n, per seed
  weight random (L)  W_n + isotropic noise with the norm of the decoded latent Z0 change

If a random start matches the prediction, the advantage is not the prediction's.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import flat_to_state
from latent_cwup import ContextNet
from latent_smoke import Layout, Theta, boot, fmt
from safetensors.torch import load_file

DEV = "cuda"
FT_LRS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
EVERY = 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--preds", type=Path, nargs="+", required=True, help="cwup_pred_b*.npz")
    ap.add_argument("--lape", type=Path, required=True)
    ap.add_argument("--theta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fit-steps", type=int, default=1000)
    ap.add_argument("--ft-max-steps", type=int, default=600)
    ap.add_argument("--chunk", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:.0f}s] {msg}", flush=True)

    d = np.load(args.data)
    src, tgt = d["src"], d["tgt_cont_avg"]
    k = len(src)
    d_in = (src.shape[1] - 64 - 10 - 640) // 64
    xt, yt = torch.from_numpy(d["x_test"]).to(DEV), torch.from_numpy(d["y_test"]).to(DEV)
    xtr, ytr = torch.from_numpy(d["x_train"]).to(DEV), torch.from_numpy(d["y_train"]).to(DEV)
    probe = xtr[: int(d["n_probe"])]
    half = len(yt) // 2
    lay = Layout(d_in)
    raw = load_file(args.lape)
    lape = {n.split("/", 1)[1]: v for n, v in raw.items() if n.startswith(f"{d_in}/")}
    th = Theta(args.theta, flat_to_state(src[0], d_in), lape)

    @torch.no_grad()
    def correct(tok: torch.Tensor) -> np.ndarray:
        out = []
        for t in tok.split(25):
            hits = lay.logits(t, xt).argmax(-1) == yt
            out.append(
                torch.stack([hits[:, :half].float().mean(1), hits[:, half:].float().mean(1)], 1)
            )
        return torch.cat(out).cpu().numpy()

    def toks(flats: np.ndarray) -> torch.Tensor:
        return torch.stack([th.tokens(flat_to_state(f, d_in)) for f in flats]).to(DEV)

    w_src, w_tgt = toks(src), toks(tgt)
    acc0 = correct(w_src)
    z_src = torch.cat([th.encode(c) for c in w_src.split(25)])
    z_tgt = torch.cat([th.encode(c) for c in w_tgt.split(25)])
    with torch.no_grad():
        dec_src = torch.cat([th.decode(c) for c in z_src.split(25)])
        teacher = torch.cat([lay.logits(t, probe) for t in w_tgt.split(25)]).softmax(-1)
    dz = z_tgt - z_src
    every = torch.arange(k, device=DEV)

    def residual(z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return w_src[ids] + th.decode(z) - dec_src[ids]

    @torch.no_grad()
    def decoded(z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return torch.cat([residual(a, b) for a, b in zip(z.split(25), ids.split(25), strict=True)])

    perm = np.random.default_rng(0).permutation(k)
    vi, ri = np.sort(perm[: args.val]), np.sort(perm[args.val :])
    val, rep = torch.as_tensor(vi, device=DEV), torch.as_tensor(ri, device=DEV)

    # Latent Z0 predictor (no sample information, so one fit serves every budget), as latent_cwup.
    def fit_z0(train: torch.Tensor):
        mu, sd = z_src[train].mean((0, 1)), z_src[train].std((0, 1)) + 1e-8
        x, scale = (z_src - mu) / sd, dz[train].std((0, 1)) + 1e-8
        torch.manual_seed(0)
        net = ContextNet(x.shape[-1], dz.shape[-1]).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.fit_steps)
        gen = torch.Generator(device=DEV).manual_seed(0)
        for _ in range(args.fit_steps):
            ids = train[torch.randperm(len(train), generator=gen, device=DEV)[:8]]
            step = net(x[ids], lay.layer)
            p = torch.randint(len(probe), (256,), generator=gen, device=DEV)
            lg = lay.logits(residual(z_src[ids] + step * scale, ids), probe[p])
            kl = -(teacher[ids][:, p] * lg.log_softmax(-1)).sum(-1).mean()
            loss = 3.0 * kl + 0.1 * ((step - dz[ids] / scale) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()

        @torch.no_grad()
        def predict(ids: torch.Tensor) -> torch.Tensor:
            return z_src[ids] + net(x[ids], lay.layer) * scale

        return predict

    z_c = z_src.clone()
    z_c[val] = fit_z0(rep)(val)
    for fold in np.array_split(np.arange(len(ri)), args.folds):
        held = torch.as_tensor(fold, device=DEV)
        train = rep[torch.as_tensor(np.setdiff1d(np.arange(len(ri)), fold), device=DEV)]
        z_c[rep[held]] = fit_z0(train)(rep[held])
    w_lat = decoded(z_c, every)
    gen = torch.Generator(device=DEV).manual_seed(123)

    def noise_like(x: torch.Tensor, norm: torch.Tensor, mask: torch.Tensor | None = None):
        r = torch.randn(x.shape, generator=gen, device=DEV)
        if mask is not None:
            r = r * mask
        return r * (norm / r.flatten(1).norm(dim=1)).view(-1, *[1] * (r.ndim - 1))

    def change_norm(w: torch.Tensor) -> torch.Tensor:
        return (w - w_src).flatten(1).norm(dim=1)

    z_rand = z_src + noise_like(z_src, (z_c - z_src).flatten(1).norm(dim=1))
    latent_starts = {
        "latent Z0": w_lat,
        "latent random": decoded(z_rand, every),
        "weight random (latent Z0 norm)": w_src + noise_like(w_src, change_norm(w_lat), th.mask),
    }
    log("latent starts ready")

    def finetune(w0: torch.Tensor, ids: torch.Tensor, sample, budget, lr, steps) -> np.ndarray:
        curves = []
        for wc, c in zip(w0.split(args.chunk), ids.split(args.chunk), strict=True):
            p = wc.clone().requires_grad_(True)
            opt = torch.optim.Adam([p], lr=lr)
            gens = [torch.Generator(device=DEV).manual_seed(7_000_003 + int(i)) for i in c]
            acc = [correct(wc)]
            for t in range(1, steps + 1):
                pick = torch.stack(
                    [torch.randint(budget, (128,), generator=g, device=DEV) for g in gens]
                )
                b = torch.gather(sample[c], 1, pick)
                lg = lay.logits(p * th.mask, xtr[b])
                loss = F.cross_entropy(lg.flatten(0, 1), ytr[b].flatten(), reduction="sum") / 128
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if t % EVERY == 0:
                    acc.append(correct(p.detach() * th.mask))
            curves.append(np.stack(acc, 1))
        return np.concatenate(curves)

    for pred_file in args.preds:
        pf = np.load(pred_file)
        budget = int(pf["budget"])
        sample = torch.from_numpy(d["sample_idx"][:, :budget]).to(DEV)
        w_c = toks(pf["pred"])
        dw = w_c - w_src
        other = torch.empty_like(dw)
        other[rep] = dw[rep.roll(1)]  # a cyclic shift within each split: never the seed's own
        other[val] = dw[val.roll(1)]
        starts = {
            "source": w_src,
            "CWUP": w_c,
            "CWUP, other seed": w_src + other,
            "CWUP, mean": w_src + dw[rep].mean(0, keepdim=True),
            "random (CWUP norm)": w_src + noise_like(w_src, change_norm(w_c), th.mask),
            **latent_starts,
        }
        gains, info = {}, {}
        for name, w in starts.items():
            start_gain = correct(w) - acc0
            best = None
            for lr in FT_LRS:
                curve = finetune(w[val], val, sample, budget, lr, args.ft_max_steps)[..., 0]
                curve = (curve - acc0[vi, 0][:, None]).mean(0)
                j = int(curve.argmax())
                if best is None or curve[j] > best[0]:
                    best = (float(curve[j]), lr, j * EVERY)
            _, lr, steps = best
            end = (
                correct(w[rep])[:, 1]
                if steps == 0
                else finetune(w[rep], rep, sample, budget, lr, steps)[:, -1, 1]
            )
            gains[name] = end - acc0[ri, 1]
            info[name] = {
                "lr": lr,
                "steps": steps,
                "start_gain_points": float(start_gain[ri, 1].mean() * 100),
                "change_norm_median": float(change_norm(w)[rep].median()),
            }
            log(
                f"b{budget} {name}: start {info[name]['start_gain_points']:+.2f}, "
                f"after FT {gains[name].mean() * 100:+.2f} (lr {lr}, {steps} steps)"
            )
        lines = [
            f"## Start control: {d['dataset']}, continuation k={int(d['k'])}, {budget} images",
            "",
            f"Fine-tuning from each start; settings on {len(vi)} validation seeds (half A), report "
            f"on {len(ri)} seeds (half B). Points over the source, 95% CI.",
            "",
            "| start | start alone | after fine-tuning | minus fine-tune from source | setting |",
            "| --- | --- | --- | --- | --- |",
        ]
        for n, g in gains.items():
            s = info[n]
            vs = "" if n == "source" else fmt(g - gains["source"])
            lines.append(
                f"| {n} | {s['start_gain_points']:+.2f} | {fmt(g)} | {vs} | "
                f"lr {s['lr']:g}, {s['steps']} steps, change norm {s['change_norm_median']:.2f} |"
            )
        pairs = {
            "CWUP minus random (CWUP norm)": ("CWUP", "random (CWUP norm)"),
            "CWUP minus CWUP other seed": ("CWUP", "CWUP, other seed"),
            "CWUP minus CWUP mean": ("CWUP", "CWUP, mean"),
            "latent Z0 minus latent random": ("latent Z0", "latent random"),
            "latent Z0 minus weight random (latent Z0 norm)": (
                "latent Z0",
                "weight random (latent Z0 norm)",
            ),
        }
        lines += ["", "| paired difference after fine-tuning | points [95% CI] |", "| --- | --- |"]
        lines += [f"| {n} | {fmt(gains[a] - gains[b])} |" for n, (a, b) in pairs.items()]
        args.out.mkdir(parents=True, exist_ok=True)
        payload = {
            "budget": budget,
            "report_seed_ids": ri.tolist(),
            "gains_points": {n: boot(g * 100) for n, g in gains.items()},
            "paired_points": {n: boot((gains[a] - gains[b]) * 100) for n, (a, b) in pairs.items()},
            "per_seed_gains": {n: g.tolist() for n, g in gains.items()},
            "info": info,
        }
        (args.out / f"continuation_b{budget}.json").write_text(json.dumps(payload, indent=2))
        (args.out / f"continuation_b{budget}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
