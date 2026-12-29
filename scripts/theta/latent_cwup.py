"""P8 step 3: latent CWUP, revised, against the weight-space CWUP hybrid (Theta env, torch).

    z_n = E(W_n)                         Theta encoder, frozen
    phi = gradients of the sample loss    w.r.t. the latent tokens and the weight tokens at W_n
    dz  = F(z_n, phi)                     per-token network with a pooled context, zero-init head
    W   = W_n + D(z_n + dz) - D(z_n)      residual decoding: W = W_n when dz = 0
    then k steps of fine-tuning in weight space on the same sample (the hybrid)

F is trained with a functional loss (KL to the weight average of several continuations, the less
noisy target of P1b) through the frozen decoder, plus a small MSE on the latent change.

Protocol of ``cwup_tuning`` (P2), so the numbers line up with the weight-space hybrid: 200 seeds,
the same 40 validation seeds and test half A for every choice, the other 160 seeds and half B for
the report, the same labelled samples. The latent predictor is fitted on the report seeds to
predict the validation seeds, and by 5-fold cross-validation over the report seeds for the report.
With ``--compare`` (a P2b JSON, same budget and regime) the weight-space hybrid's per-seed gains
are paired with ours by seed id.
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
from latent_smoke import Layout, Theta, boot, fmt
from safetensors.torch import load_file
from torch import nn

DEV = "cuda"
FT_LRS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
EVERY = 20


class ContextNet(nn.Module):
    """Shared per-token network with a mean-pooled context (permutation-invariant over tokens)."""

    def __init__(self, d_feat: int, d_out: int, hidden: int = 256) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_feat + 4, hidden), nn.GELU())
        self.mid = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.head = nn.Linear(hidden, d_out)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, f: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        one = F.one_hot(layer, 4).to(f.dtype).expand(*f.shape[:2], 4)
        h = self.inp(torch.cat([f, one], -1))
        ctx = h.mean(1, keepdim=True).expand_as(h)
        return self.head(self.mid(torch.cat([h, ctx], -1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--lape", type=Path, required=True)
    ap.add_argument("--theta", type=Path, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", type=Path, default=None, help="P2b JSON for the same budget")
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fit-steps", type=int, default=1000)
    ap.add_argument("--lam-mse", type=float, default=0.1)
    ap.add_argument("--ft-max-steps", type=int, default=600)
    ap.add_argument("--chunk", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:.0f}s] {msg}", flush=True)

    d = np.load(args.data)
    src, tgt1, tgt = d["src"], d["tgt_cont"], d["tgt_cont_avg"]
    k = len(src)
    d_in = (src.shape[1] - 64 - 10 - 640) // 64
    xt, yt = torch.from_numpy(d["x_test"]).to(DEV), torch.from_numpy(d["y_test"]).to(DEV)
    xtr, ytr = torch.from_numpy(d["x_train"]).to(DEV), torch.from_numpy(d["y_train"]).to(DEV)
    if d["sample_idx"].shape[1] < args.budget:
        raise SystemExit(f"exported samples have {d['sample_idx'].shape[1]} images")
    sample = torch.from_numpy(d["sample_idx"][:, : args.budget]).to(DEV)  # nested prefixes
    probe = xtr[: int(d["n_probe"])]
    half = len(yt) // 2
    lay = Layout(d_in)
    raw = load_file(args.lape)
    lape = {n.split("/", 1)[1]: v for n, v in raw.items() if n.startswith(f"{d_in}/")}
    th = Theta(args.theta, flat_to_state(src[0], d_in), lape)

    @torch.no_grad()
    def correct(tok: torch.Tensor) -> np.ndarray:
        """(len, 2): accuracy on test halves A and B."""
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
    assert abs(acc0.mean() - d["test_acc_src"].mean()) < 1e-3, "token layout mismatch"
    gamma1 = correct(toks(tgt1)) - acc0
    z_src = torch.cat([th.encode(c) for c in w_src.split(25)])
    z_tgt = torch.cat([th.encode(c) for c in w_tgt.split(25)])
    with torch.no_grad():
        dec_src = torch.cat([th.decode(c) for c in z_src.split(25)])
    dz = z_tgt - z_src
    log(f"{k} seeds, {th.n} tokens, budget {args.budget}; encoded")

    def residual(z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return w_src[ids] + th.decode(z) - dec_src[ids]

    def sample_loss(tok: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Mean cross-entropy of each network on its own sample, summed over networks."""
        total = 0.0
        for j in range(0, args.budget, 2048):
            b = sample[ids, j : j + 2048]
            lg = lay.logits(tok, xtr[b])
            total = total + F.cross_entropy(lg.flatten(0, 1), ytr[b].flatten(), reduction="sum")
        return total / args.budget

    def features(ids: torch.Tensor) -> torch.Tensor:
        """Gradients of the sample loss w.r.t. the latent tokens and the weight tokens at W_n."""
        z = z_src[ids].clone().requires_grad_(True)
        w = residual(z, ids)
        gz, gw = torch.autograd.grad(sample_loss(w, ids), (z, w))
        return torch.cat([gz, gw], -1)

    phi = torch.cat([features(c) for c in torch.arange(k, device=DEV).split(5)]).detach()
    with torch.no_grad():
        teacher = torch.cat([lay.logits(t, probe) for t in w_tgt.split(25)]).softmax(-1)
    log("features and teacher ready")

    def fit(train: torch.Tensor, use_phi: bool, lam_f: float, seed: int = 0):
        """Train F on ``train``; returns a function from seed ids to predicted latents."""
        raw_f = torch.cat([z_src, phi], -1) if use_phi else z_src
        mu, sd = raw_f[train].mean((0, 1)), raw_f[train].std((0, 1)) + 1e-8
        x = (raw_f - mu) / sd
        scale = dz[train].std((0, 1)) + 1e-8
        torch.manual_seed(seed)
        net = ContextNet(x.shape[-1], dz.shape[-1]).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.fit_steps)
        gen = torch.Generator(device=DEV).manual_seed(seed)
        for _ in range(args.fit_steps):
            ids = train[torch.randperm(len(train), generator=gen, device=DEV)[:8]]
            step = net(x[ids], lay.layer)
            p = torch.randint(len(probe), (256,), generator=gen, device=DEV)
            lg = lay.logits(residual(z_src[ids] + step * scale, ids), probe[p])
            kl = -(teacher[ids][:, p] * lg.log_softmax(-1)).sum(-1).mean()
            loss = lam_f * kl + args.lam_mse * ((step - dz[ids] / scale) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()

        @torch.no_grad()
        def predict(ids: torch.Tensor) -> torch.Tensor:
            return z_src[ids] + net(x[ids], lay.layer) * scale

        return predict

    @torch.no_grad()
    def decoded(z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [residual(zc, ic) for zc, ic in zip(z.split(25), ids.split(25), strict=True)]
        )

    def finetune(w0: torch.Tensor, ids: torch.Tensor, lr: float, steps: int) -> np.ndarray:
        """Accuracy (halves A, B) every EVERY Adam steps on the weights: (len, steps/EVERY+1, 2)."""
        curves = []
        for wc, c in zip(w0.split(args.chunk), ids.split(args.chunk), strict=True):
            p = wc.clone().requires_grad_(True)
            opt = torch.optim.Adam([p], lr=lr)
            gens = [torch.Generator(device=DEV).manual_seed(7_000_003 + int(i)) for i in c]
            acc = [correct(wc)]
            for t in range(1, steps + 1):
                pick = torch.stack(
                    [torch.randint(args.budget, (128,), generator=g, device=DEV) for g in gens]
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

    def tuned_finetune(w_val, w_rep, base_val, name: str) -> np.ndarray:
        """Choose (lr, steps) on the validation seeds and half A; return report gains on half B."""
        best = None
        for lr in FT_LRS:
            curve = (finetune(w_val, val, lr, args.ft_max_steps)[..., 0] - base_val[:, None]).mean(
                0
            )
            j = int(curve.argmax())
            if best is None or curve[j] > best[0]:
                best = (float(curve[j]), lr, j * EVERY)
        _, lr, steps = best
        info[name] = {"lr": lr, "steps": steps, "val_gain_points": best[0] * 100}
        if steps == 0:
            end = correct(w_rep)[:, 1]
        else:
            end = finetune(w_rep, rep, lr, steps)[:, -1, 1]
        log(f"{name}: lr {lr} steps {steps}")
        return end - acc0[ri, 1]

    perm = np.random.default_rng(0).permutation(k)  # same split as cwup_tuning.split_seeds
    vi, ri = np.sort(perm[: args.val]), np.sort(perm[args.val :])
    val, rep = torch.as_tensor(vi, device=DEV), torch.as_tensor(ri, device=DEV)
    info: dict = {}
    gains: dict[str, np.ndarray] = {
        "target, one continuation": gamma1[ri, 1],
        "fine-tune from source": tuned_finetune(
            w_src[val], w_src[rep], acc0[vi, 0], "fine-tune from source"
        ),
    }

    for use_phi in (True, False):
        tag = "with phi" if use_phi else "without phi (Z0)"
        val_scores = {}
        for lam_f in (1.0, 3.0):
            z_val = fit(rep, use_phi, lam_f)(val)
            val_scores[lam_f] = float((correct(decoded(z_val, val)) - acc0[vi])[:, 0].mean())
            log(f"latent CWUP {tag}, lam_f {lam_f}: val gain {val_scores[lam_f] * 100:+.2f}")
        lam_f = max(val_scores, key=val_scores.__getitem__)
        z_val = fit(rep, use_phi, lam_f)(val)
        z_rep = torch.zeros_like(z_src[rep])
        for fold in np.array_split(np.arange(len(ri)), args.folds):
            held = torch.as_tensor(fold, device=DEV)
            train = rep[torch.as_tensor(np.setdiff1d(np.arange(len(ri)), fold), device=DEV)]
            z_rep[held] = fit(train, use_phi, lam_f)(rep[held])
        w_val, w_rep = decoded(z_val, val), decoded(z_rep, rep)
        name = f"latent CWUP {tag}"
        gains[name] = correct(w_rep)[:, 1] - acc0[ri, 1]
        info[name] = {
            "lam_f": lam_f,
            "val_gains_points": {str(a): b * 100 for a, b in val_scores.items()},
            "latent_cosine": F.cosine_similarity(
                (z_rep - z_src[rep]).flatten(1), dz[rep].flatten(1)
            )
            .mean()
            .item(),
        }
        log(f"{name}: {gains[name].mean() * 100:+.2f}")
        gains[f"{name} + fine-tune"] = tuned_finetune(
            w_val, w_rep, acc0[vi, 0], f"{name} + fine-tune"
        )

    ref = None
    if args.compare is not None:
        c = json.loads(args.compare.read_text())
        pos = {s: i for i, s in enumerate(c["report_seed_ids"])}
        order = [pos[int(s)] for s in ri]
        for key, name in (
            ("finetune (tuned on held-out)", "P2b: fine-tune (JAX)"),
            ("Z2 tuned + fine-tune", "P2b: weight-space CWUP + fine-tune"),
        ):
            gains[name] = np.asarray(c["per_seed_gains"][key])[order]
        ref = "P2b: weight-space CWUP + fine-tune"

    pairs = {
        "latent hybrid minus fine-tune": (
            "latent CWUP with phi + fine-tune",
            "fine-tune from source",
        ),
        "latent hybrid: with minus without phi": (
            "latent CWUP with phi + fine-tune",
            "latent CWUP without phi (Z0) + fine-tune",
        ),
        "latent CWUP alone minus fine-tune": ("latent CWUP with phi", "fine-tune from source"),
    }
    if ref:
        pairs["latent hybrid minus weight-space hybrid (P2b)"] = (
            "latent CWUP with phi + fine-tune",
            ref,
        )
        pairs["fine-tune: ours minus P2b (protocol check)"] = (
            "fine-tune from source",
            "P2b: fine-tune (JAX)",
        )
    lines = [
        f"## Latent CWUP: {d['dataset']}, continuation k={int(d['k'])}, {args.budget} images",
        "",
        f"{len(ri)} report seeds (half B); choices on {len(vi)} other seeds (half A). Trained on "
        f"the weight average of {int(d['draws'])} continuations. Points over copying, 95% CI.",
        "",
        "| method | gain [95% CI] | setting |",
        "| --- | --- | --- |",
    ]
    for n, g in gains.items():
        s = info.get(n, {})
        note = f"lr {s['lr']:g}, {s['steps']} steps" if "lr" in s else ""
        if "lam_f" in s:
            note = f"lam_f {s['lam_f']:g}, latent cosine {s['latent_cosine']:.2f}"
        lines.append(f"| {n} | {fmt(g)} | {note} |")
    lines += ["", "| paired difference | points [95% CI] |", "| --- | --- |"]
    lines += [f"| {n} | {fmt(gains[a] - gains[b])} |" for n, (a, b) in pairs.items()]
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": str(d["dataset"]),
        "budget": args.budget,
        "report_seed_ids": ri.tolist(),
        "gains_points": {n: boot(g * 100) for n, g in gains.items()},
        "paired_points": {n: boot((gains[a] - gains[b]) * 100) for n, (a, b) in pairs.items()},
        "per_seed_gains": {n: g.tolist() for n, g in gains.items()},
        "info": info,
        "seconds": time.time() - t0,
    }
    tag = f"continuation_b{args.budget}"
    (args.out / f"{tag}.json").write_text(json.dumps(payload, indent=2))
    (args.out / f"{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
