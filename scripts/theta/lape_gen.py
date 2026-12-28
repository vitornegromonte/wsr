"""P8 step 1: LAPE embeddings for our MLP, with Qwen3-Embedding-8B run locally.

Theta needs one LAPE vector per tensor, the embedding of ``LAYER_PROMPT + "name: K, shape: S"``.
Its bundled store does not contain our shapes (no ``(64, 784)``), and the documented way to make
new ones is the Hugging Face inference API, which needs a token. We run the same embedding model
locally instead and check the recipe first: it must reproduce vectors that are in the store
(cosine near 1 after Theta's own normalisation of the first 512 values).

Usage (Theta env, a GPU): python lape_gen.py --theta PATH_TO_SNAPSHOT --out lape.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from theta.lape import LAPE_CONFIG, LAYER_PROMPT, layer_string
from transformers import AutoModel, AutoTokenizer

# Shapes of the zoo's MLPs: MNIST and Fashion-MNIST (784 inputs), CIFAR-10 (3072 inputs).
TENSORS = {
    784: {"0.weight": (64, 784), "0.bias": (64,), "2.weight": (10, 64), "2.bias": (10,)},
    3072: {"0.weight": (64, 3072), "0.bias": (64,), "2.weight": (10, 64), "2.bias": (10,)},
}
CHECKS = [  # strings known to be in the store, of the kinds we need
    "name: mlp.mlp.2.weight, shape: (10, 64)",
    "name: classifier.bias, shape: (10,)",
    "name: backbone.bn1.bias, shape: (64,)",
    "name: blocks.0.linear_tokens.weight, shape: (784, 784)",
]


def last_token_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask[:, -1].all():  # left padding
        return hidden[:, -1]
    lengths = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


@torch.inference_mode()
def embed(texts: list[str], tok, model, eos: bool) -> torch.Tensor:
    if eos:
        texts = [t + tok.eos_token for t in texts]
    batch = tok(texts, padding=True, truncation=True, max_length=8192, return_tensors="pt")
    batch = {k: v.to(model.device) for k, v in batch.items()}
    out = model(**batch).last_hidden_state
    return last_token_pool(out, batch["attention_mask"]).float().cpu()


def prefix(v: torch.Tensor) -> torch.Tensor:
    return F.normalize(v[..., :512].float(), dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta", type=Path, required=True, help="Theta snapshot directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()

    pre = args.theta / "preprocessing"
    rows = json.loads((pre / "lape_index.json").read_text())
    index = {t: i for i, t in enumerate(rows)}
    store = load_file(pre / "lape.safetensors")["embeddings"]

    name, rev = LAPE_CONFIG["tokenizer_id"], LAPE_CONFIG["tokenizer_revision"]
    tok = AutoTokenizer.from_pretrained(
        name, revision=rev, padding_side="left", cache_dir=args.cache
    )
    model = (
        AutoModel.from_pretrained(
            name, revision=rev, torch_dtype=torch.bfloat16, cache_dir=args.cache
        )
        .to("cuda")
        .eval()
    )

    # Which recipe reproduces the store?
    ref = prefix(store[[index[t] for t in CHECKS]])
    best = None
    for eos in (False, True):
        cos = (prefix(embed([LAYER_PROMPT + t for t in CHECKS], tok, model, eos)) * ref).sum(-1)
        print(f"eos={eos}: cosine with store {[round(c, 4) for c in cos.tolist()]}", flush=True)
        if best is None or cos.min() > best[1]:
            best = (eos, float(cos.min()))
    eos, worst = best
    print(f"chosen eos={eos}, worst cosine {worst:.4f}", flush=True)
    if worst < 0.98:
        raise SystemExit("could not reproduce the store's LAPE vectors; not writing output")

    out = {}
    for d_in, tensors in TENSORS.items():
        strings = {k: layer_string(k, s) for k, s in tensors.items()}
        vecs = embed([LAYER_PROMPT + t for t in strings.values()], tok, model, eos)
        for key, v in zip(strings, vecs, strict=True):
            out[f"{d_in}/{key}"] = v.contiguous()
    save_file(out, args.out, metadata={"eos": str(eos), "worst_store_cosine": f"{worst:.5f}"})
    print(f"wrote {args.out}: {sorted(out)}")


if __name__ == "__main__":
    main()
