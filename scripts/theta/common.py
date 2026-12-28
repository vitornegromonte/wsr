"""Shared helpers for the Theta scripts (PyTorch environment, not the project's JAX env).

Our zoo stores each one-hidden-layer MLP as the flat vector of ``jax.flatten_util.ravel_pytree``
over the Flax parameters. Flax dicts flatten in sorted key order, so the layout is
``Dense_0/bias (H), Dense_0/kernel (D, H), Dense_1/bias (C), Dense_1/kernel (H, C)``, row-major.
A PyTorch ``nn.Linear`` stores ``weight`` as (out, in), the transpose of a Flax kernel.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

HIDDEN, CLASSES = 64, 10


def make_mlp(d_in: int) -> nn.Sequential:
    """The zoo's architecture; state-dict keys ``0.weight, 0.bias, 2.weight, 2.bias``."""
    return nn.Sequential(nn.Linear(d_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, CLASSES))


def flat_to_state(flat: np.ndarray, d_in: int) -> dict[str, torch.Tensor]:
    h, c = HIDDEN, CLASSES
    sizes = [h, d_in * h, c, h * c]
    if flat.shape[-1] != sum(sizes):
        raise ValueError(f"flat vector has {flat.shape[-1]} entries, expected {sum(sizes)}")
    b0, k0, b1, k1 = np.split(flat, np.cumsum(sizes)[:-1])
    return {
        "0.weight": torch.from_numpy(k0.reshape(d_in, h).T.copy()),
        "0.bias": torch.from_numpy(b0.copy()),
        "2.weight": torch.from_numpy(k1.reshape(h, c).T.copy()),
        "2.bias": torch.from_numpy(b1.copy()),
    }


def state_to_flat(state: dict[str, torch.Tensor]) -> np.ndarray:
    get = lambda k: state[k].detach().float().cpu().numpy()  # noqa: E731
    return np.concatenate(
        [get("0.bias"), get("0.weight").T.ravel(), get("2.bias"), get("2.weight").T.ravel()]
    ).astype(np.float32)


@torch.inference_mode()
def accuracy(flats: np.ndarray, x: torch.Tensor, y: torch.Tensor, d_in: int) -> np.ndarray:
    """Test accuracy of each flat network (rows of ``flats``) on ``(x, y)``, on x's device."""
    out = []
    for flat in flats:
        st = {k: v.to(x.device) for k, v in flat_to_state(flat, d_in).items()}
        h = torch.relu(x @ st["0.weight"].T + st["0.bias"])
        logits = h @ st["2.weight"].T + st["2.bias"]
        out.append((logits.argmax(1) == y).float().mean().item())
    return np.asarray(out)
