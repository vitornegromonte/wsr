"""Train a zoo of MLPs per dataset size, vectorised over seeds with vmap.

Shared initialisation: seed ``s`` uses the same PRNG key for its initial weights
at every dataset size, so models trained on different sizes start from the same
point. Each seed also gets its own training subset (``subset_indices``) and its
own shuffling key.

Minibatches are gathered from the shared MNIST pool using index arrays, so the
60k subset is never copied once per model.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax
from jaxtyping import Array, Float, Int

from weight_space.core.config import SIZES
from weight_space.core.data import MnistSplits, load_dataset, subset_indices
from weight_space.core.models import DEFAULT_HIDDEN, apply, init_params
from weight_space.core.weights import batched_flatten


def _loss(params, xb, yb):
    logits = apply(params, xb, hidden=DEFAULT_HIDDEN)
    return optax.softmax_cross_entropy_with_integer_labels(logits, yb).mean()


@partial(jax.jit, static_argnames=("epochs", "batch_size", "lr"))
def _train_one(
    init_key: jax.Array,
    shuffle_key: jax.Array,
    indices: Int[Array, " n"],
    x_train: Float[Array, "pool 784"],
    y_train: Int[Array, " pool"],
    epochs: int,
    batch_size: int,
    lr: float,
):
    params = init_params(init_key, DEFAULT_HIDDEN)
    opt = optax.adam(lr)
    opt_state = opt.init(params)

    n = indices.shape[0]
    steps_per_epoch = n // batch_size
    epoch_keys = jax.random.split(shuffle_key, epochs)
    perms = jax.vmap(lambda k: jax.random.permutation(k, indices))(epoch_keys)
    batches = perms[:, : steps_per_epoch * batch_size].reshape(-1, batch_size)

    def step(carry, idx):
        params, opt_state = carry
        loss, grads = jax.value_and_grad(_loss)(params, x_train[idx], y_train[idx])
        updates, opt_state = opt.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), opt_state), loss

    (params, _), _ = lax.scan(step, (params, opt_state), batches)
    return params


def _size_offset(n: int) -> int:
    # Large, size-specific offset so init keys never coincide across sizes or with seeds.
    return 2_000_003 * (n // 1000 + 1)


def train_size(
    splits: MnistSplits,
    n: int,
    seeds: list[int],
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    independent_init: bool = False,
    shuffle_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Train one model per seed on the size-n subset.

    Returns flat weights of shape (len(seeds), P) and test accuracies (len(seeds),).
    """
    indices = jnp.asarray(np.stack([subset_indices(n, s) for s in seeds]))
    # Shared init: the init key depends only on the seed. Independent init: it also
    # depends on the dataset size, so each (seed, size) gets its own starting point.
    init_offset = _size_offset(n) if independent_init else 0
    init_keys = jax.vmap(jax.random.key)(jnp.asarray(seeds) + init_offset)
    shuffle_keys = jax.vmap(jax.random.key)(jnp.asarray(seeds) + 1_000_003 + shuffle_offset)
    x_train = jnp.asarray(splits.x_train)
    y_train = jnp.asarray(splits.y_train)

    train_batch = jax.vmap(
        lambda ik, sk, idx: _train_one(
            ik, sk, idx, x_train, y_train, epochs=epochs, batch_size=batch_size, lr=lr
        )
    )
    params = train_batch(init_keys, shuffle_keys, indices)

    x_test = jnp.asarray(splits.x_test)
    logits = jax.vmap(lambda p: apply(p, x_test, hidden=DEFAULT_HIDDEN))(params)
    acc = (logits.argmax(-1) == jnp.asarray(splits.y_test)[None]).mean(-1)

    flat = batched_flatten(params)
    return np.asarray(flat), np.asarray(acc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MLP zoo for each dataset size.")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--seeds", type=int, default=50, help="models per size")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="first seed (seeds are offset..offset+N-1): fresh initialisations and subsets",
    )
    parser.add_argument(
        "--shuffle-offset",
        type=int,
        default=0,
        help="shift the data-order key: same init and data, different batch order",
    )
    parser.add_argument(
        "--independent-init",
        action="store_true",
        help="give each (seed, size) its own initialisation (control experiment)",
    )
    parser.add_argument("--out", type=Path, default=Path("results/zoo"))
    args = parser.parse_args()

    splits = load_dataset()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    for n in args.sizes:
        flat, acc = train_size(
            splits,
            n,
            seeds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            independent_init=args.independent_init,
            shuffle_offset=args.shuffle_offset,
        )
        np.savez(args.out / f"size_{n}.npz", weights=flat, test_acc=acc, seeds=np.array(seeds))
        print(f"n={n}: weights {flat.shape}, test acc mean={acc.mean():.4f} min={acc.min():.4f}")


if __name__ == "__main__":
    main()
