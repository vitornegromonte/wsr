"""One-off CIFAR-10 preparation: download, verify, and convert to a plain ``.npz``.

The official archive stores batches as Python pickles. Unpickling arbitrary data
can run code, so this script:

1. downloads the archive into its own empty directory and checks the published
   MD5 checksum before reading anything;
2. reads only the expected member files, in memory (nothing is extracted to disk);
3. parses them with an unpickler that allows only the numpy array types and
   containers a CIFAR batch contains, and raises on anything else.

The output ``cifar10.npz`` holds uint8 images (N, 32, 32, 3) and int labels, and
is what ``weight_space.core.data.load_cifar10`` reads. Run with ``python -I``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"  # published checksum of the archive
TRAIN_FILES = [f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)]
TEST_FILE = "cifar-10-batches-py/test_batch"

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("_codecs", "encode"),
    ("collections", "OrderedDict"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


def _load_batch(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    batch = _RestrictedUnpickler(io.BytesIO(raw), encoding="bytes").load()
    x = np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    y = np.asarray(batch[b"labels"], dtype=np.int64)
    return x.transpose(0, 2, 3, 1), y  # (N, 32, 32, 3)


def _read_member(tar: tarfile.TarFile, name: str) -> bytes:
    f = tar.extractfile(name)  # reads in memory; never writes to disk
    if f is None:
        raise FileNotFoundError(name)
    return f.read()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download-dir", type=Path, required=True, help="new, empty directory for the archive"
    )
    parser.add_argument("--out", type=Path, default=Path("data/cifar10.npz"))
    args = parser.parse_args()

    args.download_dir.mkdir(parents=True, exist_ok=True)
    if any(args.download_dir.iterdir()):
        raise SystemExit(f"{args.download_dir} is not empty; use a new directory")
    archive = args.download_dir / "cifar-10-python.tar.gz"
    with urllib.request.urlopen(URL, timeout=120) as resp, archive.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)

    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        raise SystemExit(f"checksum mismatch: got {digest}, expected {MD5}")

    with tarfile.open(archive, "r:gz") as tar:
        parts = [_load_batch(_read_member(tar, n)) for n in TRAIN_FILES]
        x_test, y_test = _load_batch(_read_member(tar, TEST_FILE))
    x_train = np.concatenate([p[0] for p in parts])
    y_train = np.concatenate([p[1] for p in parts])
    assert x_train.shape == (50_000, 32, 32, 3) and x_test.shape == (10_000, 32, 32, 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print(f"wrote {args.out}: train {x_train.shape}, test {x_test.shape}, md5 verified")


if __name__ == "__main__":
    main()
