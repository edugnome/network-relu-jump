"""Read authenticated classification inputs in the registered row order.

Digits retain their original 64 pixels. IDX images use the shared FP64 spatial
averages; streaming bounds memory while authenticating even discarded rows.
"""

import csv
import gzip
import hashlib
import io
import json

# isort: split
import math
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

# isort: split
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from relu_jump.archive.identity import digest
from relu_jump.experiments import features

# The input registry also pins the order of the digits split.
_REGISTRY_SHA = "53599718efe96d447a2e9b580b87a3845b3c38208b9b4883da3b35a8faac47e3"
_CHUNK_IMAGES = 512


@dataclass(frozen=True)
class DatasetBatch:
    """Ordered training rows and a fixed diagnostic panel with original source IDs."""

    train_x: Tensor
    train_y: Tensor

    probe_x: Tensor
    probe_y: Tensor
    probe_ids: tuple[int, ...]


@contextmanager
def one_cpu_thread() -> Iterator[None]:
    """Temporarily use one CPU thread and restore the caller's thread count."""
    old = torch.get_num_threads()

    try:
        if old != 1:
            torch.set_num_threads(1)

        yield
    finally:
        if torch.get_num_threads() != old:
            torch.set_num_threads(old)


def _verified(path: Path, sha: str) -> bytes:
    """Read the exact registered bytes or reject a SHA-256 mismatch."""
    raw = path.read_bytes()

    if digest(raw) != sha:
        raise ValueError(f"SHA-256 mismatch: {path}")

    return raw


def _digits_partition(source: Path, entry: dict, file: dict) -> tuple[list, list]:
    """Authenticate the ordered 1347/450 split and its first 32 test probes."""
    split_path = source / "digits-split.json"
    split = json.loads(_verified(split_path, entry["split_sha256"]))
    train, test = split["train"], split["test"]

    if len(train) != 1347 or len(test) != 450:
        raise ValueError("invalid ordered digits partition")

    if sorted(train + test) != list(range(file["rows"])):
        raise ValueError("invalid ordered digits partition")

    if tuple(split["probe_test_ids"]) != tuple(test[:32]):
        raise ValueError("invalid ordered digits partition")

    if split["source_sha256"] != file["packed_sha256"]:
        raise ValueError("invalid ordered digits partition")

    return train, test


def _digits(inputs: Path, source: Path, entry: dict[str, Any]) -> DatasetBatch:
    """Scale digits pixels and retain registered training and diagnostic row order."""
    (file,) = entry["files"]
    train, test = _digits_partition(source, entry, file)
    ids = tuple(test[:32])
    raw = gzip.decompress(_verified(inputs / file["path"], file["packed_sha256"]))

    if digest(raw) != file["raw_sha256"]:
        raise ValueError("raw SHA-256 mismatch: digits CSV")

    rows = [list(map(int, row)) for row in csv.reader(raw.decode("ascii").splitlines())]

    if len(rows) != file["rows"] or any(len(r) != file["features"] + 1 for r in rows):
        raise ValueError("wrong digits CSV dimensions")

    table = torch.tensor(rows, dtype=torch.long, device="cpu")
    x = features.digits_features(table[:, :-1])
    y = table[:, -1]
    return DatasetBatch(x[train], y[train], x[test[:32]], y[test[:32]], ids)


def _idx_shape(file: dict, keep: int) -> tuple[tuple, int, int, bool]:
    """Validate the registered IDX axes and retained prefix length."""
    header = tuple(file["idx_header"])
    n, width = header[1], math.prod(header[2:])
    images = header[0] == 2051

    if (header[0], header[2:]) not in ((2051, (28, 28)), (2049, ())):
        raise ValueError("invalid registered IDX shape")

    if file["payload_bytes"] != n * width or not 0 < keep <= n:
        raise ValueError("invalid registered IDX shape")

    return header, n, width, images


def _idx_chunk(out: Tensor, payload: bytes, first: int, count: int, width: int):
    """Decode one retained chunk into FP64 image features or integer labels."""
    u8 = torch.frombuffer(bytearray(payload[: count * width]), dtype=torch.uint8)

    if out.ndim == 2:
        out[first : first + count] = features.idx_features(u8.reshape(count, 28, 28))
    else:
        out[first : first + count] = u8


def _idx_stream(stream, file: dict, header: tuple, out: Tensor, n: int, width: int):
    """Verify the entire IDX stream and retain the requested prefix in memory."""
    raw_sha = hashlib.sha256()
    h = stream.read(4 * len(header))

    if h != struct.pack(f">{len(header)}I", *header):
        raise ValueError(f"wrong IDX header: {file['path']}")

    raw_sha.update(h)

    for first in range(0, n, _CHUNK_IMAGES):
        stop = min(first + _CHUNK_IMAGES, n)
        payload = stream.read((stop - first) * width)

        if len(payload) != (stop - first) * width:
            raise ValueError(f"short IDX payload: {file['path']}")

        raw_sha.update(payload)
        count = min(stop, len(out)) - first

        if count > 0:
            _idx_chunk(out, payload, first, count, width)

    if stream.read(1) or raw_sha.hexdigest() != file["raw_sha256"]:
        raise ValueError(f"raw SHA-256 or length mismatch: {file['path']}")


def _idx(inputs: Path, file: dict[str, Any], keep: int) -> Tensor:
    """Retain an IDX prefix only after verifying all compressed and raw bytes."""

    packed = _verified(inputs / file["path"], file["packed_sha256"])
    header, n, width, images = _idx_shape(file, keep)
    shape = (keep, 64) if images else (keep,)
    dtype = torch.float64 if images else torch.long
    out = torch.empty(shape, dtype=dtype, device="cpu")

    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
        _idx_stream(stream, file, header, out, n, width)

    return out


def _fashion(inputs: Path, entry: dict) -> DatasetBatch:
    """Load all Fashion-MNIST training rows and the first 32 test examples."""
    train_x, train_y, probe_x, probe_y = entry["files"]
    ids = tuple(entry["probe_test_ids"])

    if ids != tuple(range(32)):
        raise ValueError("invalid Fashion-MNIST probe IDs")

    x, y = _idx(inputs, train_x, 60000), _idx(inputs, train_y, 60000)
    px, py = _idx(inputs, probe_x, len(ids)), _idx(inputs, probe_y, len(ids))
    return DatasetBatch(x, y, px, py, ids)


def load_dataset(name: str, input_root: Path, source_root: Path) -> DatasetBatch:
    """Return the sealed training split and the 32 ordered diagnostic probes."""

    return load_registered(name, input_root, source_root / "data")


def load_registered(name: str, inputs: Path, config: Path) -> DatasetBatch:
    """Authenticate the input registry before loading either supported dataset."""
    if name not in ("digits", "fashion_mnist"):
        raise ValueError(f"unknown cohort: {name}")

    registry_path = config / "protocol-inputs.json"
    registry = json.loads(_verified(registry_path, _REGISTRY_SHA))
    entry = registry[name]

    with one_cpu_thread():
        if name == "digits":
            return _digits(inputs, config, entry)

        return _fashion(inputs, entry)
