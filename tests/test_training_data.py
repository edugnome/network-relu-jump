"""Check dataset loading, row order and pixel transforms on local input files."""

import csv
import gzip
import hashlib
import json

# isort: split
import os
import shutil
import struct
from pathlib import Path

import pytest
import torch

from relu_jump.experiments.datasets import _idx
from relu_jump.experiments.training import load_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["protocol-inputs.json", "digits-split.json"])
def test_reject_substitution_of_registered_index_before_loading_data(
    tmp_path, filename
):
    """Modified registry or split bytes are rejected before dataset access."""

    (tmp_path / "data").mkdir()
    for name in ("digits-split.json", "protocol-inputs.json"):
        shutil.copyfile(ROOT / "data" / name, tmp_path / "data" / name)

    p = tmp_path / "data" / filename
    p.write_bytes(p.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="SHA-256"):
        load_dataset("digits", tmp_path / "no-inputs", tmp_path)


def test_reject_repacked_gzip_or_unknown_cohort(tmp_path):
    """Repacked digits input and unsupported cohort names are rejected."""
    packed = tmp_path / "digits" / "digits.csv.gz"
    packed.parent.mkdir()
    packed.write_bytes(gzip.compress(b"1,2,3\n"))

    with pytest.raises(ValueError, match="SHA-256"):
        load_dataset("digits", tmp_path, ROOT)

    with pytest.raises(ValueError, match="cohort"):
        load_dataset("mnist", tmp_path, ROOT)


@pytest.mark.parametrize(
    "damage", ["unselected byte", "extra byte", "truncated", "header"]
)
def test_idx_consumes_and_verifies_even_discarded_test_records(tmp_path, damage):
    """IDX authentication covers discarded rows, trailing bytes, and exact headers."""
    original = struct.pack(">2I", 2049, 600) + bytes(i % 10 for i in range(600))

    alternatives = {
        "unselected byte": original[:-1] + b"\x00",
        "extra byte": original + b"\x00",
        "truncated": original[:-1],
    }

    alternatives["header"] = original[:7] + b"\x00" + original[8:]
    changed = alternatives[damage]
    packed = gzip.compress(changed)
    (tmp_path / "labels.gz").write_bytes(packed)

    spec = {"path": "labels.gz", "idx_header": [2049, 600], "payload_bytes": 600}
    spec["packed_sha256"] = hashlib.sha256(packed).hexdigest()
    spec["raw_sha256"] = hashlib.sha256(original).hexdigest()

    with pytest.raises(ValueError, match="SHA-256|IDX"):
        _idx(tmp_path, spec, 32)


def inputs():
    """Locate optional offline inputs or skip input-only scientific checks."""
    path = os.environ.get("RELU_INPUTS")

    if path is None:
        pytest.skip("set RELU_INPUTS for offline input-only checks")

    return Path(path)


def test_registered_digits_full_order_labels_and_scale():
    """Digits loading preserves registered row order, labels, and pixel scaling."""
    root = inputs()
    batch = load_dataset("digits", root, ROOT)
    split = json.loads((ROOT / "data/digits-split.json").read_bytes())

    with gzip.open(root / "digits/digits.csv.gz", "rt", encoding="ascii") as stream:
        rows = [list(map(int, row)) for row in csv.reader(stream)]

    assert batch.probe_ids == tuple(split["test"][:32])
    assert batch.probe_ids[0] == 1535 and len(batch.train_x) == 1347

    splits = [(split["train"], batch.train_x, batch.train_y)]
    splits.append((batch.probe_ids, batch.probe_x, batch.probe_y))

    for ids, x, y in splits:
        values = [[v / 16 for v in rows[i][:-1]] for i in ids]
        assert x.dtype == torch.float64 and y.dtype == torch.long
        assert torch.equal(x, torch.tensor(values, dtype=torch.float64))
        assert y.tolist() == [rows[i][-1] for i in ids]


def test_registered_fashion_order_labels_and_independent_pooling():
    """Fashion labels retain source order; sampled rows match explicit pooling."""
    root = inputs()
    batch = load_dataset("fashion_mnist", root, ROOT)
    assert batch.probe_ids == tuple(range(32))
    assert batch.train_x.shape == (60000, 64) and batch.probe_x.shape == (32, 64)

    for name, selected, x, y in (
        ("train", [0, 31, 511, 512, 59999], batch.train_x, batch.train_y),
        ("t10k", list(range(32)), batch.probe_x, batch.probe_y),
    ):
        assert x.dtype == torch.float64 and y.dtype == torch.long

        with gzip.open(root / f"fashion/{name}-labels-idx1-ubyte.gz", "rb") as labels:
            assert labels.read()[8 : 8 + len(y)] == bytes(y.tolist())

        with gzip.open(root / f"fashion/{name}-images-idx3-ubyte.gz", "rb") as images:
            for i in selected:
                images.seek(16 + i * 784)
                pixels = images.read(784)
                exact = []

                for row in range(8):
                    rr = range(28 * row // 8, (28 * (row + 1) + 7) // 8)

                    for col in range(8):
                        cc = range(28 * col // 8, (28 * (col + 1) + 7) // 8)
                        total = sum(pixels[r * 28 + c] for r in rr for c in cc)
                        exact.append(total / (255 * len(rr) * len(cc)))

                torch.testing.assert_close(
                    x[i], torch.tensor(exact, dtype=torch.float64), rtol=0, atol=1e-15
                )


def test_streamed_features_match_selected_panel_across_chunk_boundary(tmp_path):
    """Chunked IDX features equal the panel transform across the retention boundary."""
    from relu_jump.experiments import features

    count, keep = 515, 513
    pixels = torch.arange(count * 784).remainder(251).to(torch.uint8)
    raw = struct.pack(">4I", 2051, count, 28, 28) + bytes(pixels.tolist())

    packed = gzip.compress(raw, mtime=0)
    (tmp_path / "images.gz").write_bytes(packed)

    spec: dict = {"path": "images.gz", "idx_header": [2051, count, 28, 28]}
    spec.update(payload_bytes=count * 784)
    spec["packed_sha256"] = hashlib.sha256(packed).hexdigest()
    spec["raw_sha256"] = hashlib.sha256(raw).hexdigest()

    actual = _idx(tmp_path, spec, keep)
    expected = features.idx_features(pixels.reshape(count, 28, 28)[:keep])
    assert torch.equal(actual, expected)
