"""Verify source files, signed blocks and diagnostic inputs before use."""

import gzip
import hashlib
import io
import json
import shutil

# isort: split
import struct
import tarfile
import tomllib
from pathlib import Path

import pytest
import torch

from relu_jump.archive import bundles, storage
from relu_jump.archive import integrity as b

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/evidence/SOURCE.sha256"


def test_current_source_and_selection_order():
    """Current sources and live salted selection match the pinned manifests and
    vectors.
    """
    b.verify_sources(ROOT)
    cfg = tomllib.loads((ROOT / "tests/fixtures/confirm.toml").read_text())
    b.verify_golden(ROOT / "tests", cfg)


def test_altered_source_manifest_rejected(tmp_path):
    """Even a trailing newline invalidates the independently pinned source manifest."""
    f = tmp_path / "data/evidence/SOURCE.sha256"
    f.parent.mkdir(parents=True)
    f.write_bytes(SOURCE.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="source manifest"):
        b.verify_sources(tmp_path)


ARTIFACTS = [
    "src/relu_jump/config/cells.toml",
    "src/relu_jump/hessian/metrics.py",
    "pyproject.toml",
]


@pytest.mark.parametrize("artifact", ARTIFACTS)
def test_source_and_config_tampering(tmp_path, artifact):
    """Altered source, configuration or package metadata fails the sealed source
    chain.
    """
    files = [*b._sums(SOURCE.read_bytes()), "data/evidence/SOURCE.sha256"]

    for name in files:
        dest = tmp_path / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, dest)

    with (tmp_path / artifact).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="mismatch"):
        b.verify_sources(tmp_path)


def test_registered_bytes_not_just_registry(tmp_path):
    """The compressed dataset bytes must match the registry digest."""
    cfg = tomllib.loads((ROOT / "tests/fixtures/confirm.toml").read_text())
    (tmp_path / "digits").mkdir()
    (tmp_path / "digits/digits.csv.gz").write_bytes(b"wrong")

    with pytest.raises(ValueError, match="packed"):
        b.input_inventory(ROOT, tmp_path, cfg)


def test_executable_root_drift_not_just_science(tmp_path):
    """The supplied source tree must match the imported package."""
    package = shutil.copytree(ROOT / "src/relu_jump", tmp_path / "src/relu_jump")
    shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")

    with (package / "experiments/training.py").open("a") as f:
        f.write("\n")

    with pytest.raises(ValueError, match="executing package differs"):
        b.source_hashes(tmp_path)


def test_signed_description_retains_shape_order_and_negative_zero(signed_blocks):
    """Semantic block hashes retain field order, shape and the sign of zero."""
    description = storage._describe(dict(reversed(list(signed_blocks.items()))))
    assert list(description["fields"]) == list(storage.FIELDS)

    field = description["fields"]["h_active"]
    expected = hashlib.sha256(struct.pack("<4d", 0.0, -0.0, 2.0, -3.0)).hexdigest()
    assert field == {"dtype": "<f8", "shape": [2, 2], "sha256": expected}

    ordered = [[name, description["fields"][name]] for name in storage.FIELDS]
    encoded = json.dumps(ordered, sort_keys=True, separators=(",", ":")) + "\n"
    assert description["content_sha256"] == hashlib.sha256(encoded.encode()).hexdigest()

    signed_blocks["h_active"][0, 1] = 0.0
    assert storage._describe(signed_blocks) != description


@pytest.mark.parametrize("invalid", [None, torch.ones(1, dtype=torch.float32)])
def test_signed_description_rejects_invalid_measured_blocks(signed_blocks, invalid):
    """The block description rejects missing and single-precision measurements."""
    signed_blocks["h_active"] = invalid

    with pytest.raises(
        ValueError, match="signed block dtype/device mismatch: h_active"
    ):
        storage._describe(signed_blocks)


def test_signed_replay_checks_bytes_before_loading(
    tmp_path, signed_blocks, monkeypatch
):
    """Replay rejects changed tensor contents and checks file bytes before decoding."""

    (tmp_path / "blocks").mkdir()
    path = tmp_path / "blocks/event.pt"
    torch.save(signed_blocks, path)

    manifest = storage._describe(signed_blocks)
    manifest.update(path="blocks/event.pt", file_sha256=b.file_sha(path))

    storage.verify_blocks(tmp_path, "event", manifest)
    signed_blocks["h_active"][0, 0] = 7.0
    torch.save(signed_blocks, path)
    manifest["file_sha256"] = b.file_sha(path)

    with pytest.raises(ValueError, match="replay signed tensor content mismatch"):
        storage.verify_blocks(tmp_path, "event", manifest)

    path.write_bytes(b"untrusted")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("loaded bad bytes"))
    with pytest.raises(ValueError, match="replay block file digest mismatch"):
        storage.verify_blocks(tmp_path, "event", manifest)


def test_bundle_round_trip_and_fixed_metadata(tmp_path, monkeypatch):
    """Lossless archives have fixed neutral metadata and reject altered compressed
    bytes.
    """
    source = tmp_path / "source"
    source.mkdir()
    (source / "states.pt").write_bytes(b"opaque recorded state")

    manifest = {"files": {"states.pt": b.file_sha(source / "states.pt")}}
    (source / "manifest.json").write_bytes(b.encode(manifest))

    runs = tmp_path / "runs"
    runs.mkdir()
    path = runs / "seed.tar.xz"
    bundles.pack(source, path, bundles.expected_files(manifest))
    index = f"{b.file_sha(path)}  seed.tar.xz\n".encode()

    (runs / "SHA256SUMS").write_bytes(index)
    monkeypatch.setattr(bundles, "EVIDENCE", tmp_path)
    monkeypatch.setattr(bundles, "PACK_INDEX", hashlib.sha256(index).hexdigest())
    target = tmp_path / "restored"
    bundles.unpack("seed", manifest, target)

    assert (target / "states.pt").read_bytes() == (source / "states.pt").read_bytes()
    assert (target / "manifest.json").read_bytes() == b.encode(manifest)
    with tarfile.open(path, "r:xz") as archive:
        members = archive.getmembers()
        assert [m.name for m in members] == ["manifest.json", "states.pt"]

    assert all(m.uid == m.gid == m.mtime == 0 for m in members)
    assert all(m.uname == m.gname == "" for m in members)
    path.write_bytes(b"untrusted compressed archive")
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        bundles.unpack("seed", manifest)


def test_recorded_event_converts_names_without_mutating_measurement():
    """Diagnostic field translation preserves values without mutating its input
    record.
    """
    diagnostics = {"method": "exact-root/physical-offset-AD", "forward_audited": True}
    row = {"diagnostics": diagnostics, "eta": 0.25}
    recorded = bundles.recorded_event(row)

    assert recorded["eta"] == row["eta"]
    assert recorded["diagnostics"]["strict_b1_forward_audited"] is True

    assert diagnostics == {
        "method": "exact-root/physical-offset-AD",
        "forward_audited": True,
    }

    with pytest.raises(ValueError, match="unexpected differentiation method"):
        bundles.recorded_event(recorded)


def test_input_inventory_checks_both_compressed_and_raw_bytes(tmp_path, monkeypatch):
    """Input inventory requires both compressed and decompressed dataset digests."""
    raw = b"dataset records\n"
    packed = gzip.compress(raw, mtime=0)
    (tmp_path / "data.gz").write_bytes(packed)

    entry = dict(
        path="data.gz", packed_sha256=b.digest(packed), raw_sha256=b.digest(raw)
    )
    registry = b.encode({"cohort": {"files": [entry]}})

    monkeypatch.setattr(b, "_checked", lambda *args: registry)
    cfg = dict(
        input_registry="registry", input_registry_sha256="hash", cohorts=["cohort"]
    )
    result = b.input_inventory(tmp_path, tmp_path, cfg)

    assert result == {
        "cohort": {"data.gz": {k: entry[k] for k in entry if k != "path"}}
    }

    entry["raw_sha256"] = "0" * 64
    registry = b.encode({"cohort": {"files": [entry]}})
    with pytest.raises(ValueError, match="raw input mismatch: data.gz"):
        b.input_inventory(tmp_path, tmp_path, cfg)


def test_stream_digest_uses_bounded_reads():
    """The file digest uses bounded reads of a fixed size."""
    raw = b"x" * (2 * 1024**2 + 17)

    class BoundedStream(io.BytesIO):
        """Reject any request outside the prescribed chunk size."""

        def read(self, size=-1):
            """Require a one-mebibyte read request before returning the next stream
            chunk.
            """
            assert size == 1024**2
            return super().read(size)

    assert b.stream_sha(BoundedStream(raw)) == hashlib.sha256(raw).hexdigest()
