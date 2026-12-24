"""Pack and verify one archive per diagnostic run.

Separate indexes identify the original manifests and the compressed archives.
Check each archive before opening it, then verify every member against the run
manifest before writing it to disk.
"""

import io
import tarfile
import tomllib
from pathlib import Path

from .files import digest as sha
from .files import encode, read_index

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "data/evidence/diagnostic"
BINDING = "a2d563c47e9297ac9ddc7885bbf89f2b4bbf543e0928316064d39d709de25075"
SEED_INDEX = "b8286ccc9072a68870f6a368e38d96d69a82bcf4f1761861a574aa47f78ab05f"
PACK_INDEX = "2e0859b56cd41c59720e08a28114f6e1507ceb1a2b44e8ef932dc01069a06e36"


def manifest_index(index: dict[str, str]) -> None:
    """Require the seed-to-manifest digest map to match the independently pinned
    index.
    """
    if sha(encode(index)) != SEED_INDEX:
        raise ValueError("untrusted registered seed manifest index")


def records():
    """Trust the original manifest digests, independently of the compression format."""
    manifests = read_index((EVIDENCE / "manifests.json").read_bytes())
    manifest_index({tag: sha(encode(doc)) for tag, doc in manifests.items()})
    config = (EVIDENCE / "confirm.toml").read_bytes()

    for tag, doc in manifests.items():
        if doc["binding_id"] != BINDING or doc["provenance"]["config_sha256"] != sha(
            config
        ):
            raise ValueError(f"different experiment or configuration: {tag}")

    return tomllib.loads(config.decode()), manifests


def expected_files(manifest: dict) -> dict[str, str]:
    """Add canonical manifest bytes to the inventory of recorded file digests."""
    return {**manifest["files"], "manifest.json": sha(encode(manifest))}


def pack(directory: Path, target: Path, expected: dict[str, str]) -> None:
    """Pack verified files in name order with reproducible tar headers.

    Copy the original bytes with fixed ownership and timestamps.
    """
    with tarfile.open(target, "x:xz", format=tarfile.USTAR_FORMAT, preset=1) as archive:
        for name, digest in sorted(expected.items()):
            data = (directory / name).read_bytes()

            if sha(data) != digest:
                raise ValueError(f"recording mismatch: {directory.name}/{name}")

            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def recorded_event(row: dict) -> dict:
    """Map fresh measurements to the diagnostic archive's field names."""
    if row["diagnostics"] is None:
        return row
    info = row["diagnostics"].copy()
    method = info["method"]

    if method != "exact-root/physical-offset-AD" or "strict_b1_forward_audited" in info:
        raise ValueError("unexpected differentiation method or audit field")
    info["method"] = "exact-root/physical-offset-AD/R3-v1"
    info["strict_b1_forward_audited"] = info.pop("forward_audited")
    return {**row, "diagnostics": info}


def pack_hashes() -> dict[str, str]:
    """Authenticate the checksum list that pins each compressed diagnostic run."""
    sums = (EVIDENCE / "runs/SHA256SUMS").read_bytes()
    if sha(sums) != PACK_INDEX:
        raise ValueError("unexpected diagnostic archive index")

    return {
        name: h for h, name in (line.split("  ") for line in sums.decode().splitlines())
    }


def _archive_bytes(name: str) -> bytes:
    """Reject oversized or symlinked archives and authenticate bytes before parsing."""
    checksum = pack_hashes()[name]
    path = EVIDENCE / "runs" / name
    if path.is_symlink() or path.stat().st_size > 16 * 1024**2:
        raise ValueError(f"unexpected diagnostic archive: {name}")

    raw = path.read_bytes()
    if sha(raw) != checksum:
        raise ValueError(f"archive SHA-256 mismatch: {name}")
    return raw


def _member_bytes(archive: tarfile.TarFile, entry: tarfile.TarInfo, digest, tag):
    """Read only bounded regular members whose names and digests are expected."""
    if digest is None or not entry.isfile() or not 0 <= entry.size <= 40_000_000:
        raise ValueError(f"unexpected member: {entry.name}")

    stream = archive.extractfile(entry)
    if stream is None:
        raise ValueError(f"not a file: {entry.name}")

    with stream:
        data = stream.read()
    if sha(data) != digest:
        raise ValueError(f"recording mismatch: {tag}/{entry.name}")
    return data


def unpack(tag: str, manifest: dict, directory: Path | None = None) -> None:
    """Authenticate compressed bytes before parsing, then each member before use."""
    name = tag + ".tar.xz"
    expected = expected_files(manifest)
    raw = _archive_bytes(name)

    if directory is not None:
        directory.mkdir(mode=0o700)
        (directory / "measurement/blocks").mkdir(parents=True)

    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as archive:
        for entry in archive:
            digest = expected.pop(entry.name, None)
            data = _member_bytes(archive, entry, digest, tag)

            # Only names from the independently pinned seed manifest reach disk.
            if directory is not None:
                target = directory / entry.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    out.write(data)

    if expected:
        raise ValueError(f"missing files in {name}: {sorted(expected)}")
