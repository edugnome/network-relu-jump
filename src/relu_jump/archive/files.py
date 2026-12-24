"""Read and write canonical experiment records.

Compare file digests with the caller's trusted inventory. New files appear
atomically and existing records are preserved.
"""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def encode(obj: object) -> bytes:
    """Encode finite JSON values with sorted keys and a terminating newline."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode()


def digest(raw: bytes) -> str:
    """Return the SHA-256 identity of an in-memory byte sequence."""
    return hashlib.sha256(raw).hexdigest()


def file_sha(path: Path) -> str:
    """Stream a file through SHA-256."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def member(root: Path, name: str) -> Path:
    """Locate a regular file beneath the resolved root.

    Reject absolute paths, parent traversal and symlinks. The caller verifies the
    file contents.
    """
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("unsafe path")

    if not path.is_file() or path.resolve() != root.resolve() / name:
        raise ValueError(f"not a file: {name}")

    return path


def store_new(path: Path, raw: bytes) -> None:
    """Atomically create the file or raise FileExistsError if the path is taken."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)

    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def same_frame(name: str, original: bytes, fresh: bytes, source_ids=None) -> bool:
    """Match every byte except a separately authenticated evaluator digest."""
    if source_ids is None or name != "summary.json":
        return original == fresh

    before, after = source_ids
    left, right = json.loads(original), json.loads(fresh)
    if encode(left) != original or encode(right) != fresh:
        return False

    if left["provenance"]["source_sha256"] != before:
        return False
    if right["provenance"]["source_sha256"] != after:
        return False

    left["provenance"]["source_sha256"] = after
    return encode(left) == fresh


def read_index(raw: bytes) -> dict[str, dict]:
    """Recover one canonical record per run; reject duplicate JSON keys."""
    records = json.loads(raw)
    if not isinstance(records, dict) or encode(records) != raw:
        raise ValueError("noncanonical run index")
    return records
