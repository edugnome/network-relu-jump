"""Verify experiment inputs, archived source files and the running package.

Check both compressed and decompressed data against the input inventory. Read
archived sources as bytes for checksum verification. For the running package,
also compare the imported bytecode with a fresh compilation.
"""

import gzip
import hashlib
import importlib.util
import json

# isort: split
import os
import re
import sys
import tomllib
from dataclasses import dataclass

# isort: split
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any, Protocol

import torch

from relu_jump.archive.files import digest, encode, file_sha
from relu_jump.archive.files import member as member
from relu_jump.archive.identity import source_hashes
from relu_jump.events.detection import rank_for_seed
from relu_jump.events.schema import EventID, SegmentID

SOURCE_SHA = "08d44733a027872bb43c444868033b816d8190f9b009a1067b74dbd2aef2fb8e"


def _need(test: bool, msg: str) -> None:
    """Reject a failed provenance or runtime requirement with its supplied message."""
    if not test:
        raise ValueError(msg)


class _Readable(Protocol):
    """Provide a binary read interface for bounded-memory input hashing."""

    def read(self, size: int = -1, /) -> bytes:
        """Read at most size bytes, or all remaining bytes when size is negative."""
        ...


def stream_sha(f: _Readable) -> str:
    """Hash the input stream in one-mebibyte chunks."""
    h = hashlib.sha256()
    while data := f.read(1024 * 1024):
        h.update(data)
    return h.hexdigest()


def _checked(root: Path, name: str, expected: str) -> bytes:
    """Read a confined regular member and require its expected SHA-256 digest."""
    raw = member(root, name).read_bytes()
    _need(digest(raw) == expected, f"checksum mismatch: {name}")
    return raw


def _sums(raw: bytes) -> dict[str, str]:
    """Parse unique checksum entries with restricted ASCII paths.

    The file reader checks containment when opening each path.
    """
    result = {}

    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-zA-Z0-9./_-]+)", line)
        if not match or match[2] in result:
            raise ValueError("malformed checksum list")

        result[match[2]] = match[1]
    return result


def verify_sources(root: Path) -> None:
    """Authenticate the pinned source manifest, its files and the executing package."""
    raw = member(root, "data/evidence/SOURCE.sha256").read_bytes()
    _need(digest(raw) == SOURCE_SHA, "unexpected source manifest")
    accepted = _sums(raw)

    for name, expected in accepted.items():
        _checked(root, name, expected)
    _package(root, accepted)


def verify_archive_sources(
    root: Path, receipt: Path
) -> tuple[dict[str, str], dict[str, str]]:
    """Verify the recorded source files against the archived experiment manifest."""

    top = _checked(
        receipt,
        "RECEIPT.sha256",
        "13bb8b0d5c7dc2bd32d0083ee8c35ce7687b1ace2cd55ac1ee917e25dc699e5a",
    )

    chain = {n: _checked(receipt, n, h) for n, h in _sums(top).items()}
    science = _sums(chain["SCIENCE.sha256"])
    accepted = _sums(chain["C4-SOURCE.sha256"])
    _need(science.items() <= accepted.items(), "archive design mismatch")

    for name, expected in accepted.items():
        _checked(root, name, expected)
    return science, accepted


def check_archived_evaluator(
    source: Path, accepted: dict[str, str], body: dict[str, Any]
) -> None:
    """Match archived evaluator files to the declared module list and digests."""
    executable = body["executable"]

    _need(
        set(executable) - accepted.keys() == set(body["new_modules"]),
        "archive file set",
    )

    for name, expected in executable.items():
        _checked(source, name, expected)
    for name, expected in body["launch_envelope"].items():
        locations = (source.parent / "build", source / "working/reviews")
        present = [member(base, name) for base in locations if (base / name).exists()]

        _need(
            bool(present) and all(file_sha(f) == expected for f in present),
            "archive supervisor",
        )


def config_from(root: Path, science: dict[str, str]) -> dict[str, Any]:
    """Authenticate the study configuration and require disabled confirm-phase
    fitting.
    """
    name = "configs/confirm.toml"
    cfg = tomllib.loads(_checked(root, name, science[name]).decode())

    _need(
        cfg["phase"] == "confirm" and cfg["run_enabled"] is False,
        "invalid study design",
    )

    return cfg


def _golden_event(cohort: dict[str, Any], case: dict[str, Any], step: int) -> EventID:
    """Build a golden event identity at one adjacent optimizer-step pair."""
    dataset, split = cohort["event_dataset"], cohort["event_split"]
    seed, example = case["seed"], case["example"]
    segment = SegmentID(dataset, split, seed, example, step, step + 1)

    return EventID(
        segment, float.fromhex(case["fraction_hex"]), case["layer"], case["neuron"]
    )


def verify_golden(root: Path, cfg: dict[str, Any]) -> None:
    """Compare live salted selection order with authenticated golden event vectors."""
    sel = cfg["selection"]
    gold = json.loads(_checked(root, sel["golden_vector"], sel["golden_sha256"]))
    salt, limit = sel["hash_salt"], sel["max_per_seed"]
    _need(salt == gold["salt"] and limit == gold["cap_per_seed"], "golden policy")

    for case in gold["cases"]:
        cohort = cfg["cohorts"][case["dataset"]]
        first, last = case["step_range_inclusive"]
        ids = [_golden_event(cohort, case, step) for step in range(first, last + 1)]
        kept = []

        for event in rank_for_seed(reversed(ids), salt=salt, limit=limit):
            selection = digest(salt.encode() + b"\0" + bytes.fromhex(event.key))
            record = dict(step_before=event.segment.step_before, event_key=event.key)

            record["selection_digest"] = selection
            kept.append(record)

        _need(
            ids[0].key == case["first_event_key"] and kept == case["kept"],
            "live selection differs from golden vectors",
        )


def _input_hashes(inputs: Path, row: dict[str, Any]) -> dict[str, str]:
    """Authenticate compressed dataset bytes before checking their decompressed
    digest.
    """
    path = member(inputs, row["path"])
    with path.open("rb") as f:
        packed = stream_sha(f)
        _need(packed == row["packed_sha256"], f"packed input mismatch: {path.name}")

        f.seek(0)
        with gzip.GzipFile(fileobj=f) as gz:
            raw = stream_sha(gz)
    _need(raw == row["raw_sha256"], f"raw input mismatch: {path.name}")
    return {"packed_sha256": packed, "raw_sha256": raw}


def input_inventory(root: Path, inputs: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Bind each configured cohort to both stored and decompressed input identities."""
    registry = json.loads(
        _checked(root, cfg["input_registry"], cfg["input_registry_sha256"])
    )
    inventory = {}

    for name in cfg["cohorts"]:
        files = {}
        for row in registry[name]["files"]:
            files[row["path"]] = _input_hashes(inputs, row)
        inventory[name] = files

    return inventory


def _check_package_entries(base: Path, current: dict[str, str]) -> None:
    """Reject symlinks and unlisted package entries except cached Python bytecode."""
    for path in base.rglob("*"):
        item = path.relative_to(base)
        if path.is_symlink():
            raise ValueError(f"unbound package entry: {item}")

        if not path.is_dir() and "src/relu_jump/" + item.as_posix() not in current:
            if not (item.parent.name == "__pycache__" and path.suffix == ".pyc"):
                raise ValueError(f"unbound package entry: {item}")


def _check_import(pkg: Path, key: str, expected: str) -> None:
    """Require the imported source path, digest and executable bytecode to agree."""
    rel = key.removeprefix("src/relu_jump/")
    mod = key.removeprefix("src/")[:-3].replace("/", ".").removesuffix(".__init__")
    spec = importlib.util.find_spec(mod)

    if spec is None or not spec.origin or not isinstance(spec.loader, SourceFileLoader):
        raise ValueError(f"unexpected executable loader: {mod}")

    src = Path(spec.origin)
    _need(
        src.resolve() == pkg / rel and file_sha(src) == expected,
        f"import mismatch: {mod}",
    )

    # Compare the code itself because a stale cache can share the source
    # timestamp.
    live = spec.loader.get_code(mod)
    _need(
        live == compile(src.read_bytes(), str(src), "exec", dont_inherit=True),
        f"bytecode mismatch: {mod}",
    )


def _package(root: Path, accepted: dict[str, str]) -> dict[str, str]:
    """Bind the package inventory and import loaders to accepted source hashes.

    The module holding the pinned manifest digest is the sole self-hashing exception.
    Reject extra package entries and executable bytecode that disagrees with source.
    """
    current = source_hashes(root)
    pkg = Path(__file__).resolve().parents[1]
    prefix = "src/relu_jump/"

    _need(
        current.keys() - accepted.keys() == {prefix + "archive/integrity.py"},
        "unexpected package files",
    )

    _need(
        all(current[k] == v for k, v in accepted.items() if k.startswith(prefix)),
        "source mismatch",
    )

    for base in {pkg, root / prefix}:
        _check_package_entries(base, current)

    for key in current:
        if key.startswith(prefix) and key.endswith(".py"):
            _check_import(pkg, key, current[key])
    return current


def configure_runtime() -> None:
    """Require unoptimized, single-threaded deterministic CPU execution."""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        _need(os.environ.get(key) == "1", f"require {key}=1 before interpreter startup")
    _need(not sys.flags.optimize, "optimized Python is not the accepted evaluator")

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    _need(torch.get_default_device().type == "cpu", "expected CPU default device")


@dataclass(frozen=True)
class Study:
    """Pair the study configuration with the canonical body that binds its evidence."""

    config: dict[str, Any]
    body: dict[str, Any]

    @property
    def binding_id(self) -> str:
        """Hash the canonical study body to obtain its namespace identity."""
        return digest(encode(self.body))

    def document(self) -> bytes:
        """Encode the study body together with its derived binding identity."""
        return encode({"binding_id": self.binding_id, "study": self.body})

    def provenance(self, name: str) -> dict[str, str]:
        """Derive cohort input, protocol, configuration, executable and runtime
        provenance.
        """
        sci = self.body["science"]
        provenance = dict(dataset_sha256=digest(encode(self.body["inputs"][name])))

        provenance["protocol_sha256"] = next(
            v for k, v in sci.items() if k.endswith("/protocol.md")
        )

        provenance.update(
            config_sha256=sci["configs/confirm.toml"],
            namespace=self.binding_id,
            source_sha256=digest(encode(self.body["executable"])),
        )

        provenance["lock_sha256"] = self.body["lock_sha256"]
        provenance.update(
            {k: self.body["runtime"][k] for k in ("python_version", "torch_version")}
        )
        return provenance


def fresh_output(path: Path, protected: tuple[Path, ...]) -> Path:
    """Require a new output path outside every protected input directory."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output must be new: {path}")
    parent = path.parent.resolve(strict=True)
    out = parent / path.name

    _need(
        not any(out.is_relative_to(p.resolve()) for p in protected),
        "output overlaps a protected input",
    )
    return out
