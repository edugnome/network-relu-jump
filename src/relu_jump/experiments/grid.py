"""Compile paired architecture/dataset slots and authenticate balanced panels.

Each panel has four hash-ranked original test rows per class. Its identity binds
both the input inventory and ordered FP64 features before any fit is admitted.
"""

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# isort: split
import csv
import gzip
import hashlib
import json

# isort: split
import struct
import tomllib

import torch
from torch import Tensor, nn

from relu_jump import WIDTHS
from relu_jump.experiments import features

_WIDTHS = {name: (64, m, n, 10) for name, (m, n) in WIDTHS.items()}
_DATA_DIR = {"digits": "digits", "fashion_mnist": "fashion", "kmnist": "kmnist"}
_PHASES = {"calibration": 3, "confirmation_reservation": 20}
_STATUS = "preflight_only"


def _sha(b: bytes) -> str:
    """Return the SHA-256 identity of an input byte sequence."""
    return hashlib.sha256(b).hexdigest()


def _json(value: object) -> bytes:
    """Encode a finite JSON value deterministically for hashing and storage."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


class GridModel(nn.Module):
    """Two ReLU hidden layers and an affine ten-class readout on 64 inputs.

    A has hidden widths 12 and 8; B and C have widths 24 and 16. Main layers
    include biases. C alone adds R x with R shaped [10, 64] and no extra bias;
    R is constructed after the main layers, preserving B's paired main draws.
    """

    def __init__(self, architecture: str) -> None:
        """Construct biased main layers, then C's bias-free input-output map."""
        super().__init__()

        if architecture not in _WIDTHS:
            raise ValueError(f"unknown architecture: {architecture}")

        d, m, n, q = _WIDTHS[architecture]
        self.u = nn.Linear(d, m, dtype=torch.float64, device="cpu")
        self.v = nn.Linear(m, n, dtype=torch.float64, device="cpu")
        self.head = nn.Linear(n, q, dtype=torch.float64, device="cpu")

        self.skip = (
            nn.Linear(d, q, bias=False, dtype=torch.float64, device="cpu")
            if architecture == "C"
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return class logits, adding the direct input contribution only for C."""
        z = self.head(self.v(self.u(x).relu()).relu())
        return z if self.skip is None else z + self.skip(x)


def make_model(architecture: str, *, seed: int) -> GridModel:
    """Initialize in the CPU Linear construction order, with R drawn last for C."""

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return GridModel(architecture)


def rank_panel(
    rows: Mapping[int, int], namespace: str, salt: str
) -> list[dict[str, Any]]:
    """Select the four rows with the lowest hashes per class, breaking ties by ID."""

    groups: list[list[dict[str, Any]]] = [[] for _ in range(10)]
    for row, label in rows.items():
        if type(row) is not int or row < 0:
            raise ValueError("invalid source row or class label")

        if type(label) is not int or not 0 <= label < 10:
            raise ValueError("invalid source row or class label")

        source_id = f"{namespace}/{row}"
        ranked_row = {"row": row, "source_id": source_id, "label": label}
        ranked_row["rank_sha256"] = _sha(f"{salt}\0{source_id}".encode())
        groups[label].append(ranked_row)

    if any(len(group) < 4 for group in groups):
        raise ValueError("not enough eligible rows for four per class")

    ranked = [
        sorted(group, key=lambda r: (r["rank_sha256"], r["row"])) for group in groups
    ]
    return [row for group in ranked for row in group[:4]]


def _verified(path: Path, expected: str) -> bytes:
    """Verify the source bytes against the recorded digest."""
    packed = path.read_bytes()

    if _sha(packed) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")

    return packed


def _raw(path: Path, hashes: list[str]) -> bytes:
    """Authenticate both the compressed source and its decompressed content."""
    raw = gzip.decompress(_verified(path, hashes[0]))

    if _sha(raw) != hashes[1]:
        raise ValueError(f"raw SHA-256 mismatch: {path.name}")

    return raw


def _digits_panel(
    folder: Path, split_path: Path, src: dict, salt: str
) -> tuple[list[dict], Tensor]:
    """Rank digits test rows after excluding the 32 diagnostic probes."""

    data_file, split_file = "digits.csv.gz", "digits-split.json"
    raw = _raw(folder / data_file, src[data_file])
    split = json.loads(_verified(split_path, src[split_file]))
    test, old_probes = split["test"], split["probe_test_ids"]

    if len(test) != 450 or old_probes != test[:32]:
        raise ValueError("unexpected original digits split")

    if sorted(split["train"] + test) != list(range(1797)):
        raise ValueError("unexpected original digits split")

    if split["source_sha256"] != src[data_file][0]:
        raise ValueError("unexpected original digits split")

    rows = [list(map(int, r)) for r in csv.reader(raw.decode("ascii").splitlines())]

    if len(rows) != 1797 or any(len(r) != 65 for r in rows):
        raise ValueError("unexpected digits shape")

    panel = rank_panel(
        {i: rows[i][-1] for i in set(test) - set(old_probes)}, "digits/test", salt
    )

    selected = [rows[row["row"]][:-1] for row in panel]
    values = torch.tensor(selected, dtype=torch.float64, device="cpu")
    return panel, features.digits_features(values)


def _idx(folder: Path, src: dict, part: str, images: bool) -> bytes:
    """Authenticate a complete IDX split and require its exact header and length."""
    name = f"{part}-{'images-idx3' if images else 'labels-idx1'}-ubyte.gz"
    n = 60_000 if part == "train" else 10_000

    header = (
        struct.pack(">4I", 2051, n, 28, 28) if images else struct.pack(">2I", 2049, n)
    )

    raw = _raw(folder / name, src[name])
    size = len(header) + n * (784 if images else 1)

    if not raw.startswith(header) or len(raw) != size:
        raise ValueError(f"unexpected IDX shape: {name}")

    return raw


def idx_features(images: Tensor) -> Tensor:
    """Apply the registered spatial transform to selected 28x28 rows."""

    return features.idx_features(images)


def _idx_panel(
    dataset: str, folder: Path, src: dict, salt: str
) -> tuple[list[dict], Tensor]:
    """Select four examples per class from the verified IDX test split."""

    for images in (True, False):
        _idx(folder, src, "train", images)

    labels = _idx(folder, src, "t10k", False)[8:]
    first = 32 if dataset == "fashion_mnist" else 0  # exclude diagnostic rows

    panel = rank_panel(
        {i: labels[i] for i in range(first, len(labels))}, f"{dataset}/test", salt
    )

    images_raw = _idx(folder, src, "t10k", True)
    selected = bytearray().join(
        images_raw[16 + r["row"] * 784 : 16 + (r["row"] + 1) * 784] for r in panel
    )

    selected_images = torch.frombuffer(selected, dtype=torch.uint8).reshape(-1, 28, 28)
    return panel, idx_features(selected_images)


def _panel(dataset: str, root: Path, split_path: Path, src: dict, salt: str) -> dict:
    """Bind ranked source rows, transformed features, and source hashes in a panel."""
    folder = root / _DATA_DIR[dataset]

    if dataset == "digits":
        rows, values = _digits_panel(folder, split_path, src, salt)
        transform = "cpu fp64 CSV features / 16, original order"

    else:
        rows, values = _idx_panel(dataset, folder, src, salt)
        transform = "cpu fp64 / 255, adaptive_avg_pool2d(8,8), row-major flatten"

    # Fingerprints bind original row IDs to the exact transformed coordinates.
    features.bind_rows(rows, values)

    basis = (
        "original_csv_row_0_based"
        if dataset == "digits"
        else "original_test_idx_row_0_based"
    )

    record: dict[str, Any] = {
        "dataset": dataset,
        "split": "test",
        "source_id_basis": basis,
    }

    record.update(
        excluded_diagnostic_count=0 if dataset == "kmnist" else 32,
        input_directory=_DATA_DIR[dataset],
        source_sha256=src,
    )

    record.update(transform=transform, rank_salt=salt, rows=rows)
    return {**record, "panel_sha256": _sha(_json(record))}


def _validate_registry(cfg: dict) -> None:
    """Require the complete registry and the model factory's exact architecture axes."""
    fields = {"status", "primary_candidate", "panel_salt", "designs"}
    fields.update(("architectures", "datasets", "sources"))

    if set(cfg) != fields or cfg["status"] != _STATUS:
        raise ValueError("expected a preflight grid")

    if not isinstance(cfg["panel_salt"], str) or not cfg["panel_salt"].strip():
        raise ValueError("empty panel salt")

    if set(cfg["sources"]) != set(_DATA_DIR) or set(cfg["datasets"]) != set(_DATA_DIR):
        raise ValueError("incomplete grid registry")

    architectures = {
        a: {"widths": list(w), "has_skip": a == "C"} for a, w in _WIDTHS.items()
    }

    if cfg["architectures"] != architectures:
        raise ValueError("architecture registry does not match the model factory")


def _validate_designs(cfg: dict) -> None:
    """Require full crossed designs and one primary candidate in the base design."""
    if set(cfg["designs"]) != {"2x2", "3x3"}:
        raise ValueError("expected both grid designs")

    for size, design in [(2, "2x2"), (3, "3x3")]:
        architectures, datasets = list(_WIDTHS)[:size], list(_DATA_DIR)[:size]
        expected = {"architectures": architectures, "datasets": datasets}

        if cfg["designs"][design] != expected:
            raise ValueError(f"expected full crossed {design}")

    base = cfg["designs"]["2x2"]
    candidates = {f"{a}/{d}" for a in base["architectures"] for d in base["datasets"]}

    if cfg["primary_candidate"] not in candidates:
        raise ValueError("exactly one primary candidate required in base design")


def _validate_seeds(ds: str, phases: dict, used: set) -> None:
    """Require distinct seeds per phase, disjoint from all previously reserved seeds."""
    if set(phases) != set(_PHASES):
        raise ValueError(f"missing or unknown phase in {ds}")

    for phase, count in _PHASES.items():
        seeds = phases[phase]

        if not isinstance(seeds, list) or len(seeds) != count:
            raise ValueError(f"invalid {ds} {phase} seeds")

        if any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
            raise ValueError(f"invalid {ds} {phase} seeds")

        if len(set(seeds)) != count or not used.isdisjoint(seeds):
            raise ValueError(f"reused {ds} {phase} seed")

        used.update(seeds)


def _validate_sources(ds: str, files: dict) -> None:
    """Require every dataset source and its correctly shaped compressed/raw hashes."""
    names = {"digits.csv.gz", "digits-split.json"}

    if ds != "digits":
        kinds = ("images-idx3", "labels-idx1")
        names = {
            f"{part}-{kind}-ubyte.gz" for part in ("train", "t10k") for kind in kinds
        }

    if not isinstance(files, dict) or set(files) != names:
        raise ValueError(f"incomplete offline {ds} sources")

    for name, value in files.items():
        hashes = [value] if name.endswith(".json") else value
        count = 1 if name.endswith(".json") else 2

        if not isinstance(hashes, list) or len(hashes) != count:
            raise ValueError(f"invalid {ds} source hash: {name}")

        if any(not _valid_hash(h) for h in hashes):
            raise ValueError(f"invalid {ds} source hash: {name}")


def _valid_hash(value) -> bool:
    """Recognize exactly 64 lowercase hexadecimal SHA-256 characters."""
    if not isinstance(value, str) or len(value) != 64:
        return False

    return all(c in "0123456789abcdef" for c in value)


def _validate(cfg: dict) -> None:
    """Validate design, seed reservations, and source inventories before compilation."""
    _validate_registry(cfg)
    _validate_designs(cfg)
    used = set(range(101, 111)) | set(range(201, 211))

    for ds in _DATA_DIR:
        _validate_seeds(ds, cfg["datasets"][ds], used)
        _validate_sources(ds, cfg["sources"][ds])


def _cell(arch: str, ds: str, primary: str) -> dict:
    """Describe one cell's architecture and full versus compact mixed-block axes."""
    cell_id = f"{arch}/{ds}"
    d, m, n, q = _WIDTHS[arch]
    role = "primary_candidate" if cell_id == primary else "replication_candidate"

    record: dict[str, Any] = {"id": cell_id, "architecture": arch, "dataset": ds}
    record.update(role=role, panel_id=f"{ds}/test")

    record.update(widths=[d, m, n, q], has_skip=arch == "C")
    record.update(uv_full_shape=[m * (d + 1), n * (m + 1)])
    record.update(uv_compact_shape=[m, n * (m + 1)])
    return record


def _cell_slots(cell_id: str, ds: str, phases: dict) -> list[dict]:
    """Pair architectures by dataset, phase and seed in the experiment plan."""
    slots = []

    for phase in _PHASES:
        for seed in phases[phase]:
            slot_id = f"grid/{cell_id}/{phase}/{seed}"
            slot = {"id": slot_id, "cell_id": cell_id, "phase": phase}

            slot.update(seed=seed, pair_id=f"grid/{ds}/{phase}/{seed}")
            slots.append(slot)

    return slots


def compile_grid(
    config: Path, design: str = "2x2", *,
    inputs: Path | None = None, digits_split: Path | None = None,
) -> dict:  # fmt: skip
    """Build a plan or verify the source images and include the selected panels."""

    raw = config.read_bytes()
    cfg = tomllib.loads(raw.decode("utf-8"))
    _validate(cfg)

    if design not in cfg["designs"]:
        raise ValueError(f"unknown grid: {design}")

    spec = cfg["designs"][design]

    if (inputs is None) != (digits_split is None):
        raise ValueError(
            "preflight requires both offline inputs and ordered digits split"
        )

    panels = {}
    if inputs is not None and digits_split is not None:
        for ds in spec["datasets"]:
            source, salt = cfg["sources"][ds], cfg["panel_salt"]
            panels[f"{ds}/test"] = _panel(ds, inputs, digits_split, source, salt)

    cells, slots = [], []

    for ds in spec["datasets"]:
        for arch in spec["architectures"]:
            cell = _cell(arch, ds, cfg["primary_candidate"])
            cells.append(cell)
            slots.extend(_cell_slots(cell["id"], ds, cfg["datasets"][ds]))

    record = {"schema": "relu_jump/grid/1", "status": _STATUS, "fit_enabled": False}
    mode = "preflight" if inputs is not None else "dry-run"
    record.update(design=design, mode=mode, config_sha256=_sha(raw))
    record.update(cells=cells, slots=slots, panels=panels)
    return record


def _arguments():
    """Build separate dry-run and authenticated-preflight command parsers."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump grid", description=__doc__
    )
    actions = parser.add_subparsers(dest="action", required=True)

    configs = Path(__file__).resolve().parents[1] / "config"

    for name in ("dry-run", "preflight"):
        sub = actions.add_parser(name)

        help_text = "experiment design (default: cells.toml)"
        sub.add_argument(
            "--config", type=Path, default=configs / "cells.toml", help=help_text
        )

        sub.add_argument("--design", choices=("2x2", "3x3"), default="2x2")
        sub.add_argument(
            "--out", required=True, type=Path, help="path for a new JSON file"
        )

        if name == "preflight":
            _input_arguments(sub)

    return parser


def _input_arguments(parser):
    """Add offline-input and ordered-digits-split arguments to preflight."""
    parser.add_argument(
        "--inputs", required=True, type=Path, help="directory with the input images"
    )

    split = Path(__file__).resolve().parents[3] / "data/digits-split.json"
    help_text = "ordered digits split (JSON)"
    parser.add_argument("--digits-split", default=split, type=Path, help=help_text)


def main(argv=None) -> None:
    """Compile the requested grid into a new JSON file, refusing overwrites."""
    parser = _arguments()
    args = parser.parse_args(argv)

    try:
        inputs = getattr(args, "inputs", None)
        split = getattr(args, "digits_split", None)
        plan = compile_grid(args.config, args.design, inputs=inputs, digits_split=split)

        payload = _json(plan) + b"\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)

        with args.out.open("xb") as f:
            f.write(payload)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"grid: {exc}\n")

    print(
        f"{args.action}: {len(plan['cells'])} cells, {len(plan['slots'])} planned slots, "
        f"{len(plan['panels'])} panels"
    )


if __name__ == "__main__":
    main()
