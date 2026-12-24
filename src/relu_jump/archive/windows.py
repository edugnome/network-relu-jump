"""Read the 65 parameter states and 40 test inputs for each article run.

Each ZIP member is a row-major stream of little-endian binary64 values.
The archive digest covers the test features as well as the trajectories.
The caller also compares individual state digests with results/windows.json.
"""

import io
import struct
import zipfile
from pathlib import Path

import torch

from relu_jump import WIDTHS
from relu_jump.archive.files import digest, member
from relu_jump.reporting.verify import DATA, require, run_name

ARCHIVE = DATA.parent / "data/trajectories.zip"
ARCHIVE_SHA = "83fb25042869febcf055670fee6082611ccd687cc70f77dc560f7dcc4105d240"


def read(path: Path, name: str, dataset: str) -> tuple[bytes, bytes]:
    """Verify the complete archive before reading the specified pair of members."""
    path = member(path.parent, path.name)
    require(path.stat().st_size < 32 * 1024**2, "oversized trajectory archive")
    raw = path.read_bytes()
    require(digest(raw) == ARCHIVE_SHA, "unexpected trajectory archive")

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return archive.read(name + ".f64"), archive.read(dataset + ".f64")


def _matrix(raw: bytes, rows: int, columns: int) -> torch.Tensor:
    """Decode an exact number of doubles with explicit byte order and CPU dtype."""
    size = rows * columns
    require(len(raw) == 8 * size, "inconsistent trajectory dimensions")
    values = struct.unpack(f"<{size}d", raw)
    return torch.tensor(values, dtype=torch.float64, device="cpu").view(rows, columns)


def _states(raw: bytes, network: str):
    """Separate augmented U, V, readout and the optional bias-free shortcut."""
    m, n = WIDTHS[network]
    shapes = [(m, 65), (n, m + 1), (10, n + 1)]
    if network == "C":
        shapes.append((10, 64))

    widths = [a * b for a, b in shapes]
    blocks = _matrix(raw, 65, sum(widths)).split(widths, dim=1)
    layers = [a.reshape(65, *s) for a, s in zip(blocks, shapes, strict=True)]
    u, v, head = layers[:3]

    return [
        (u[i], v[i], head[i], layers[3][i] if network == "C" else None)
        for i in range(65)
    ]


def load(run: dict, panels: list[dict]):
    """Index features and labels by original dataset row for a recorded window."""
    ds = run["dataset"]
    weights, features = read(ARCHIVE, run_name(run), ds)
    rows = [r for r in panels if r["panel"] == "2-3" and r["dataset"] == ds]
    ids = [int(r["example_id"]) for r in rows]

    require(len(set(ids)) == 40, "invalid test panel")
    x = dict(zip(ids, _matrix(features, 40, 64), strict=True))
    labels = {int(r["example_id"]): int(r["label"]) for r in rows}
    return _states(weights, run["network"]), x, labels
