"""Rebuild the balanced test panels for digits and Fashion-MNIST.

For each dataset, exclude the 32 diagnostic examples, then rank the remaining
test examples by hash within each class. All runs use the first four examples
from each class.
"""

from pathlib import Path

import torch

from relu_jump.experiments import features
from relu_jump.experiments import grid as registered
from relu_jump.experiments.datasets import DatasetBatch, load_registered


def _private_inputs(root: Path, expected: dict) -> None:
    """Require private regular copies of every input named by the grid."""
    baseline = root / "baseline/configs"

    for panel in expected["panels"].values():
        folder = root / "inputs" / panel["input_directory"]

        for name in panel["source_sha256"]:
            path = baseline / name if name.endswith(".json") else folder / name

            private = path.is_file() and path.resolve() == path
            if not private or path.stat().st_nlink != 1:
                raise ValueError(f"expected private, regular input copy: {path}")


def grid_preflight(root: Path, expected: dict) -> None:
    """Rebuild the entire accepted 2x2 grid, including both input inventories."""

    _private_inputs(root, expected)
    baseline = root / "baseline/configs"

    split = baseline / "digits-split.json"
    live = registered.compile_grid(
        baseline / "cells.toml", "2x2", inputs=root / "inputs", digits_split=split
    )

    if live != expected:
        raise ValueError("registered grid preflight differs from actual inputs/configs")


def _panel_features(root: Path, panel: dict, dataset: str):
    """Rebuild ranked test features using the dataset's authenticated sources."""
    folder = root / "inputs" / panel["input_directory"]
    src, salt = panel["source_sha256"], panel["rank_salt"]

    if dataset == "digits":
        split = root / "baseline/configs/digits-split.json"
        return registered._digits_panel(folder, split, src, salt)

    return registered._idx_panel(dataset, folder, src, salt)


def _validate_panel(rows: list[dict], x: torch.Tensor, panel: dict):
    """Require 40 distinct registered rows ordered as four examples per class."""
    if x.shape != (40, 64) or x.dtype != torch.float64 or x.device.type != "cpu":
        raise ValueError("invalid calibration features")

    features.bind_rows(rows, x)
    ids = tuple(row["row"] for row in rows)
    labels = [row["label"] for row in rows]

    valid_labels = [label for label in range(10) for _ in range(4)]

    if rows != panel["rows"] or len(set(ids)) != 40 or labels != valid_labels:
        raise ValueError("registered row ID/order/label/feature SHA mismatch")

    return ids, labels


def load_panel(
    root: Path, grid: dict, dataset: str, *, with_train: bool
) -> DatasetBatch:
    """Load the fixed calibration panel and optionally its separate training split."""
    if dataset not in ("digits", "fashion_mnist"):
        raise ValueError("unknown calibration dataset")

    panel = grid["panels"][f"{dataset}/test"]
    rows, x = _panel_features(root, panel, dataset)
    ids, labels = _validate_panel(rows, x, panel)

    if with_train:
        fixed = load_registered(dataset, root / "inputs", root / "baseline/configs")

        if set(fixed.probe_ids).intersection(ids):
            raise ValueError("reused diagnostic test rows")

        train_x, train_y = fixed.train_x, fixed.train_y

    else:
        train_x = torch.empty((0, 64), dtype=torch.float64, device="cpu")
        train_y = torch.empty(0, dtype=torch.long, device="cpu")

    y = torch.tensor(labels, dtype=torch.long, device="cpu")
    return DatasetBatch(train_x, train_y, x, y, ids)
