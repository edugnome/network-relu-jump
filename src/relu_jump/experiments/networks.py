"""Load spectral panels and train the paired architectures on their fixed rows.

The 3x3 grid binds source bytes, ranked row IDs and FP64 feature fingerprints.
Its 40-example test panel per dataset is shared across architectures and seeds;
digits and Fashion-MNIST exclude the diagnostic probes before row ranking.
Architecture C adds an independent bias-free input-to-output link to B.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from relu_jump.archive.identity import digest, encode
from relu_jump.experiments import datasets, features, training
from relu_jump.experiments import grid as registered
from relu_jump.experiments.datasets import DatasetBatch, one_cpu_thread

_GRID_SHA = "67b1119e7035904abf92bd9ffbfd0f975842d74ec24bd6534525c8d957c192bb"
StateObserver = Callable[[int, Tensor, Tensor, Tensor, Tensor | None, dict], None]


def _kmnist_train_file(inputs: Path, src: dict, *, images: bool) -> Tensor:
    """Load the complete KMNIST training split for either images or labels."""
    # Registered headers determine the shape before the stream is decoded.
    name = f"train-{'images-idx3' if images else 'labels-idx1'}-ubyte.gz"
    n = 60_000
    packed, raw = src[name]

    spec: dict[str, Any] = {"path": f"kmnist/{name}"}
    spec.update(idx_header=[2051, n, 28, 28] if images else [2049, n])
    spec.update(payload_bytes=n * (784 if images else 1))
    spec.update(packed_sha256=packed, raw_sha256=raw)

    return datasets._idx(inputs, spec, n)


def _private_inputs(root: Path, panel: dict, dataset: str, with_train: bool):
    """Reject linked or missing input files required by the requested panel mode."""
    configs = root / "baseline/configs"
    folder = root / "inputs" / panel["input_directory"]
    src = panel["source_sha256"]
    paths = [configs / k if k.endswith(".json") else folder / k for k in src]

    if with_train and dataset != "kmnist":
        paths.append(configs / "protocol-inputs.json")

    for path in paths:
        if not path.is_file() or path.resolve() != path or path.stat().st_nlink != 1:
            raise ValueError(f"expected private, regular input copy: {path}")


def _test_panel(root: Path, panel: dict, dataset: str):
    """Rebuild 40 ranked test rows and bind their order, labels, and FP64 features."""
    folder = root / "inputs" / panel["input_directory"]
    src, salt = panel["source_sha256"], panel["rank_salt"]

    if dataset == "digits":
        split = root / "baseline/configs/digits-split.json"
        rows, x = registered._digits_panel(folder, split, src, salt)

    else:
        # Both IDX splits are authenticated; only test rows are ranked.
        rows, x = registered._idx_panel(dataset, folder, src, salt)

    if x.shape != (40, 64) or x.dtype != torch.float64 or x.device.type != "cpu":
        raise ValueError("invalid test panel features")

    features.bind_rows(rows, x)

    if rows != panel["rows"]:
        raise ValueError("test panel row ID/order/label/feature SHA mismatch")

    ids = tuple(row["row"] for row in rows)
    y = torch.tensor([row["label"] for row in rows], dtype=torch.long, device="cpu")
    return x, y, ids


def _training_rows(root: Path, panel: dict, dataset: str, ids: tuple):
    """Load the training split and check for overlap between test panels."""
    inputs, baseline = root / "inputs", root / "baseline"

    if dataset == "kmnist":
        src = panel["source_sha256"]
        x = _kmnist_train_file(inputs, src, images=True)
        return x, _kmnist_train_file(inputs, src, images=False)

    fixed = datasets.load_registered(dataset, inputs, baseline / "configs")

    if set(ids).intersection(fixed.probe_ids):
        raise ValueError("reused diagnostic probe rows")

    return fixed.train_x, fixed.train_y


def load_panel(
    root: Path, grid: dict, dataset: str, *, with_train: bool
) -> DatasetBatch:
    """Verify ranked test rows and features against the frozen 3x3 grid."""

    if dataset not in ("digits", "fashion_mnist", "kmnist"):
        raise ValueError("unknown spectral dataset")

    if digest(encode(grid)) != _GRID_SHA:
        raise ValueError("wrong spectral preflight grid SHA-256")

    root = root.absolute()

    panel = grid["panels"][f"{dataset}/test"]
    _private_inputs(root, panel, dataset, with_train)
    with one_cpu_thread():
        x, y, ids = _test_panel(root, panel, dataset)

        if not with_train:
            train_x, train_y = x.new_empty((0, 64)), y.new_empty(0)

        else:
            train_x, train_y = _training_rows(root, panel, dataset, ids)
    return DatasetBatch(train_x, train_y, x, y, ids)


def run_train(
    data: DatasetBatch, *, architecture: str, widths: tuple[int, ...],
    seed: int, config: dict, on_state: StateObserver,
) -> dict[str, Any]:  # fmt: skip
    """Emit (step, U, V, head, R or None, replay) and the final training summary.

    Adam updates the bias-free shortcut R in network C alongside the main layers.
    The hidden layers determine the roots. At each root, R contributes to the
    class scores and stays fixed during differentiation with respect to U and V.
    """

    if (
        architecture not in registered._WIDTHS
        or widths != registered._WIDTHS[architecture]
    ):
        raise ValueError("wrong spectral architecture/widths")

    if architecture == "C":
        return training.fit(data, widths, seed, config, on_state, skip=True)

    def record(step, u, v, head, replay):
        """Adapt non-skip checkpoints to the common observer signature with R absent."""
        on_state(step, u, v, head, None, replay)

    return training.train_window(
        data, widths=widths, seed=seed, config=config, on_state=record
    )
