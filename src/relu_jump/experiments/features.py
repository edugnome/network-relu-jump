"""Deterministic FP64 features and their ordered-row fingerprints.

IDX pixels are scaled before adaptive averaging. The overlapping 28-to-8 bins
and row-major flattening define the 64 coordinates used by every experiment.
"""

import struct

import torch
from torch import Tensor
from torch.nn import functional as F

from relu_jump.archive.identity import digest


def digits_features(values: Tensor) -> Tensor:
    """Keep the original pixel order and map the integer range 0..16 to 0..1."""

    return values.to(torch.float64).div(16)


def idx_features(images: Tensor) -> Tensor:
    """Scale each pixel in FP64 before averaging the adaptive spatial bins."""

    if images.dtype != torch.uint8 or images.device.type != "cpu":
        raise ValueError("expected uint8 CPU (rows, 28, 28)")
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("expected uint8 CPU (rows, 28, 28)")

    scaled = images[:, None].to(torch.float64) / 255
    return F.adaptive_avg_pool2d(scaled, (8, 8)).flatten(1)


def bind_rows(rows: list[dict], values: Tensor) -> None:
    """Bind each selected source row to its little-endian FP64 feature bytes."""

    for row, vector in zip(rows, values.tolist(), strict=True):
        row["x_sha256"] = digest(struct.pack("<64d", *vector))
