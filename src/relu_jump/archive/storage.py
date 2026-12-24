"""Store signed mixed blocks and identify both file bytes and tensor values.

Each layer uses row-major parameter order with the bias last in each row. U
indexes rows and V indexes columns. Subtract the inactive block from the active
block to obtain delta_h (M) and delta_g (M_G). Their difference is residual (E).
"""

import hashlib
import struct
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from relu_jump.archive.files import digest, encode
from relu_jump.archive.files import file_sha as file_sha
from relu_jump.hessian.analytic import Prediction
from relu_jump.hessian.reference import BoundaryBlocks

# Canonical semantic order, independent of Python dict order and torch.save layout.
FIELDS: tuple[str, ...] = ("h_active", "h_inactive", "g_active", "g_inactive")
FIELDS += ("delta_h", "delta_g", "residual")
FIELDS += ("predicted_alpha", "predicted_residual", "predicted_h_bw", "predicted_g_bw")


def _tensor_description(value: Tensor | None, name: str) -> dict[str, Any]:
    """Record the shape and digest of a CPU FP64 tensor.

    Hash the row-major values in little-endian chunks, preserving signed zero.
    """
    if type(value) is not Tensor or value.device.type != "cpu":
        raise ValueError(f"signed block dtype/device mismatch: {name}")
    if value.dtype != torch.float64 or value.layout != torch.strided:
        raise ValueError(f"signed block dtype/device mismatch: {name}")

    h = hashlib.sha256()
    for chunk in value.detach().reshape(-1).split(8192):
        h.update(struct.pack(f"<{chunk.numel()}d", *chunk.tolist()))
    return {"dtype": "<f8", "shape": list(value.shape), "sha256": h.hexdigest()}


def _describe(blocks: dict[str, Tensor | None]) -> dict[str, Any]:
    """Describe every signed block in fixed field order, allowing absent predictions."""
    if type(blocks) is not dict or set(blocks) != set(FIELDS):
        raise ValueError("signed block field mismatch")
    fields: dict[str, dict[str, Any] | None] = {}

    for name in FIELDS:
        value = blocks[name]
        if value is None and name.startswith("predicted_"):
            fields[name] = None
            continue

        fields[name] = _tensor_description(value, name)
    return {
        "fields": fields,
        "content_sha256": digest(encode([[k, fields[k]] for k in FIELDS])),
    }


def write_blocks(
    root: Path, key: str, b: BoundaryBlocks, p: Prediction | None
) -> dict[str, Any]:
    """Save measured blocks and optional predictions under a new event key.

    Measured blocks are CPU FP64 tensors. Missing predictions use None. Return
    the path relative to the run, the file digest and the tensor descriptions.
    """

    blocks: dict[str, Tensor | None] = dict(
        h_active=b.active.h_uv, h_inactive=b.inactive.h_uv
    )

    blocks.update(g_active=b.active.g_uv, g_inactive=b.inactive.g_uv)
    blocks.update(delta_h=b.delta_h, delta_g=b.delta_g, residual=b.residual)

    blocks.update(
        predicted_alpha=None if p is None else p.alpha,
        predicted_residual=None if p is None else p.residual,
    )

    blocks.update(
        predicted_h_bw=None if p is None else p.delta_h_bw,
        predicted_g_bw=None if p is None else p.delta_g_bw,
    )

    description = _describe(blocks)
    rel = f"blocks/{key}.pt"

    path = root / rel
    with path.open("xb") as stream:
        torch.save(blocks, stream)
    return {"path": rel, "file_sha256": file_sha(path), **description}


def verify_blocks(root: Path, key: str, manifest: dict[str, Any]) -> None:
    """Authenticate the file before loading and compare its actual signed tensors."""
    rel = f"blocks/{key}.pt"
    path = root / rel  # Derived from the freshly computed EventID.key.
    if path.is_symlink() or not path.is_file() or manifest["path"] != rel:
        raise ValueError(f"replay block path mismatch: {key}")

    if file_sha(path) != manifest["file_sha256"]:
        raise ValueError(f"replay block file digest mismatch: {key}")
    contents = torch.load(path, weights_only=True, map_location="cpu")
    description = _describe(contents)

    expected = {"path": rel, "file_sha256": manifest["file_sha256"], **description}
    if encode(manifest) != encode(expected):
        raise ValueError(f"replay signed tensor content mismatch: {key}")
