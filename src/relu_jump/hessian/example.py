"""Compute dense cross-entropy blocks at a supplied ReLU boundary point.

The measure command returns M, M_G and E in physical parameter coordinates
together with the relative error eta.
"""

import torch

from . import metrics
from .numeric import NumericalUnresolved
from .reference import boundary_blocks


def measure(data: dict) -> dict:
    """Compute the three complete mixed blocks for one labelled JSON example.

    The input x excludes the constant coordinate. U, V and readout each
    include a final bias column. Both neuron and label are zero-based.
    """
    keys = {"x", "U", "V", "readout", "neuron", "label"}
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError("Expected x, U, V, readout, neuron and label")
    x, u, v, head = _arrays(data)

    j, label = _indices(data, v, head)
    if max(u.numel(), v.numel(), head.numel()) > 1024:
        raise ValueError("The dense example is limited to 1024 parameters per matrix")

    def loss(z):
        """Compute cross-entropy from class scores for the requested label."""
        return torch.logsumexp(z, dim=0) - z[label]

    blocks = boundary_blocks(x, u, v, head, loss, j)
    return _result(blocks)


def _arrays(data: dict) -> tuple[torch.Tensor, ...]:
    """Parse the input and three affine matrices, each with a bias column."""
    try:
        keys = "x", "U", "V", "readout"

        x, u, v, head = (
            torch.tensor(data[k], dtype=torch.float64, device="cpu") for k in keys
        )
    except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Expected rectangular arrays of numbers") from exc

    if x.ndim != 1 or any(a.ndim != 2 for a in (u, v, head)) or head.size(0) < 2:
        raise ValueError(
            "Expected an input vector, two matrices and at least two classes"
        )

    widths = u.size(1), v.size(1), head.size(1)
    expected = x.numel() + 1, u.size(0) + 1, v.size(0) + 1
    if widths != expected:
        raise ValueError("Each matrix must include its last column of biases")

    return x, u, v, head


def _indices(data: dict, v: torch.Tensor, head: torch.Tensor) -> tuple[int, int]:
    """Check zero-based indices against the second layer and output widths."""
    j, label = data["neuron"], data["label"]

    valid = type(j) is int and 0 <= j < len(v)
    valid = valid and type(label) is int and 0 <= label < len(head)
    if not valid:
        raise ValueError("Invalid neuron or class index")

    return j, label


def _result(blocks) -> dict:
    """Serialize the three signed blocks and use null for a zero denominator."""
    # Scale before squaring: a nonzero block can have a norm squared below FP64 range.
    norm = metrics._norm(blocks.delta_h)
    error = metrics._norm(blocks.residual)
    eta = metrics._finite(error / norm) if norm else None

    if error and eta == 0:
        raise NumericalUnresolved("nonzero ratio below binary64 range")

    result = {"M": blocks.delta_h.tolist(), "M_G": blocks.delta_g.tolist()}
    result.update(E=blocks.residual.tolist(), eta=eta)
    return result
