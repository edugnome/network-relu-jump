"""Dyadic boundary fixtures with independently specified layer parameters."""

from collections.abc import Sequence

import torch
from torch import Tensor


def fp(values: Sequence[float | Sequence[float]]) -> Tensor:
    """Build a CPU float64 tensor from scalar or row data."""
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def ce(logits: Tensor) -> Tensor:
    """Evaluate cross-entropy for class one from a single logit vector."""
    return logits.logsumexp(dim=0) - logits[1]


def rectangular_case() -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    """Dyadic boundary with rectangular bias-last matrices."""
    x = fp([1, -0.5])

    u_rows = [[0.5, -1, 0.5], [-0.25, 1, -0.25], [0.25, 0.5, 0.75]]
    u_rows.extend([[1, -0.5, -0.25], [-0.5, 1, 2]])
    u = fp(u_rows)

    v_rows = [
        [1, -1, 0.25, -0.5, 0.5, 0.25],
        [-0.5, 0.25, 0.5, 1, -0.75, 0.125],
        [-0.5, 0, 0.5, -1, 0.5, -0.25],
    ]

    v = fp(v_rows)
    a = fp([[1, -0.5, 0.25, 0.5], [0.25, 0.75, 0.5, -0.25], [-0.5, 0.25, 1, 0]])
    return x, u, v, a, 1


def check_signed(actual: Tensor, reference: Tensor) -> None:
    """Require matching axes and a signed Frobenius error within mixed tolerance."""
    assert actual.shape == reference.shape
    err = torch.linalg.vector_norm(actual - reference).item()
    scale = torch.linalg.vector_norm(reference).item()
    assert err <= 1e-9 + 1e-7 * scale, (err, scale)
