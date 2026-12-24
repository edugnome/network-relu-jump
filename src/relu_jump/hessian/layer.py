"""Hessian of the sum of layer outputs at fixed inputs.

Parameters are ordered by weight row, followed by all biases. The mixed loss
block uses a different order: each bias follows its neuron's weights.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Spectrum:
    """Eigenvalues, numerical rank and conditioning at one spectral cutoff."""

    status: str
    mathematical_status: str
    rank: int | None

    condition: float | None
    effective_condition: float | None
    participation_ratio: float | None
    eigenvalues: torch.Tensor | None

    atol: float
    rtol: float
    threshold: float | None


@dataclass(frozen=True)
class BlockMeasurement:
    """Output sum and derivatives, with optional dense second-order data."""

    value: torch.Tensor
    gradient: torch.Tensor

    hessian: torch.Tensor | None
    spectral: Spectrum


def _eigenvalues(matrix: torch.Tensor) -> torch.Tensor:
    """Check symmetry to rounding precision and diagonalize the symmetric part."""
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be nonempty and square")

    floating = matrix.dtype in (torch.float32, torch.float64)
    if not floating or not torch.isfinite(matrix).all():
        raise ValueError("matrix must contain finite float32 or float64 values")

    # Transposed entries can accumulate rounding errors in different orders.
    eps = torch.finfo(matrix.dtype).eps
    symmetry_atol = 16 * eps * matrix.abs().max().item()
    if not torch.allclose(matrix, matrix.T, atol=symmetry_atol, rtol=16 * eps):
        raise ValueError("matrix must be symmetric")
    return torch.linalg.eigvalsh((matrix + matrix.T) / 2)


def _participation(magnitudes: torch.Tensor) -> float | None:
    """Scale the full spectrum before squaring to avoid overflow."""
    peak = magnitudes.max().item()
    if peak == 0:
        return None

    normalized = magnitudes.to(torch.float64) / peak
    return (normalized.sum().square() / normalized.square().sum()).item()


def spectrum(
    matrix: torch.Tensor | None, *, atol: float = 1e-12, rtol: float = 1e-10
) -> Spectrum:
    """Count eigenvalue magnitudes above atol + rtol times the largest one.

    The effective condition uses only those eigenvalues. An exact zero is
    identified from the entries themselves, independently of numerical rank.
    """
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("spectral tolerances must be finite and nonnegative")

    if matrix is None:
        return Spectrum(
            "missing", "unknown", None, None, None, None, None, atol, rtol, None
        )

    eigenvalues = _eigenvalues(matrix)
    magnitudes = eigenvalues.abs()
    threshold = atol + rtol * magnitudes.max().item()
    active = magnitudes[magnitudes > threshold]
    rank = active.numel()

    is_zero = torch.count_nonzero(matrix).item() == 0
    status = "regular" if rank == matrix.shape[0] else "singular"
    effective = (active.max() / active.min()).item() if rank else None
    condition = effective if status == "regular" else None

    numerical = "zero" if is_zero else status
    exact = "zero" if is_zero else "unknown"
    participation = _participation(magnitudes)

    metrics = condition, effective, participation
    return Spectrum(
        numerical, exact, rank, *metrics, eigenvalues, atol, rtol, threshold
    )


def _validate(x, weight, bias, activation, negative_slope):
    """Require compatible inputs and exclude kinks of the chosen activation."""
    if activation not in {"linear", "tanh", "relu", "leaky_relu"}:
        raise ValueError("unsupported activation")
    if not math.isfinite(negative_slope) or negative_slope < 0:
        raise ValueError("negative_slope must be finite and nonnegative")

    if x.ndim != 2 or weight.ndim != 2 or bias.ndim != 1:
        raise ValueError("expected x[batch, in], weight[out, in], bias[out]")
    empty = min(*x.shape, weight.shape[0]) == 0
    if empty or weight.shape != (bias.shape[0], x.shape[1]):
        raise ValueError("incompatible or empty block shapes")

    valid = x.dtype in (torch.float32, torch.float64)
    matching = x.dtype == weight.dtype == bias.dtype
    same_device = x.device == weight.device == bias.device
    if not valid or not matching or not same_device:
        raise ValueError("expected float32 or float64 on the same device")

    if not all(bool(torch.isfinite(t).all()) for t in (x, weight, bias)):
        raise ValueError("inputs and parameters must be finite")

    kink = activation == "relu" or (activation == "leaky_relu" and negative_slope != 1)
    if kink and bool((F.linear(x, weight, bias) == 0).any()):
        raise ValueError("activation is nondifferentiable at zero preactivation")


def _apply(z, activation, negative_slope):
    """Apply the validated activation, passing linear outputs through unchanged."""
    if activation == "tanh":
        return torch.tanh(z)

    if activation == "relu":
        return F.relu(z)
    if activation == "leaky_relu":
        return F.leaky_relu(z, negative_slope)
    return z


def _budget(max_params):
    """Require an integer limit on the number of dense Hessian coordinates."""
    integer = isinstance(max_params, int) and not isinstance(max_params, bool)
    if not integer or max_params < 0:
        raise ValueError("max_params must be a nonnegative integer")


def measure_block(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, activation: str,
    *, max_params: int = 256, atol: float = 1e-12, rtol: float = 1e-10,
    negative_slope: float = 0.01,
) -> BlockMeasurement:  # fmt: skip
    """Above max_params compute only the value and gradient of the output sum."""

    _budget(max_params)
    _validate(x, weight, bias, activation, negative_slope)
    x = x.detach()
    nweight = weight.numel()
    theta = torch.cat((weight.detach().reshape(-1), bias.detach())).requires_grad_(True)

    def scalar(parameters):
        """Sum all batch and neuron outputs with biases after the flattened weights."""
        w = parameters[:nweight].reshape_as(weight)
        b = parameters[nweight:]
        return _apply(F.linear(x, w, b), activation, negative_slope).sum()

    value = scalar(theta)
    gradient = torch.autograd.grad(value, theta)[0].detach()
    hessian = None
    if theta.numel() <= max_params:
        hessian = torch.autograd.functional.hessian(scalar, theta).detach()

    return BlockMeasurement(
        value.detach(), gradient, hessian, spectrum(hessian, atol=atol, rtol=rtol)
    )


def analytic_hessian(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, activation: str,
    *, max_params: int = 256, negative_slope: float = 0.01,
) -> torch.Tensor:  # fmt: skip
    """Each neuron contributes a sum of input outer products weighted by curvature."""

    _budget(max_params)
    _validate(x, weight, bias, activation, negative_slope)
    nweight = weight.numel()
    nparams = nweight + bias.numel()

    if nparams > max_params:
        raise ValueError("dense analytic Hessian exceeds max_params")
    matrix = x.new_zeros((nparams, nparams))
    if activation != "tanh":
        return matrix

    x, weight, bias = x.detach(), weight.detach(), bias.detach()
    y = torch.tanh(F.linear(x, weight, bias))
    second = -2 * y * (1 - y.square())
    augmented = torch.cat((x, x.new_ones((x.shape[0], 1))), dim=1)

    for neuron in range(weight.shape[0]):
        start = neuron * weight.shape[1]
        row = torch.arange(start, start + weight.shape[1], device=x.device)
        indices = torch.cat((row, torch.tensor([nweight + neuron], device=x.device)))

        block = torch.einsum("n,ni,nj->ij", second[:, neuron], augmented, augmented)
        matrix[indices[:, None], indices[None, :]] = block
    return matrix
