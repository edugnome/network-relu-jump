"""Decide whether a binary64 measurement resolves the requested ReLU boundary.

Exact affine values determine signs and zeros. For derivatives we estimate
roundoff from absolute path sums before cancellation, given the loss gradient
and curvature returned by AD.
"""

from dataclasses import dataclass
from fractions import Fraction
from sys import float_info

import torch
from torch import Tensor

_VALUE_RTOL = Fraction(32 * float_info.epsilon)
ENTRY_LIMIT = Fraction(1, 10**11)


class NumericalUnresolved(FloatingPointError):
    """A selected event whose measurement exceeds the available precision."""

    status = "unresolved"
    budget: "BackwardBudget | None" = None


def finite(value: Tensor, name: str) -> Tensor:
    """Return the tensor or flag the named intermediate as numerically unresolved."""
    if not torch.isfinite(value).all():
        raise NumericalUnresolved(f"nonfinite {name}")
    return value


def fp64(value: Tensor, ndim: int, name: str) -> None:
    """Require a finite nonempty CPU double tensor with the specified rank."""
    if value.device.type != "cpu" or value.dtype != torch.float64 or value.ndim != ndim:
        raise ValueError(f"expected a {ndim}-dimensional float64 CPU tensor ({name})")
    if not value.numel():
        raise ValueError(f"expected a nonempty tensor ({name})")

    finite(value, name)


def affine_value(matrix: Tensor, x: Tensor) -> Tensor:
    """A final column beyond the input width supplies the bias."""
    n = x.numel()
    y = matrix[:, :n].contiguous() @ x.contiguous()
    return y + matrix[:, -1] if matrix.size(1) == n + 1 else y


def audit_affine(
    matrix: Tensor, exact_in: list[Fraction], measured: Tensor, name: str
) -> list[Fraction]:
    """Propagate the exact values of the stored dyadics through successive masks."""

    finite(measured, name)
    n = len(exact_in)
    out: list[Fraction] = []

    rows = zip(matrix.tolist(), measured.tolist(), strict=True)
    for i, (row, y) in enumerate(rows):
        bias = Fraction(row[-1]) if len(row) == n + 1 else Fraction(0)
        terms = zip(row[:n], exact_in, strict=True)
        exact = sum((Fraction(w) * xi for w, xi in terms), bias)

        # Scaling by the exact value also catches a rounded zero below the FP64 range.
        actual = Fraction(y)
        same_sign = (actual > 0) == (exact > 0) and (actual < 0) == (exact < 0)
        if not same_sign or abs(actual - exact) > abs(exact) * _VALUE_RTOL:
            message = f"{name}[{i}] disagrees with physical affine value"
            raise NumericalUnresolved(message)

        out.append(exact)
    return out


def checked_point(
    x: Tensor, u: Tensor, v: Tensor, readout: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return both preactivations and the output of the FP64 graph used by AD."""
    fp64(x, 1, "x")
    n = x.numel()

    for mat, name in ((u, "U"), (v, "V"), (readout, "readout")):
        fp64(mat, 2, name)
        if mat.size(1) not in (n, n + 1):
            raise ValueError("incompatible affine width (bias must be last)")
        n = mat.size(0)

    physical = [Fraction(y) for y in x.tolist()]
    first = affine_value(u, x)
    physical = audit_affine(u, physical, first, "U preactivation")

    second = affine_value(v, first.relu())
    physical = audit_affine(
        v, [max(y, Fraction(0)) for y in physical], second, "V preactivation"
    )

    logits = affine_value(readout, second.relu())
    audit_affine(readout, [max(y, Fraction(0)) for y in physical], logits, "logits")
    return first, second, logits


def check_switch(first: Tensor, second: Tensor, v: Tensor, j: int) -> None:
    """Require a regular crossing at j and strict signs at all other units."""
    if type(j) is not int or not 0 <= j < second.numel():
        raise ValueError("invalid switching index")

    # With no bias and every first unit off, the second layer is locally constant.
    singular = v.size(1) == first.numel() and (first < 0).all()
    if (first == 0).any() or second[j] != 0 or (second == 0).sum() != 1 or singular:
        raise ValueError("expected a regular single-switch boundary at V[j]")


def checked_difference(
    left: Tensor, right: Tensor, name: str, *earlier_operands: Tensor
) -> Tensor:
    """Compare source spacing with the tolerance on each difference.

    A second subtraction can hide cancellation in the first. Include the
    original branch entries when checking the residual.
    """

    result = finite(left - right, name)
    scale = torch.maximum(left.abs(), right.abs())
    for operand in earlier_operands:
        scale = torch.maximum(scale, operand.abs())

    if (float_info.epsilon * scale > 1e-12 + 1e-10 * result.abs()).any():
        raise NumericalUnresolved(f"coarse FP64 operand spacing in {name}")
    return result


@dataclass(frozen=True)
class PathMaxima:
    """Input, activation, logit and weight scales along the live paths."""

    xmax: Fraction
    hmax: Fraction
    zscale: Fraction
    amax: Fraction
    wmax: Fraction


@dataclass(frozen=True)
class BackwardBudget:
    """Exact scales for a single entry of the mixed derivative on one branch."""

    live: tuple[int, ...]
    length: int
    paths: PathMaxima

    u: Fraction
    v: Fraction
    remainder: Fraction
    curvature: Fraction | None

    @property
    def gamma(self) -> Fraction:
        """Accumulation factor d u / (1 - d u) for unit roundoff u = 2⁻⁵³."""
        return Fraction(self.length, 2**53 - self.length)

    @property
    def terms(self) -> dict[str, Fraction]:
        """Collect the unsigned scales of the Jacobians and mixed contractions."""
        # A large common logit offset can degrade even a small loss derivative.
        # ZPA and ZUV allow for absolute errors in the gradient and curvature.
        mixed = self.remainder + (self.curvature or Fraction(0))
        scales = {"U": self.u, "V": self.v, "PC": mixed}

        scales["ZPA"] = self.paths.zscale * self.paths.xmax * self.paths.amax
        if self.curvature is not None:
            scales["ZUV"] = self.paths.zscale * self.u * self.v

        return scales

    @property
    def mass(self) -> Fraction:
        """Take the largest scale before cancellation on this branch."""
        return max(self.terms.values())

    @property
    def ratio(self) -> Fraction:
        """The per-entry check accepts ratios up to and including one."""
        return self.gamma * self.mass / ENTRY_LIMIT


def _check_domain(factors: tuple[Tensor, ...], a: Tensor) -> None:
    """Enforce the size and exponent limits of the pathwise error model."""
    if any(t.detach().abs().max().item() > 2.0**128 for t in factors):
        raise NumericalUnresolved("backward contraction outside exponent domain")
    if max(a.shape) > 2**20:
        raise NumericalUnresolved("backward contraction outside dimension domain")


def _mixed_scale(grad: Tensor, readout: list[list[Fraction]]) -> Fraction:
    """Largest unsigned gradient contraction over active second-layer units."""
    p = [Fraction(abs(y)) for y in grad.tolist()]
    columns = zip(*readout, strict=True)

    return max(
        sum((x * y for x, y in zip(p, col, strict=True)), Fraction(0))
        for col in columns
    )


def _curvature_scale(
    curvature: Tensor, ju: list[Fraction], jv: list[Fraction]
) -> Fraction:
    """Bound one Gauss–Newton entry using absolute Jacobian and curvature scales."""
    # The larger of K[c,d] and K[d,c] in magnitude covers both derivative orders.
    matrix = curvature.tolist()
    total = Fraction(0)

    for c, row in enumerate(matrix):
        for d, value in enumerate(row):
            entry = Fraction(max(abs(value), abs(matrix[d][c])))
            total += ju[c] * entry * jv[d]

    return total


@dataclass(frozen=True)
class BackwardBranch:
    """Estimate reverse contraction scales for a fixed second-layer mask."""

    x: Tensor
    h: Tensor
    v: Tensor
    readout: Tensor
    active: Tensor

    def _weight_maxima(self, live: tuple[int, ...], w: Tensor) -> list[Fraction]:
        """Find the strongest active input connection to each live second-layer unit."""
        indices = [i for i, val in enumerate(self.h.tolist()) if val > 0]
        weights = w.tolist()

        return [
            Fraction(max((abs(weights[k][i]) for i in indices), default=0))
            for k in live
        ]

    def check(
        self, logits: Tensor, grad: Tensor, curvature: Tensor | None
    ) -> BackwardBudget | None:
        """Return the roundoff estimate, or None for a branch with no live paths.

        A refusal carries the same scales on the exception. The gradient-only
        predictor omits the curvature contraction and its sensitivity term.
        """

        a = self.readout[:, : self.v.size(0)]
        w = self.v[:, : self.h.numel()]
        factors = (self.x, self.h, w, a, grad)
        _check_domain(factors if curvature is None else (*factors, curvature), a)

        live = tuple(k for k, gate in enumerate(self.active.tolist()) if gate)
        if not live:
            return None

        # Unit coordinates cover biases. Per-output maxima bound a Jacobian
        # entry without forming the full parameter-pair array.
        xmax = max(Fraction(1), Fraction(self.x.abs().max().item()))
        hmax = max(Fraction(1), Fraction(self.h.max().item()))
        zscale = max(Fraction(1), Fraction(logits.abs().max().item()))
        weights = self._weight_maxima(live, w)
        rows = [[Fraction(abs(row[k])) for k in live] for row in a.tolist()]

        ju = [
            xmax * sum((x * y for x, y in zip(row, weights, strict=True)), Fraction(0))
            for row in rows
        ]
        jv = [hmax * max(row) for row in rows]

        remainder = xmax * _mixed_scale(grad, rows)
        g = None if curvature is None else _curvature_scale(curvature, ju, jv)
        paths = PathMaxima(xmax, hmax, zscale, max(map(max, rows)), max(weights))

        # The length estimate allows 32 eps for forward values and accounts for
        # reductions over live paths and both output axes.
        length = 64 + 4 * (len(live) + 2 * len(rows))
        budget = BackwardBudget(live, length, paths, max(ju), max(jv), remainder, g)

        if budget.ratio > 1:
            message = "backward contraction spacing exceeds absolute path budget"
            exc = NumericalUnresolved(message)
            exc.budget = budget
            raise exc

        return budget
