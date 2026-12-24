"""Differentiate a single switch using one input direction per first-layer unit.

prepare locates the common point from the segment endpoints. direct returns
an FP64 candidate; meter.measure checks it against cross-entropy enclosures.
"""

import math
import warnings
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from relu_jump.events.algebraic import Scalar, _Surd, coefficient, compare, root_value
from relu_jump.events.detection import scan_segment
from relu_jump.events.schema import EventRecord, rational_sqrt

# isort: split

from relu_jump.hessian import geometry
from relu_jump.hessian.numeric import NumericalUnresolved, affine_value, finite
from relu_jump.hessian.reference import parameter_cross_hessian

type ExactRows = tuple[tuple[Scalar, ...], ...]
_ZERO = Fraction(0)


def _input(value: Tensor, ndim: int, name: str) -> None:
    """Require a nonempty dense CPU tensor of finite doubles and the given rank."""
    error = f"expected nonempty finite dense rank-{ndim} CPU FP64 {name}"
    if not isinstance(value, Tensor) or value.layout != torch.strided:
        raise ValueError(error)

    if value.is_nested:
        raise ValueError(error)
    if value.device.type != "cpu" or value.dtype != torch.float64 or value.ndim != ndim:
        raise ValueError(error)

    if not value.numel() or not torch.isfinite(value).all():
        raise ValueError(error)


def _index(i: int, size: int, name: str) -> None:
    """Reject negative indices, booleans and indices beyond the layer width."""
    if type(i) is not int or not 0 <= i < size:
        raise ValueError(f"{name} must be an integer in [0, {size})")


@dataclass(frozen=True, slots=True)
class Point:
    """Local geometry, before any FP64 coefficient conversion. Treat ``x`` as read-only.

    Use ``prepare`` to bind these coefficients to endpoint data and a detector record.
    The arrays x, h, w and a omit bias coordinates. The common output z already
    includes all biases and any direct input-to-output connection.
    """

    x: Tensor
    h_exact: tuple[Scalar, ...]
    w_exact: ExactRows
    a_exact: ExactRows
    z_exact: tuple[Scalar, ...]

    u_mask: tuple[bool, ...]
    v_mask: tuple[bool, ...]
    j: int
    label: int

    def __post_init__(self) -> None:
        """Validate the exact geometry and isolate the input from later mutations."""
        _input(self.x, 1, "x")
        _immutable(self)
        m, n, q = _dimensions(self)
        _index(self.j, n, "switch index")

        _index(self.label, q, "label")
        if self.v_mask[self.j]:
            raise ValueError("the boundary switching V mask must be false")
        _root_field(self)

        for h, on in zip(self.h_exact, self.u_mask, strict=True):
            if compare(h, _ZERO) != int(on):
                raise ValueError(
                    "exact post-ReLU hidden activation disagrees with mask"
                )

        object.__setattr__(self, "x", self.x.detach().clone())


def _immutable(point: Point) -> None:
    """Require tuples throughout the coefficient arrays and activation masks."""
    sequences = point.h_exact, point.w_exact, point.a_exact, point.z_exact
    immutable = all(
        isinstance(s, tuple) for s in (*sequences, point.u_mask, point.v_mask)
    )

    if immutable:
        immutable = all(
            isinstance(row, tuple) for row in chain(point.w_exact, point.a_exact)
        )

    if not immutable:
        raise ValueError("expected immutable tuples of exact coefficients and masks")


def _dimensions(point: Point) -> tuple[int, int, int]:
    """Validate layer shapes and masks and return both widths and class count."""
    m, n, q = len(point.h_exact), len(point.w_exact), len(point.z_exact)
    error = "inconsistent local coefficient or mask dimensions"
    if not (m and n and q) or len(point.a_exact) != q:
        raise ValueError(error)

    if any(len(row) != m for row in point.w_exact):
        raise ValueError(error)
    if any(len(row) != n for row in point.a_exact):
        raise ValueError(error)

    if len(point.u_mask) != m or len(point.v_mask) != n:
        raise ValueError(error)
    if any(type(b) is not bool for b in chain(point.u_mask, point.v_mask)):
        raise ValueError(error)

    return m, n, q


def _root_field(point: Point) -> None:
    """Ensure all irrational coefficients belong to one real quadratic field."""
    radical: Fraction | None = None
    values = chain(point.h_exact, point.z_exact, *point.w_exact, *point.a_exact)

    for value in values:
        if isinstance(value, Fraction):
            continue

        _quadratic(value)
        if radical is None:
            radical = value.d
            if radical <= 0 or rational_sqrt(radical) is not None:
                raise ValueError("invalid quadratic radical")

        elif value.d != radical:
            raise ValueError("mixed root fields in Point")


def _quadratic(value: Scalar) -> None:
    """Reject malformed surds and rational values stored as surds."""
    message = "expected exact rational/quadratic coefficients"
    if not isinstance(value, _Surd):
        raise ValueError(message)

    rational = isinstance(value.a, Fraction) and isinstance(value.b, Fraction)
    valid = rational and value.b != 0 and isinstance(value.d, Fraction)
    if not valid:
        raise ValueError(message)


def prepare(
    x: Tensor, u0: Tensor, v0: Tensor, a0: Tensor,
    u1: Tensor, v1: Tensor, a1: Tensor, record: EventRecord,
    label: int, *, skip0: Tensor | None = None, skip1: Tensor | None = None,
) -> Point:  # fmt: skip
    """Reconstruct a regular crossing and evaluate the network exactly in Q(t*).

    The record covers x, U and V. The caller verifies the readout, target and
    optional bias-free skip weights of shape [classes, input]. Interpolate the
    readout and skip along the segment, then hold them fixed for differentiation.
    """

    _input(x, 1, "x")
    _layer_inputs((u0, u1, v0, v1, a0, a1))
    if not isinstance(record, EventRecord):
        raise ValueError("expected a detector EventRecord")

    if a0.shape != a1.shape or a0.size(1) != v0.size(0) + 1:
        raise ValueError("expected matching augmented head endpoints")
    _index(label, a0.size(0), "label")
    if (skip0 is None) != (skip1 is None):
        raise ValueError("provide both skip endpoints or neither")

    _skip_inputs((skip0, skip1), (a0.size(0), x.numel()))

    args = (x, u0, v0, u1, v1)
    _replay(record, args)
    j = record.event_id.neuron

    t = root_value(record.exact_time)
    xx: list[Scalar] = [Fraction(s) for s in x.tolist()]
    u, v, a = (geometry.at(lo, hi, t) for lo, hi in ((u0, u1), (v0, v1), (a0, a1)))
    first = geometry.affine(u, xx)
    h = geometry.relu(first)

    second = geometry.affine(v, h)
    su, sv = geometry.signs(first), geometry.signs(second)
    b = record.branches
    if not geometry.matches_masks(su, sv, b, j):
        raise ValueError("exact common point disagrees with single-switch geometry")

    z = geometry.affine(a, geometry.relu(second))
    if skip0 is not None and skip1 is not None:
        r_aug = [row + [_ZERO] for row in geometry.at(skip0, skip1, t)]
        z = [s + rx for s, rx in zip(z, geometry.affine(r_aug, xx), strict=True)]
    w_exact = tuple(tuple(row[:-1]) for row in v)

    a_exact = tuple(tuple(row[:-1]) for row in a)
    masks = b.u_mask, tuple(s > 0 for s in sv)
    return Point(x, tuple(h), w_exact, a_exact, tuple(z), *masks, j, label)


def _layer_inputs(layers: tuple[Tensor, ...]) -> None:
    """Check both parameter matrices for each of the three affine layers."""
    names = "U0", "U1", "V0", "V1", "augmented head A0", "augmented head A1"
    for name, layer in zip(names, layers, strict=True):
        _input(layer, 2, name)


def _skip_inputs(skips: tuple[Tensor | None, ...], shape: tuple[int, int]) -> None:
    """Require a bias-free input-to-class matrix at each supplied endpoint."""
    for skip in skips:
        if skip is not None:
            _input(skip, 2, "linear skip")

            if skip.shape != shape:
                raise ValueError(
                    "expected [classes, input] skip endpoints without bias"
                )


def _replay(record: EventRecord, args: tuple[Tensor, ...]) -> None:
    """Recompute the root and adjacent activation masks before interpolation."""
    record.verify_arrays(*args)
    scan = scan_segment(*args, tolerances=record.search)
    same = scan.status == "eligible" and scan.coordinates == record.coordinates
    same = same and scan.branches == record.branches and len(scan.roots) == 1

    if same:
        root = scan.roots[0]

        same = (
            root.neuron == record.event_id.neuron
            and root.exact_time == record.exact_time
        )

    if not same:
        raise ValueError("segment replay disagrees with exact root or branch evidence")


def _scale(x: Tensor) -> float:
    """Compute the augmented input length without squaring large entries first."""
    radius = math.hypot(1.0, *x.tolist())
    if not math.isfinite(radius):
        raise NumericalUnresolved("nonfinite FP64 augmented input norm")
    return radius


class UncheckedFP64Warning(RuntimeWarning):
    """The raw FP64 blocks await comparison with the cross-entropy intervals."""


def _direct_sides(point: Point) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return the mixed Hessian and Gauss–Newton blocks for each reduced branch."""
    if torch.is_inference_mode_enabled():
        raise ValueError("differentiation is unavailable in inference mode")
    x = point.x
    rho = _scale(x)

    h = x.new_tensor([coefficient(s, "hidden activation") for s in point.h_exact])
    w = x.new_tensor(
        [[coefficient(s, "V weights") for s in row] for row in point.w_exact]
    )

    a = x.new_tensor(
        [[coefficient(s, "head weights") for s in row] for row in point.a_exact]
    )

    z = finite(
        x.new_tensor([coefficient(s, "common logits") for s in point.z_exact]),
        "common logits",
    )
    target = torch.tensor([point.label], dtype=torch.long, device=x.device)

    mu = torch.tensor(point.u_mask, dtype=torch.bool, device=x.device)
    u0 = x.new_zeros((h.numel(), 1))
    v0 = x.new_zeros((w.size(0), h.numel() + 1))

    def loss(logits: Tensor) -> Tensor:
        """Evaluate cross-entropy for the class attached to this event."""
        return cross_entropy(logits.unsqueeze(0), target)

    finite(loss(z), "common CE loss")
    k = finite(torch.autograd.functional.hessian(loss, z), "loss logit Hessian")

    def side(on: bool) -> tuple[Tensor, Tensor]:
        """Differentiate this continuation in reduced U and full V coordinates."""
        mv = torch.tensor(point.v_mask, dtype=torch.bool, device=x.device)
        mv[point.j] = on

        def logits(xi: Tensor, dv: Tensor) -> Tensor:
            """Retain the product of the two layer offsets in the class scores."""
            dh = mu * (xi[:, 0] * rho)
            ds = w @ dh + affine_value(dv, h) + dv[:, :-1] @ dh
            return z + a @ (mv * ds)

        origin = finite(logits(u0, v0), "branch logits")
        if not torch.equal(origin, z):
            raise NumericalUnresolved("local graph does not preserve common logits")
        # Swapping arguments needs m backward passes; transpose the result
        # back to [xi, V]. G is a separate logit-Jacobian/curvature calculation.
        hb = parameter_cross_hessian(lambda dv, xi: loss(logits(xi, dv)), v0, u0)
        ju, jv = torch.func.jacrev(logits, argnums=(0, 1))(u0, v0)

        finite(ju, "compact U logit Jacobian")
        finite(jv, "V logit Jacobian")
        gb = finite(ju.flatten(1).T @ k @ jv.flatten(1), "compact mixed G")
        return hb.T.contiguous().detach(), gb.detach()

    with torch.enable_grad():
        hp, gp = side(True)
        hm, gm = side(False)
    return hp, gp, hm, gm


def direct(point: Point) -> dict[str, Tensor]:
    """Return seven reduced FP64 blocks before checking their accuracy.

    Each row of dU acts through its projection onto [x;1] / ||[x;1]||. Here xi_i
    is that first-layer coordinate. The article uses ξ for the second-layer step,
    whose coordinates are retained in full.

    The omitted first-layer directions leave the network output fixed for this
    input. The retained directions are orthonormal, so the reduction preserves
    the Frobenius norm and nonzero singular values.
    """
    hp, gp, hm, gm = _direct_sides(point)
    dh, dg = finite(hp - hm, "delta H"), finite(gp - gm, "delta G")

    result = dict(h_active=hp, g_active=gp, h_inactive=hm, g_inactive=gm)
    result.update(delta_h=dh, delta_g=dg, residual=finite(dh - dg, "residual"))

    message = "unchecked FP64 direct AD; finite signed blocks can be inaccurate. "
    message += "Use meter.measure for the CE precision check."
    warnings.warn(message, UncheckedFP64Warning, stacklevel=2)

    return result


def lift(matrix: Tensor, x: Tensor) -> Tensor:
    """Restore the full U axis by multiplying each reduced row by X / ||X||.

    Since the last entry of X is one, dividing each reduced row by ||X||
    alone gives the submatrix for first-layer biases.
    """
    _input(x, 1, "x")
    _input(matrix, 2, "compact matrix")
    radius = _scale(x)
    xb = torch.cat((x, x.new_ones(1)))

    direction = xb / radius
    full = matrix[:, None, :] * direction[None, :, None]
    # Multiplying by xb[i] before division preserves contributions that would
    # underflow in the unit vector. Here |xb[i]| < tiny * radius <= 4, so scaling
    # both factors by 1/4 keeps the product in range when |xb[i]| exceeds one.
    tiny = (xb != 0) & (direction.abs() < torch.finfo(x.dtype).tiny)
    for i in tiny.nonzero().flatten().tolist():
        xi = xb[i].item()

        factor = 0.25 if abs(xi) > 1 else 1.0
        full[:, i] = (matrix * (xi * factor)) / (radius * factor)
    return finite(full.flatten(0, 1), "lifted mixed block")
