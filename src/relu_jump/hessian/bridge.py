"""Differentiate two physical-offset branches at one exact event root.

Only base forward values and linear coefficients are rounded from Q(t*).
The readout is fixed while U and V vary independently. The roundoff estimate
uses the loss derivatives at the common rounded output.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction as F
from typing import Any

import torch
from torch import Tensor

from relu_jump.events import algebraic, schema
from relu_jump.events.detection import scan_segment
from relu_jump.hessian import geometry, numeric
from relu_jump.hessian.analytic import Prediction, _predict_local
from relu_jump.hessian.reference import BoundaryBlocks, SideBlocks, _differentiate

type Rows = geometry.Rows
_ZERO = F(0)
_EXP_LIMIT = F(2**128)


def _bounded(v: algebraic.Scalar, name: str) -> algebraic.Scalar:
    """Enforce the exponent range assumed by the roundoff estimate."""
    if algebraic.compare(v, _EXP_LIMIT) > 0 or algebraic.compare(v, -_EXP_LIMIT) < 0:
        raise numeric.NumericalUnresolved(
            f"{name} outside backward contraction exponent domain"
        )

    return v


def _weights(rows: Rows, name: str, like: Tensor) -> Tensor:
    """Convert only the linear part of each affine row to bounded FP64 values."""
    coefficients = [
        [algebraic.coefficient(_bounded(w, name), name) for w in row[:-1]]
        for row in rows
    ]

    return like.new_tensor(coefficients)


def _represented(rows: Rows, like: Tensor) -> Tensor | None:
    """Return a tensor only if every parameter survives an exact FP64 round trip."""
    # Interior interpolation stays within the finite endpoint range.
    values: list[list[float]] = []
    for row in rows:
        packed = []

        for v in row:
            if not isinstance(v, F):
                return None
            y = float(v)

            if F(y) != v:
                return None
            packed.append(y)

        values.append(packed)
    return like.new_tensor(values)


@dataclass(frozen=True)
class EventMeasurement:
    """Direct blocks and their analytical prediction at the same recorded root."""

    reference: BoundaryBlocks
    prediction: Prediction
    diagnostics: dict[str, Any]


class PredictionUnresolved(numeric.NumericalUnresolved):
    """The prediction failed after both direct reference sides were admitted."""

    def __init__(
        self, reason: str, reference: BoundaryBlocks, diagnostics: dict[str, Any]
    ) -> None:
        """Preserve the direct result when only the analytical comparison fails."""
        super().__init__(reason)

        self.reference = reference
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class _LocalPoint:
    """Values and linear coefficients evaluated at the same physical root."""

    first: Tensor
    hidden: Tensor
    second: Tensor
    logits: Tensor

    weights: Tensor
    head: Tensor
    audited: bool


def _replay(record: schema.EventRecord, arrays: tuple[Tensor, ...]) -> None:
    """Recover the recorded switch and both masks from the original segment."""
    record.verify_arrays(*arrays)
    scan = scan_segment(*arrays, tolerances=record.search)
    j = record.event_id.neuron

    same_root = scan.status == "eligible" and scan.branches == record.branches
    if same_root:
        same_root = (
            scan.roots[0].neuron == j and scan.roots[0].exact_time == record.exact_time
        )

    if not same_root:
        raise ValueError("segment replay disagrees with exact root or branch evidence")


def _heads(a0: Tensor, a1: Tensor, v0: Tensor) -> None:
    """Require matching affine readouts with one column per unit plus a bias."""
    for endpoint in (a0, a1):
        if endpoint.layout != torch.strided:
            raise ValueError("expected dense strided affine head")
        numeric.fp64(endpoint, 2, "augmented head")

        if endpoint.size(1) != v0.size(0) + 1 or endpoint.shape != a0.shape:
            raise ValueError("expected matching dense augmented affine heads")


def _strict_values(x, t, rows):
    """Run an extra FP64 forward pass when the root and layers are representable."""
    if not isinstance(t, F):
        return None

    u, v, a = (_represented(layer, x) for layer in rows)
    if u is None or v is None or a is None:
        return None
    return numeric.checked_point(x, u, v, a)


def _check_derivative_inputs(
    strict: tuple[Tensor, Tensor, Tensor], h: Tensor, z: Tensor
) -> None:
    """Require identical activations and loss inputs in both forward evaluations."""
    # Even one ulp in logits can change the curvature of an arbitrary C² loss.
    same = torch.equal(strict[0].relu(), h) and torch.equal(strict[2], z)

    if not same:
        raise numeric.NumericalUnresolved(
            "forward and exact-root local derivative inputs differ"
        )


def prepare_point(x, left, right, record):
    """Prepare both branches, keeping the exact readout column for the alpha audit."""
    u0, v0, a0 = left
    u1, v1, a1 = right
    if torch.is_inference_mode_enabled():
        raise ValueError("differentiation is unavailable in inference mode")

    _replay(record, (x, u0, v0, u1, v1))
    _heads(a0, a1, v0)
    t = algebraic.root_value(record.exact_time)
    u, v, a = geometry.at(u0, u1, t), geometry.at(v0, v1, t), geometry.at(a0, a1, t)
    j = record.event_id.neuron

    first = geometry.affine(u, [F(value) for value in x.tolist()])
    h = geometry.relu(first)
    second = geometry.affine(v, h)
    logits = geometry.affine(a, geometry.relu(second))

    signs = geometry.signs(first), geometry.signs(second)
    if not geometry.matches_masks(*signs, record.branches, j):
        raise ValueError("exact common point disagrees with single-switch masks")

    strict = _strict_values(x, t, (u, v, a))
    for value in h:
        _bounded(value, "hidden activation")

    def rounded(values, name):
        """Round exact root values once, using the input tensor's dtype and device."""
        return x.new_tensor([algebraic.coefficient(v, name) for v in values])

    z1 = rounded(first, "U preactivation")
    hidden = z1.relu()
    z2 = rounded(second, "V preactivation")
    z = rounded(logits, "common logits")

    if strict is not None:
        _check_derivative_inputs(strict, hidden, z)
    w, head = _weights(v, "V weights", x), _weights(a, "head weights", x)
    local = _LocalPoint(z1, hidden, z2, z, w, head, strict is not None)
    return local, [row[j] for row in a]


def branch_graph(x: Tensor, local: _LocalPoint, j: int, on: bool):
    """Return the output as a function of U,V offsets and its active paths."""
    mask_u = local.first > 0
    mask_v = local.second > 0
    mask_v[j] = on

    def forward(du: Tensor, dv: Tensor) -> Tensor:
        """Evaluate one smooth continuation at physical offsets from the root."""
        dh = mask_u * numeric.affine_value(du, x)
        # The product of offsets contributes to the mixed derivative at the
        # origin, where its value and first derivatives vanish.
        ds = local.weights @ dh + numeric.affine_value(dv, local.hidden)
        ds = ds + dv[:, :-1] @ dh
        return local.logits + local.head @ (mask_v * ds)

    branch = numeric.BackwardBranch(x, local.hidden, local.weights, local.head, mask_v)
    return forward, branch


def _physical_blocks(x, u, v, local, j, loss) -> BoundaryBlocks:
    """Compute both one-sided limits in the original parameter coordinates."""
    du0, dv0 = torch.zeros_like(u), torch.zeros_like(v)

    def side(on: bool) -> SideBlocks:
        """Differentiate at zero offset with the switching gate fixed to on or off."""
        forward, branch = branch_graph(x, local, j, on)
        return _differentiate(forward, du0, dv0, loss, 1, branch)

    start = j * v.size(1)
    ub, vw = slice(x.numel(), None, u.size(1)), slice(start, start + u.size(0))
    return BoundaryBlocks(side(True), side(False), ub, vw)


def _alpha_audit(column: list[algebraic.Scalar]) -> Callable[[Tensor, Tensor], None]:
    """Bind the exact readout column to a check of the loss sensitivity."""

    def audit(grad: Tensor, alpha: Tensor) -> None:
        """Compare alpha with the exact contraction of the supplied loss gradient."""
        # Exact physical head coefficients retain contrasts erased by rounding.
        exact: algebraic.Scalar = _ZERO
        for coefficient, p in zip(column, grad.tolist(), strict=True):
            exact = exact + coefficient * F(p)

        agrees = algebraic.relative_agreement(
            exact, F(alpha.item()), numeric._VALUE_RTOL
        )

        if not agrees:
            raise numeric.NumericalUnresolved(
                "alpha disagrees with exact-root contraction"
            )

    return audit


def _diagnostics(
    record: schema.EventRecord, local: _LocalPoint, head_sha: str
) -> dict[str, Any]:
    """Record the root, orientation and common output used for both derivatives."""
    details: dict[str, Any] = {"method": "exact-root/physical-offset-AD"}

    details.update(
        event_key=record.event_id.key, exact_time=record.to_dict()["exact_time"]
    )
    details.update(orientation=record.orientation, direction=record.direction)

    details.update(
        forward_audited=local.audited,
        segment_arrays_sha256=record.segment_arrays_sha256,
    )

    details.update(head_arrays_sha256=head_sha, common_logits=local.logits.tolist())
    return details


def measure_event(
    x: Tensor, u0: Tensor, v0: Tensor, a0: Tensor,
    u1: Tensor, v1: Tensor, a1: Tensor, record: schema.EventRecord,
    loss: Callable[[Tensor], Tensor],
) -> EventMeasurement:  # fmt: skip
    """Replay the certificate and differentiate both continuations at its root.

    The record covers x, U and V. The caller supplies the readout and loss.
    Malformed geometry raises ValueError. NumericalUnresolved preserves the
    geometric event; PredictionUnresolved carries already admitted direct sides.
    """

    local, column = prepare_point(x, (u0, v0, a0), (u1, v1, a1), record)
    j = record.event_id.neuron

    ref = _physical_blocks(x, u0, v0, local, j, loss)
    details = _diagnostics(record, local, schema.arrays_sha(a0, a1))
    audit = _alpha_audit(column)
    values = x, local.first, local.second, local.logits, local.weights, local.head

    try:
        pred = _predict_local(
            *values, loss, j, bias_u=True, bias_v=True, audit_physical_alpha=audit
        )

    except numeric.NumericalUnresolved as exc:
        raise PredictionUnresolved(str(exc), ref, details) from exc
    return EventMeasurement(ref, pred, details)
