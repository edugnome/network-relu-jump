"""Find every ReLU zero along an optimizer segment for one fixed input.

Stored binary64 endpoints define exact dyadic polynomials: affine for U,
quadratic for V on each fixed-U-mask cell. Exact roots determine coincidence
and separation; ordinary binary64 probes must independently resolve a crossing.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cmp_to_key

# isort: split
from typing import Literal

import torch
from torch import Tensor

from .schema import BranchEvidence, Coordinates, Direction, EventID, EventRecord

# isort: split
from .schema import MeasurementTolerances, Phase, Provenance, SearchTolerances

# isort: split
from .schema import ExactTime, QuadraticTime, SegmentID, arrays_sha

# isort: split
from .schema import clears_endpoint_band, compare_at, rational_sqrt, rounded_time

Layer = Literal["U", "V"]
Kind = Literal["simple", "touch", "boundary", "knot"]
Inputs = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
Masks = tuple[tuple[bool, ...], ...]


@dataclass(frozen=True)
class Root:
    """A preactivation zero at segment time t in [0, 1].

    A simple root changes sign within a polynomial cell. A touch is a double
    root. Boundary roots lie at the segment endpoints, and V knots lie on
    interior boundaries between first-layer masks. Coincidence uses exact_time.
    """

    layer: Layer
    neuron: int
    fraction: float  # nearest binary64 coordinate

    kind: Kind
    exact_time: ExactTime


@dataclass(frozen=True)
class Issue:
    """A cell or floating-point evaluation with unresolved crossing geometry."""

    layer: Layer
    neuron: int

    interval: tuple[float, float]
    detail: str


@dataclass(frozen=True)
class SegmentResult:
    """Complete zero inventory and ordered eligibility reasons for one segment."""

    status: str
    reasons: tuple[str, ...]
    roots: tuple[Root, ...]

    issues: tuple[Issue, ...]
    branches: BranchEvidence | None
    coordinates: Coordinates

    tolerances: SearchTolerances
    segment_arrays_sha256: str

    def to_record(
        self, segment: SegmentID, *, provenance: Provenance,
        phase: Phase, measurement: MeasurementTolerances,
    ) -> EventRecord:  # fmt: skip
        """Bind an eligible V crossing to replay identity and analysis policy."""

        if self.status != "eligible" or self.branches is None:
            raise ValueError(
                "only an independently resolved single V crossing has an event ID"
            )

        (root,) = self.roots
        active = self.branches.left_v[root.neuron]
        direction: Direction = "active-to-inactive" if active else "inactive-to-active"

        event_id = EventID(segment, root.fraction, "V", root.neuron)
        context: dict = dict(
            phase=phase, coordinates=self.coordinates, provenance=provenance
        )
        context.update(search=self.tolerances, measurement=measurement)

        context.update(orientation="active-minus-inactive", direction=direction)
        context.update(branches=self.branches, exact_time=root.exact_time)
        context["segment_arrays_sha256"] = self.segment_arrays_sha256
        return EventRecord(event_id=event_id, **context)


Poly = tuple[F, F, F]  # c, b, a in global segment time
_ZERO, _ONE = F(0), F(1)


def _solutions(p: Poly) -> list[tuple[ExactTime, Kind]]:
    """Solve c + b*t + a*t² exactly, separating simple zeros and tangencies."""
    c, b, a = p
    if a == 0:
        return [(-c / b, "simple")] if b != 0 else []

    # Completing the square gives (t-center)^2 = radical. A zero radical
    # is a tangency; a nonsquare rational needs its exact quadratic field.
    center = -b / (2 * a)
    radical = center * center - c / a
    if radical < 0:
        return []

    if radical == 0:
        return [(center, "touch")]
    radius = rational_sqrt(radical)
    if radius is not None:
        return [(center - radius, "simple"), (center + radius, "simple")]

    return [(QuadraticTime(center, radical, side), "simple") for side in (-1, 1)]


def _compare_shifted(x: ExactTime, y: ExactTime, shift: F) -> int:
    """Compare x with y + shift in exact arithmetic."""
    if isinstance(y, F):
        return compare_at(x, y + shift)
    if isinstance(x, F):
        return -y.compare(x - shift)

    center = y.center + shift
    side = x.compare(center)
    if side != y.side:
        return side

    # Both roots lie on the same side of center. Their squared-radius
    # difference is k + 2*d*(x-x.center), an affine expression in x.
    d = x.center - center
    k = d * d + x.radical - y.radical

    if d == 0:
        magnitude = (k > 0) - (k < 0)
    else:
        magnitude = (1 if d > 0 else -1) * x.compare(x.center - k / (2 * d))

    return side * magnitude


def _root_order(a: Root, b: Root) -> int:
    """Order exact times, breaking genuine coincidences by layer and neuron."""
    # Distinct roots can round to the same float. Sorting by exact time groups
    # coincident roots together.
    if a.fraction != b.fraction:
        return 1 if a.fraction > b.fraction else -1

    order = _compare_shifted(a.exact_time, b.exact_time, _ZERO)
    ai, bi = (a.layer, a.neuron), (b.layer, b.neuron)
    return order or ((ai > bi) - (ai < bi))


def _value(p: Poly, t: F) -> F:
    """Evaluate a global-time quadratic in exact rational arithmetic."""
    c, b, a = p
    return (a * t + b) * t + c


def _small_on_cell(p: Poly, lo: F, hi: F, atol: F) -> bool:
    """Flag small nonzero values at the cell endpoints or interior vertex."""
    c, b, a = p
    critical = [lo, hi]
    if a != 0 and lo < (vertex := -b / (2 * a)) < hi:
        critical.append(vertex)

    # A quadratic attains its extrema at the endpoints or at its vertex. A
    # near-zero extremum can leave the FP64 sign uncertain.
    return any(0 < abs(_value(p, point)) <= atol for point in critical)


@dataclass
class _Inventory:
    """Accumulate exact per-neuron zeros and unresolved-cell evidence."""

    found: dict[tuple[ExactTime, Layer, int], Root]
    issues: list[Issue]
    value_atol: F

    def add_cell(self, layer: Layer, neuron: int, p: Poly, lo: F, hi: F) -> None:
        """Search a closed cell and deduplicate its shared endpoints exactly."""
        c, b, a = p
        span = (float(lo), float(hi))

        if c == b == a == 0:
            self.issues.append(Issue(layer, neuron, span, "identically_zero"))
            return

        if _small_on_cell(p, lo, hi, self.value_atol):
            self.issues.append(
                Issue(layer, neuron, span, "small_nonzero_preactivation")
            )

        for time, kind in _solutions(p):
            if compare_at(time, lo) < 0 or compare_at(time, hi) > 0:
                continue

            if time in (_ZERO, _ONE):
                kind = "boundary"
            elif layer == "V" and time in (lo, hi):
                kind = "knot"

            # Adjacent closed U-mask cells share a V knot. Its exact key
            # retains one root per neuron without merging rounded neighbors.
            self.found[time, layer, neuron] = Root(
                layer, neuron, rounded_time(time), kind, time
            )


def _matrix(t: Tensor) -> list[list[F]]:
    """Convert each stored matrix entry to its exact dyadic rational."""
    return [[F(v) for v in row] for row in t.detach().tolist()]


def _dot(a: list[F], b: list[F]) -> F:
    """Contract equal-length rational vectors without intermediate rounding."""
    return sum((x * y for x, y in zip(a, b, strict=True)), _ZERO)


def _first_layer(xbar: list[F], u0: Tensor, u1: Tensor, inv: _Inventory):
    """Inventory affine U zeros and partition time at interior sign changes."""
    first: list[Poly] = []
    knots = {_ZERO, _ONE}

    for j, (before, after) in enumerate(zip(_matrix(u0), _matrix(u1), strict=True)):
        z0, z1 = _dot(before, xbar), _dot(after, xbar)
        line = (z0, z1 - z0, _ZERO)

        first.append(line)
        inv.add_cell("U", j, line, _ZERO, _ONE)
        if z0 * z1 < 0:
            knots.add(-z0 / (z1 - z0))

    return first, sorted(knots)


def _second_layer_polynomial(row, delta, active) -> Poly:
    """Multiply affine V weights by active affine U outputs, including bias."""
    c, b, a = row[-1], delta[-1], _ZERO

    for i, z0, dz in active:
        c += row[i] * z0
        b += row[i] * dz + delta[i] * z0
        a += delta[i] * dz

    return c, b, a


def _endpoint_masks(first: list[Poly], before: list[list[F]], after: list[list[F]]):
    """Compute exact U and V activation masks at both segment endpoints."""
    endpoint_masks: list[tuple[bool, ...]] = []
    for t, rows in ((_ZERO, before), (_ONE, after)):
        z = [_value(p, t) for p in first]
        hbar = [max(v, _ZERO) for v in z] + [_ONE]

        endpoint_masks.extend(
            (tuple(v > 0 for v in z), tuple(_dot(row, hbar) > 0 for row in rows))
        )

    return tuple(endpoint_masks)


def _inventory(inputs: Inputs, tol: SearchTolerances) -> tuple[_Inventory, Masks]:
    """Search every fixed-U-mask cell and retain exact endpoint masks."""
    x, u0, v0, u1, v1 = inputs

    xbar = [F(v) for v in x.detach().tolist()] + [_ONE]
    inv = _Inventory({}, [], F(tol.value_atol))
    first, edges = _first_layer(xbar, u0, u1, inv)
    v_before, v_after = _matrix(v0), _matrix(v1)

    v_delta = [
        [y - x for x, y in zip(row0, row1, strict=True)]
        for row0, row1 in zip(v_before, v_after, strict=True)
    ]

    # U's sign is fixed between consecutive knots. Multiplying its affine
    # active output by an affine V weight gives a quadratic in global time.
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mid = (lo + hi) / 2
        active = [(i, c, b) for i, (c, b, _) in enumerate(first) if c + b * mid > 0]

        for j, (row, delta) in enumerate(zip(v_before, v_delta, strict=True)):
            polynomial = _second_layer_polynomial(row, delta, active)
            inv.add_cell("V", j, polynomial, lo, hi)

    return inv, _endpoint_masks(first, v_before, v_after)


def _forward(
    x: Tensor, u0: Tensor, v0: Tensor, u1: Tensor, v1: Tensor, t: float
) -> tuple[Tensor, Tensor]:
    """Evaluate both preactivation layers with ordinary binary64 interpolation."""
    u, v = (1 - t) * u0 + t * u1, (1 - t) * v0 + t * v1
    z = u[:, :-1] @ x + u[:, -1]

    return z, v[:, :-1] @ torch.relu(z) + v[:, -1]


def _mask(z: Tensor) -> tuple[bool, ...]:
    """Mark strictly positive preactivations as active."""
    return tuple((z > 0).tolist())


def _observed(z: tuple[Tensor, Tensor], expected: Masks, atol: float) -> bool:
    """Require finite, well-separated values agreeing with both expected masks."""

    for values, mask in zip(z, expected, strict=True):
        if not torch.isfinite(values).all().item():
            return False
        if values.abs().min().item() <= atol or _mask(values) != mask:
            return False

    return True


def _branch_probes(inputs: Inputs, root: Root, masks: Masks, tol):
    """Resolve both branches at strictly nested ordinary binary64 coordinates."""
    t, j = root.fraction, root.neuron
    left: list[float] = []
    right: list[float] = []
    radius = min(t, 1 - t)

    # Check the masks on both sides as the probes approach the rounded root.
    for _ in range(tol.probe_levels):
        radius /= 2
        before, after = t - radius, t + radius
        lo, hi = left[-1] if left else 0.0, right[-1] if right else 1.0

        if not lo < before < t < after < hi:
            return Issue("V", j, (before, after), "ordinary_probe_coordinates")
        for at, expected in ((before, masks[:2]), (after, masks[2:])):
            if not _observed(_forward(*inputs, at), expected, tol.value_atol):
                return Issue("V", j, (at, at), "ordinary_branch_mismatch")

        left.append(before)
        right.append(after)

    return tuple(left), tuple(right)


def _witness(
    inputs: Inputs, root: Root, masks: Masks, tol: SearchTolerances
) -> BranchEvidence | Issue:
    """Certify the boundary residual, other-neuron margin, and branch probes."""
    t, j = root.fraction, root.neuron
    zu, zv = _forward(*inputs, t)

    other = torch.cat((zu, zv[:j], zv[j + 1 :]))
    if not torch.isfinite(other).all().item() or not torch.isfinite(zv[j]).item():
        return Issue("V", j, (t, t), "ordinary_boundary_nonfinite")
    margin, residual = other.abs().min().item(), zv[j].abs().item()

    if residual > tol.value_atol:
        return Issue("V", j, (t, t), "ordinary_boundary_residual")

    observed = _mask(zv[:j]) + _mask(zv[j + 1 :])
    expected = masks[1][:j] + masks[1][j + 1 :]
    if margin <= tol.value_atol or _mask(zu) != masks[0] or observed != expected:
        return Issue("V", j, (t, t), "ordinary_branch_mismatch")

    probes = _branch_probes(inputs, root, masks, tol)
    if isinstance(probes, Issue):
        return probes
    left, right = probes

    return BranchEvidence(masks[0], masks[1], masks[3], left, right, margin, residual)


def _check_inputs(inputs: Inputs) -> Coordinates:
    """Reject unsupported tensors and derive bias-last row-major coordinates."""
    message = "expected dense CPU float64 tensors"
    for value in inputs:
        if not isinstance(value, Tensor) or value.dtype != torch.float64:
            raise TypeError(message)

        if value.device.type != "cpu" or value.layout != torch.strided:
            raise TypeError(message)
        if not torch.isfinite(value).all().item():
            raise ValueError("nonfinite segment inputs")

    x, u0, v0, u1, v1 = inputs
    vector_input = x.ndim == 1 and x.numel() != 0
    matrix_endpoints = u0.ndim == 2 and v0.ndim == 2
    matching_shapes = u0.shape == u1.shape and v0.shape == v1.shape

    shape_error = "need one fixed input and matching augmented endpoint matrices"
    if not (vector_input and matrix_endpoints and matching_shapes):
        raise ValueError(shape_error)
    if u0.shape[1] != x.numel() + 1:
        raise ValueError(shape_error)

    return Coordinates.row_major((u0.shape[0], u0.shape[1]), (v0.shape[0], v0.shape[1]))


def _check_root_spacing(previous: Root | None, root: Root, atol: F, inv: _Inventory):
    """Distinguish exact coincidence from a positive gap within time tolerance."""
    if previous is None:
        return False
    if root.exact_time == previous.exact_time:
        return True

    if _compare_shifted(root.exact_time, previous.exact_time, atol) <= 0:
        span = previous.fraction, root.fraction
        inv.issues.append(Issue(root.layer, root.neuron, span, "unseparated_roots"))
    return False


def _classify_roots(roots: tuple[Root, ...], inv: _Inventory, atol: F) -> set[str]:
    """Retain overlapping geometric exclusions and exact separation failures."""
    reasons: set[str] = set()
    previous: Root | None = None
    for root in roots:
        time = root.exact_time

        if _check_root_spacing(previous, root, atol, inv):
            reasons.add("coincident")
        previous = root

        if root.kind == "boundary":
            reasons.add("boundary")
        elif not clears_endpoint_band(time, atol):
            span = (root.fraction, root.fraction)
            inv.issues.append(Issue(root.layer, root.neuron, span, "near_endpoint"))

        if root.layer == "U":
            reasons.add("first_layer_root")
        if root.kind == "touch":
            reasons.add("touch")

    simple_v = {r.exact_time for r in roots if r.layer == "V" and r.kind == "simple"}
    if len(simple_v) > 1:
        reasons.add("multiple_roots")
    return reasons


def _endpoint_issues(inputs: Inputs, masks: Masks, atol: float) -> list[Issue]:
    """Compare ordinary endpoint evaluations with exact masks and value margins."""
    issues: list[Issue] = []
    for t, expected in ((0.0, masks[:2]), (1.0, masks[2:])):
        observed_layers = _forward(*inputs, t)
        layers = zip(("U", "V"), observed_layers, expected, strict=True)

        for layer_name, observed, expect_mask in layers:
            mask = torch.tensor(expect_mask, device=observed.device)
            bad = ~torch.isfinite(observed) | (observed.abs() <= atol)
            bad = bad | ((observed > 0) != mask)

            for j in bad.nonzero().flatten().tolist():
                layer: Layer = "U" if layer_name == "U" else "V"
                issues.append(Issue(layer, j, (t, t), "ordinary_endpoint_mismatch"))

    return issues


def _resolve_branches(inputs, roots, masks, inv, tolerances):
    """Admit branch evidence only after every endpoint evaluation is resolved."""
    inv.issues.extend(_endpoint_issues(inputs, masks, tolerances.value_atol))
    if not roots or inv.issues:
        return None

    (root,) = roots
    witness = _witness(inputs, root, masks, tolerances)
    if isinstance(witness, Issue):
        inv.issues.append(witness)
        return None

    return witness


_PRECEDENCE: tuple[str, ...] = ("unresolved", "coincident", "boundary")
_PRECEDENCE += ("first_layer_root", "touch", "multiple_roots")
_DEFAULT_TOLERANCES = SearchTolerances()


@torch.no_grad()
def scan_segment(
    x: Tensor, u0: Tensor, v0: Tensor, u1: Tensor, v1: Tensor, *,
    tolerances: SearchTolerances = _DEFAULT_TOLERANCES,
) -> SegmentResult:  # fmt: skip
    """Inventory all U and V zeros, including V on cells split by U zeros.

    `status` is the primary disposition; `reasons`, `roots` and `issues` retain
    overlap and per-neuron diagnostics. Only `eligible` may become EventRecord.
    """

    inputs = (x, u0, v0, u1, v1)
    coords = _check_inputs(inputs)
    inv, masks = _inventory(inputs, tolerances)

    roots = tuple(sorted(inv.found.values(), key=cmp_to_key(_root_order)))
    reasons = _classify_roots(roots, inv, F(tolerances.time_atol))
    branches = None
    if not reasons and not inv.issues:
        branches = _resolve_branches(inputs, roots, masks, inv, tolerances)

    if inv.issues:
        reasons.add("unresolved")
    dispositions = tuple(k for k in _PRECEDENCE if k in reasons)
    dispositions = dispositions or (("eligible",) if roots else ("no_event",))

    disposition = dispositions[0], dispositions, roots, tuple(inv.issues)
    evidence = branches, coords, tolerances, arrays_sha(*inputs)
    return SegmentResult(*disposition, *evidence)


def rank_for_seed(
    ids: Iterable[EventID], *, salt: str, limit: int
) -> tuple[EventID, ...]:
    """Take the first eligible IDs in hash order for one dataset, split and seed."""

    valid_limit = type(limit) is int and limit >= 0
    if not valid_limit or not isinstance(salt, str) or not salt.strip():
        raise ValueError("need a nonnegative cap and an explicit salt")

    events = list(ids)
    groups = {(e.segment.dataset, e.segment.split, e.segment.seed) for e in events}
    if len(groups) > 1 or len(set(events)) != len(events):
        raise ValueError("rank unique IDs from one dataset/split/seed at a time")

    def key(event: EventID) -> tuple[bytes, str]:
        """Rank by salted event digest, using the canonical key to break hash ties."""
        digest = hashlib.sha256(
            salt.encode() + b"\0" + bytes.fromhex(event.key)
        ).digest()
        return digest, event.key

    return tuple(sorted(events, key=key)[:limit])
