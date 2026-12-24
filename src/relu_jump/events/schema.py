"""Portable records for an independently resolved second-layer ReLU crossing.

Exact event time preserves root geometry while the binary64 coordinate and
branch probes certify replay. Search tolerances decide eligibility; measurement
tolerances apply only to later analysis. Digests bind the archived replay bytes.
"""

import hashlib
import json
import re
import struct
import sys

# isort: split
import math
import os
from dataclasses import asdict, dataclass, fields
from fractions import Fraction as F

# isort: split
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

import torch
from torch import Tensor

Phase = Literal["pilot", "confirm"]
Direction = Literal["active-to-inactive", "inactive-to-active"]
Status = Literal["not_measured", "resolved", "numerical_zero", "unresolved"]


def _natural(i: int, name: str) -> None:
    """Require a nonnegative integer, excluding booleans."""
    if type(i) is not int or i < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _text(s: str, name: str) -> None:
    """Require nonblank textual metadata."""
    if not isinstance(s, str) or not s.strip():
        raise ValueError(f"{name} is required")


def _finite(x: float, name: str) -> None:
    """Require a finite nonnegative numeric tolerance or margin."""
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _require_type(value: object, cls: type) -> None:
    """Reject a record component of an incompatible type."""
    if not isinstance(value, cls):
        raise TypeError(f"expected {cls.__name__}")


def _canonical(value: object) -> bytes:
    """Encode sorted compact JSON without nonfinite numeric literals."""
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def _check_array(a: Tensor) -> None:
    """Require dense CPU binary64 tensors before canonical byte hashing."""
    message = "arrays_sha requires dense CPU float64 input"
    if not isinstance(a, Tensor) or a.dtype != torch.float64:
        raise TypeError(message)

    if a.device.type != "cpu" or a.layout != torch.strided:
        raise TypeError(message)


def arrays_sha(*arrays: Tensor) -> str:
    """Hash an ordered sequence of FP64 tensors, including their shapes.

    Each argument contributes default JSON [dtype.str, shape], NUL, then
    contiguous little-endian C-order bytes. Argument order is significant.
    """
    h = hashlib.sha256()
    for a in arrays:
        _check_array(a)
        canonical = a.detach().resolve_neg().contiguous()

        shape = tuple(canonical.shape) or (1,)  # contiguous arrays promote scalars
        h.update(json.dumps(["<f8", shape]).encode() + b"\0")
        octets = canonical.reshape(-1).view(torch.uint8)
        if sys.byteorder != "little":
            octets = octets.reshape(-1, 8).flip(1).flatten()

        h.update(bytes(octets.tolist()))

    return h.hexdigest()


def rational_sqrt(q: F) -> F | None:
    """Exact square root of a nonnegative rational, if rational."""
    n, d = q.as_integer_ratio()
    sn, sd = math.isqrt(n), math.isqrt(d)
    return F(sn, sd) if sn * sn == n and sd * sd == d else None


@dataclass(frozen=True)
class QuadraticTime:
    """center + side * sqrt(radical), with an irreducible monic quadratic."""

    center: F
    radical: F
    side: int

    def __post_init__(self) -> None:
        """Require a positive nonsquare radical and a canonical root side."""
        rational_data = isinstance(self.center, F) and isinstance(self.radical, F)
        if not rational_data:
            raise ValueError("expected a canonical irrational quadratic root")

        irrational = self.radical > 0 and rational_sqrt(self.radical) is None
        valid_side = type(self.side) is int and self.side in (-1, 1)
        if not irrational or not valid_side:
            raise ValueError("expected a canonical irrational quadratic root")

    def compare(self, t: F) -> int:
        """Order the irrational time against a rational without evaluating sqrt."""
        # Only a rational on the root's side needs a squared-distance test;
        # irreducibility prevents equality with its rational square distance.
        delta = (t - self.center) * self.side
        return self.side if delta <= 0 or delta * delta < self.radical else -self.side


type ExactTime = F | QuadraticTime


def compare_at(time: ExactTime, point: F) -> int:
    """Return the exact sign of event time minus a rational coordinate."""
    if isinstance(time, QuadraticTime):
        return time.compare(point)
    return (time > point) - (time < point)


def clears_endpoint_band(time: ExactTime, atol: F) -> bool:
    """Require the exact root to lie strictly between the two exclusion bands."""
    return compare_at(time, atol) > 0 and compare_at(time, 1 - atol) < 0


def _float_bits(i: int) -> float:
    """Decode an unsigned binary64 bit pattern as a floating-point value."""
    return struct.unpack(">d", struct.pack(">Q", i))[0]


def rounded_time(time: ExactTime) -> float:
    """Nearest binary64 coordinate of a known segment root in [0, 1]."""
    if isinstance(time, F):
        return float(time)

    # Binary search uses the ordering of positive binary64 encodings. Each
    # midpoint is rational, so an irrational root falls strictly on one side.
    lo, hi = 0, 0x3FF0000000000000
    while hi - lo > 1:
        mid = (lo + hi) // 2

        if time.compare(F(_float_bits(mid))) > 0:
            lo = mid
        else:
            hi = mid

    left, right = _float_bits(lo), _float_bits(hi)
    return left if time.compare((F(left) + F(right)) / 2) < 0 else right


@dataclass(frozen=True)
class SegmentID:
    """Identify one input and two adjacent optimizer states within a run."""

    dataset: str
    split: str

    seed: int
    example: int
    step_before: int
    step_after: int

    def __post_init__(self) -> None:
        """Validate textual identity, integer indices, and adjacent step numbers."""
        for name in ("dataset", "split"):
            _text(getattr(self, name), name)
        for name in ("seed", "example", "step_before", "step_after"):
            _natural(getattr(self, name), name)

        if self.step_after != self.step_before + 1:
            raise ValueError("optimizer states must be adjacent")


@dataclass(frozen=True)
class EventID:
    """Identify a V crossing using its neuron and interior binary64 time."""

    segment: SegmentID
    fraction: float

    layer: Literal["V"]
    neuron: int

    def __post_init__(self) -> None:
        """Require a complete segment and a strictly interior V-event coordinate."""
        if not isinstance(self.segment, SegmentID) or self.layer != "V":
            raise ValueError(
                "eligible events require a complete segment ID and layer V"
            )

        if type(self.fraction) is not float or not 0 < self.fraction < 1:
            raise ValueError("fraction must be a strictly interior FP64 value")
        _natural(self.neuron, "neuron")

    def location(self, network: str) -> str:
        """Identify a crossing across runs of the same training experiment.

        Each eligible example–step pair contains one simple root. Match its
        neuron in the same run and compare the two root coordinates separately.
        """
        s = self.segment
        run = f"{network}-{s.dataset}-{s.seed}"
        return f"{run}/{s.split}/{s.example}/{s.step_before}/{self.layer}/{self.neuron}"

    @property
    def key(self) -> str:
        """Fingerprint the exact recording, including its binary64 root coordinate."""
        data = asdict(self)
        data["fraction"] = self.fraction.hex()
        return hashlib.sha256(_canonical(data)).hexdigest()


@dataclass(frozen=True)
class Provenance:
    """Digests and runtime identifiers binding a crossing to its source inputs."""

    dataset_sha256: str
    snapshot_before_sha256: str
    snapshot_after_sha256: str

    protocol_sha256: str
    config_sha256: str
    source_sha256: str
    lock_sha256: str

    python_version: str
    torch_version: str

    def __post_init__(self) -> None:
        """Require nonblank metadata and lowercase 64-digit SHA-256 values."""
        for field in fields(self):
            value = getattr(self, field.name)
            _text(value, field.name)

            if field.name.endswith("_sha256") and not re.fullmatch(
                "[0-9a-f]{64}", value
            ):
                raise ValueError(f"{field.name} must be a canonical SHA-256 digest")


@dataclass(frozen=True)
class SearchTolerances:
    """Selection policy, independent of subsequent matrix-accuracy checks.

    time_atol is dimensionless in normalized optimizer-segment time: both
    endpoint bands are closed and distinct roots must be farther apart.
    value_atol is an absolute preactivation margin for ordinary evaluations;
    probe_levels counts shrinking witnesses on each side of the crossing.
    """

    time_atol: float = 1e-12
    value_atol: float = 1e-12
    probe_levels: int = 3

    def __post_init__(self) -> None:
        """Require finite margins, an interior window, and repeated branch probes."""
        _finite(self.time_atol, "time_atol")
        _finite(self.value_atol, "value_atol")
        _natural(self.probe_levels, "probe_levels")

        if self.time_atol >= 0.5 or self.probe_levels < 2:
            raise ValueError("need an interior time window and repeated branch probes")


@dataclass(frozen=True)
class MeasurementTolerances:
    """Numerical tolerances for measurements on the selected events.

    Absolute tolerances use the corresponding matrix or spectral units. Relative
    tolerances are dimensionless. Separate thresholds apply to numerical rank and
    the denominator of the error ratio.
    """

    matrix_atol: float = 1e-9
    matrix_rtol: float = 1e-7
    svd_atol: float = 1e-9
    svd_rtol: float = 1e-7

    rank_atol: float = 1e-10
    rank_rtol: float = 1e-8
    denominator_atol: float = 1e-10
    denominator_rtol: float = 1e-8

    def __post_init__(self) -> None:
        """Require every analysis tolerance to be finite and nonnegative."""
        for field in fields(self):
            _finite(getattr(self, field.name), field.name)


def _check_shape(shape: tuple[int, int]) -> None:
    """Require a pair of positive augmented-matrix dimensions."""
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError("expected two positive augmented matrix dimensions")
    if any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError("expected two positive augmented matrix dimensions")


def _indices(shape: tuple[int, int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Separate weight and final-column bias indices in row-major order."""
    rows, cols = shape
    weights = tuple(i for i in range(rows * cols) if i % cols < cols - 1)
    bias = tuple(range(cols - 1, rows * cols, cols))
    return weights, bias


@dataclass(frozen=True)
class Coordinates:
    """Named U-row and V-column axes with each matrix's final column as bias."""

    u_shape: tuple[int, int]
    v_shape: tuple[int, int]
    flatten: Literal["row-major-bias-last"]

    u_weights: tuple[int, ...]
    u_bias: tuple[int, ...]
    v_weights: tuple[int, ...]
    v_bias: tuple[int, ...]

    @classmethod
    def row_major(
        cls, u_shape: tuple[int, int], v_shape: tuple[int, int]
    ) -> "Coordinates":
        """Derive disjoint weight and bias indices from augmented matrix shapes."""
        _check_shape(u_shape)

        _check_shape(v_shape)
        u_indices, v_indices = _indices(u_shape), _indices(v_shape)
        return cls(u_shape, v_shape, "row-major-bias-last", *u_indices, *v_indices)

    def __post_init__(self) -> None:
        """Validate compatible layers and the exact row-major weight/bias partition."""
        _check_shape(self.u_shape)
        _check_shape(self.v_shape)

        compatible = self.u_shape[1] >= 2 and self.v_shape[1] == self.u_shape[0] + 1
        if not compatible or self.flatten != "row-major-bias-last":
            raise ValueError("incompatible augmented shapes or flatten order")

        for shape, weights, bias in (
            (self.u_shape, self.u_weights, self.u_bias),
            (self.v_shape, self.v_weights, self.v_bias),
        ):
            matches = (weights, bias) == _indices(shape)

            message = "weight/bias indices disagree with the augmented matrix"
            if not matches or any(
                type(i) is not int for group in (weights, bias) for i in group
            ):
                raise ValueError(message)


def _check_mask(mask: tuple[bool, ...]) -> None:
    """Require a nonempty tuple of explicit activation booleans."""
    if type(mask) is not tuple or not mask or any(type(b) is not bool for b in mask):
        raise ValueError("masks must contain explicit booleans")


def _check_probes(probes: tuple[float, ...]) -> None:
    """Require ordinary binary64 probe coordinates strictly inside the segment."""
    if type(probes) is not tuple or any(
        type(t) is not float or not 0 < t < 1 for t in probes
    ):
        raise ValueError("probes must be interior FP64 coordinates")


@dataclass(frozen=True)
class BranchEvidence:
    """Activation masks in order of increasing segment time."""

    u_mask: tuple[bool, ...]
    left_v: tuple[bool, ...]
    right_v: tuple[bool, ...]

    left_probes: tuple[float, ...]  # outermost first, then towards the boundary
    right_probes: tuple[float, ...]
    other_margin: float  # minimum |preactivation| excluding the switch at the boundary
    boundary_residual: float  # |switch preactivation| at the stored FP64 fraction

    def __post_init__(self) -> None:
        """Validate mask containers, probe coordinates, and preactivation magnitudes."""
        for mask in (self.u_mask, self.left_v, self.right_v):
            _check_mask(mask)
        for probes in (self.left_probes, self.right_probes):
            _check_probes(probes)

        _finite(self.other_margin, "other_margin")
        _finite(self.boundary_residual, "boundary_residual")


def _time_fields(time: ExactTime) -> dict[str, str | int]:
    """Serialize exact rational or quadratic time without rounding its geometry."""
    if isinstance(time, F):
        return {"rational": str(time)}
    return {"center": str(time.center), "radical": str(time.radical), "side": time.side}


@dataclass(frozen=True)
class EventRecord:
    """Immutable replay evidence separating selection from later measurements."""

    event_id: EventID
    phase: Phase
    coordinates: Coordinates

    provenance: Provenance
    search: SearchTolerances
    measurement: MeasurementTolerances

    orientation: Literal["active-minus-inactive"]
    direction: Direction
    branches: BranchEvidence

    segment_arrays_sha256: str  # arrays_sha(x, U_before, V_before, U_after, V_after)
    exact_time: ExactTime  # exact root used for geometric comparisons
    residual_status: Status = "not_measured"
    slice_status: Status = "not_measured"

    def __post_init__(self) -> None:
        """Validate identity and geometry before accepting the ordinary witness."""
        self._check_types()
        self._check_metadata()
        self._check_masks()
        self._check_branch_probes()

        self._check_exact_time()
        b, tol = self.branches, self.search
        if b.other_margin <= tol.value_atol or b.boundary_residual > tol.value_atol:
            raise ValueError("unresolved boundary preactivations")

    def _check_types(self) -> None:
        """Require structured identity, coordinates, policies, and branch evidence."""
        _require_type(self.event_id, EventID)
        _require_type(self.coordinates, Coordinates)
        _require_type(self.provenance, Provenance)

        _require_type(self.search, SearchTolerances)
        _require_type(self.measurement, MeasurementTolerances)
        _require_type(self.branches, BranchEvidence)

    def _check_metadata(self) -> None:
        """Validate phase, report orientation, replay digest, and measurement states."""
        valid_phase = self.phase in ("pilot", "confirm")
        if not valid_phase or self.orientation != "active-minus-inactive":
            message = "phase and active-minus-inactive report orientation are mandatory"
            raise ValueError(message)

        digest = self.segment_arrays_sha256
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("missing canonical digest of x and augmented endpoints")

        statuses = ("not_measured", "resolved", "numerical_zero", "unresolved")
        if self.residual_status not in statuses or self.slice_status not in statuses:
            raise ValueError("invalid measurement status")

    def _check_masks(self) -> None:
        """Require one V-mask change at the named neuron and consistent direction."""
        b, c = self.branches, self.coordinates
        valid_u = len(b.u_mask) == c.u_shape[0]
        valid_v = len(b.left_v) == len(b.right_v) == c.v_shape[0]

        if not valid_u or not valid_v:
            raise ValueError("mask dimensions do not match named coordinates")

        pairs = zip(b.left_v, b.right_v, strict=True)
        changed = [i for i, (before, after) in enumerate(pairs) if before != after]
        if changed != [self.event_id.neuron]:
            raise ValueError("masks must differ only at the event neuron")

        active = b.left_v[self.event_id.neuron]
        direction = "active-to-inactive" if active else "inactive-to-active"
        if self.direction != direction:
            raise ValueError("traversal direction disagrees with masks")

    def _check_branch_probes(self) -> None:
        """Require the prescribed number of probes converging from opposite sides."""
        b, t = self.branches, self.event_id.fraction
        counts = len(b.left_probes), len(b.right_probes)
        if counts != (self.search.probe_levels, self.search.probe_levels):
            raise ValueError("missing branch probes")

        left, right = 0.0, 1.0
        for before, after in zip(b.left_probes, b.right_probes, strict=True):
            if not left < before < t < after < right:
                raise ValueError("probes must converge from opposite sides")
            left, right = before, after

    def _check_exact_time(self) -> None:
        """Require exact endpoint clearance and matching nearest binary64 time."""
        if not isinstance(self.exact_time, (F, QuadraticTime)):
            raise TypeError("exact root evidence is required")
        if not clears_endpoint_band(self.exact_time, F(self.search.time_atol)):
            raise ValueError("exact root lies in the excluded endpoint band")

        if rounded_time(self.exact_time) != self.event_id.fraction:
            raise ValueError("FP64 fraction disagrees with exact root evidence")

    def verify_arrays(
        self, x: Tensor, u0: Tensor, v0: Tensor, u1: Tensor, v1: Tensor
    ) -> None:
        """Verify the replay inputs against the recorded axes and array digests."""
        c = self.coordinates
        inputs = (x, u0, v0, u1, v1)

        expected = ((c.u_shape[1] - 1,), c.u_shape, c.v_shape, c.u_shape, c.v_shape)
        if tuple(tuple(value.shape) for value in inputs) != expected:
            raise ValueError("replay dimensions differ from the event coordinates")
        if arrays_sha(*inputs) != self.segment_arrays_sha256:
            raise ValueError("replay arrays differ from the scanned FP64 inputs")

    def to_dict(self) -> dict[str, Any]:
        """Export replay metadata, the full residual and the bias–weight slice.

        E = M - M_G uses all flattened U rows and augmented V columns. The slice
        of M pairs U biases with incoming weights of the switching neuron. Both
        jumps follow the active-minus-inactive convention.
        """
        c = self.coordinates
        start = self.event_id.neuron * c.v_shape[1]
        data = asdict(self)

        residual = {
            "rows_u": list(range(math.prod(c.u_shape))),
            "cols_v": list(range(math.prod(c.v_shape))),
            "status": data.pop("residual_status"),
        }

        bias_slice = {
            "rows_u": list(c.u_bias),
            "cols_v": list(range(start, start + c.u_shape[0])),
            "status": data.pop("slice_status"),
        }

        data["exact_time"] = _time_fields(self.exact_time)
        data.update(schema_version=2, event_key=self.event_id.key)
        data.update(dtype="float64", device="cpu")
        data["operators"] = {"delta_h_minus_g_uv": residual, "delta_h_bw": bias_slice}
        return data


def save_new(record: EventRecord, directory: Path) -> Path:
    """Create a complete JSON record atomically under a new event key."""
    payload = _canonical(record.to_dict()) + b"\n"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{record.event_id.key}.json"

    with NamedTemporaryFile(dir=directory) as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, target)

    return target
