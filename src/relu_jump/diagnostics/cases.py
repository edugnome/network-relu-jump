"""Numeric endpoint controls for isolated two-layer ReLU events under CE loss.

Endpoints specify the entire affine segment, including the output head. Canonical
FP64 arrays bind the input, label and both parameter states to the replay identity.
"""

import math
import tomllib
from collections import defaultdict
from collections.abc import Iterable

# isort: split
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import Tensor

from relu_jump.archive.identity import digest, encode
from relu_jump.events.detection import rank_for_seed
from relu_jump.events.schema import EventID, SegmentID

# isort: split
from relu_jump.events.schema import MeasurementTolerances, SearchTolerances

# The order fixes archived segment identifiers, independently of selection rank.
CASES: tuple[str, ...] = (
    "nonzero_residual",
    "admissible_zero_residual",
    "two_internal_roots",
)

CASES += ("irrational_changing_head", "backward_cancellation", "ce_predictor_refusal")

LOSS = "cross_entropy"


def _validate_fixed_policy(data: dict[str, Any]) -> None:
    """Require the fixed six-control policy and a nonempty source-root location."""

    fixed: dict[str, Any] = {
        "mode": "synthetic_smoke",
        "phase": "pilot",
        "protocol_status": "fixed",
    }

    fixed.update(loss=LOSS, device="cpu", dtype="float64")
    fixed.update(cases=list(CASES), protocol_path="src/relu_jump/config/protocol.md")

    fields_required = set(fixed) | {"source_root", "search", "measurement", "selection"}
    if set(data) != fields_required or any(data[k] != v for k, v in fixed.items()):
        raise ValueError("expected the six synthetic controls")

    if not isinstance(data["source_root"], str) or not data["source_root"].strip():
        raise ValueError("missing source root")


def _validate_selection(selection: Any) -> None:
    """Require a ranking salt and a cap retaining all five eligible controls."""
    valid_keys = isinstance(selection, dict) and set(selection) == {
        "hash_salt",
        "max_per_seed",
    }

    if not valid_keys:
        raise ValueError(
            "smoke requires a ranking salt and a limit of five eligible controls"
        )

    valid_salt = (
        isinstance(selection["hash_salt"], str) and selection["hash_salt"].strip()
    )

    valid_limit = (
        type(selection["max_per_seed"]) is int and selection["max_per_seed"] == 5
    )

    if not valid_salt or not valid_limit:
        raise ValueError(
            "smoke requires a ranking salt and a limit of five eligible controls"
        )


@dataclass(frozen=True)
class SmokeConfig:
    """Keep geometry, measurement and premeasurement ranking policies separate."""

    source_root: str
    protocol_path: str

    search: SearchTolerances
    measurement: MeasurementTolerances
    salt: str
    limit: int

    @classmethod
    def parse(cls, raw: bytes) -> "SmokeConfig":
        """Parse the exact TOML policy schema, rejecting incomplete tolerance tables."""
        data = tomllib.loads(raw.decode("utf-8"))
        _validate_fixed_policy(data)

        policies = (
            ("search", SearchTolerances),
            ("measurement", MeasurementTolerances),
        )

        for name, model in policies:
            expected = {f.name for f in fields(model)}
            if not isinstance(data[name], dict) or set(data[name]) != expected:
                raise ValueError(f"incomplete {name} policy")

        selection = data["selection"]
        _validate_selection(selection)
        search = SearchTolerances(**data["search"])
        measurement = MeasurementTolerances(**data["measurement"])

        source_root, protocol_path = data["source_root"], data["protocol_path"]
        salt, limit = selection["hash_salt"], selection["max_per_seed"]
        return cls(source_root, protocol_path, search, measurement, salt, limit)


def tensor_json(a: Tensor) -> dict[str, Any]:
    """Encode finite CPU FP64 arrays as shape plus canonical row-major hex values."""
    valid_place = a.dtype == torch.float64 and a.device.type == "cpu"
    if not valid_place or not torch.isfinite(a).all():
        raise ValueError("expected a finite CPU FP64 array")

    return {
        "shape": list(a.shape),
        "float64_hex": [v.hex() for v in a.detach().flatten().tolist()],
    }


def _tensor(data: dict[str, Any], ndim: int) -> Tensor:
    """Decode canonical finite FP64 values, requiring the stated positive shape."""
    if set(data) != {"shape", "float64_hex"}:
        raise ValueError("invalid numeric array")
    shape = data["shape"]

    valid_shape = isinstance(shape, list) and len(shape) == ndim
    if not valid_shape or any(type(k) is not int or k <= 0 for k in shape):
        raise ValueError("invalid shape")
    values = data["float64_hex"]

    if not isinstance(values, list) or len(values) != math.prod(shape):
        raise ValueError("wrong number of FP64 values")
    numbers = [float.fromhex(v) for v in values]

    if any(
        not math.isfinite(n) or n.hex() != v
        for n, v in zip(numbers, values, strict=True)
    ):
        raise ValueError("expected canonical finite FP64 hex")

    return torch.tensor(numbers, dtype=torch.float64, device="cpu").reshape(shape)


@dataclass(frozen=True)
class Case:
    """Bind an input and CE label to bias-last hidden-layer and readout endpoints."""

    segment: SegmentID
    label: int
    x: Tensor

    u0: Tensor
    v0: Tensor
    head0: Tensor

    u1: Tensor
    v1: Tensor
    head1: Tensor

    def primary(self) -> dict[str, dict[str, Any]]:
        """Bind endpoint arrays to the example, loss and segment through digests."""

        example: dict[str, Any] = {
            "segment": asdict(self.segment),
            "x": tensor_json(self.x),
        }

        example.update(loss=LOSS, label=self.label)
        ex = digest(encode(example))

        def endpoint(u: Tensor, v: Tensor, a: Tensor) -> dict[str, Any]:
            """Bind one hidden-layer and readout state to its example digest."""
            arrays = {"u": tensor_json(u), "v": tensor_json(v), "head": tensor_json(a)}
            return {"example_sha256": ex, **arrays}

        return {
            "example": example,
            "before": endpoint(self.u0, self.v0, self.head0),
            "after": endpoint(self.u1, self.v1, self.head1),
        }

    @classmethod
    def from_primary(
        cls, segment: SegmentID, data: dict[str, dict[str, Any]]
    ) -> "Case":
        """Reject a decoded case unless its primary-data encoding is unchanged."""

        example, left, right = (data[k] for k in ("example", "before", "after"))
        label = example["label"]
        head0, head1 = _tensor(left["head"], 2), _tensor(right["head"], 2)

        valid_label = type(label) is int and 0 <= label < head0.shape[0]
        if not valid_label or head0.shape != head1.shape:
            raise ValueError("invalid head or CE label")

        x = _tensor(example["x"], 1)
        u0, v0 = _tensor(left["u"], 2), _tensor(left["v"], 2)
        u1, v1 = _tensor(right["u"], 2), _tensor(right["v"], 2)
        obj = cls(segment, label, x, u0, v0, head0, u1, v1, head1)

        if encode(obj.primary()) != encode(data):
            raise ValueError("endpoint, segment, loss or example identity mismatch")
        return obj


def smoke_cases() -> dict[str, Case]:
    """Construct affine paths with fixed archived IDs and CPU FP64 endpoints.

    U and V include bias columns; the head acts on the augmented second-layer
    activation. Varying both hidden layers makes the switching argument quadratic.
    """

    def fp(a: Any) -> Tensor:
        """Construct a control array on CPU with explicit binary64 arithmetic."""
        return torch.tensor(a, dtype=torch.float64, device="cpu")

    x, head = fp([0]), fp([[1, 0], [0, 0]])
    u, inactive, twice = fp([[0, 1]]), fp([[0, -1]]), fp([[0, 2]])

    # Opposite large paths preserve the forward value while making backward
    # cancellation sensitive to FP64 rounding; their small offset stays dyadic.
    n, b = 2**58, 128
    left = fp([[8, -9], [n, -n + b], [-n, n + b]])
    right = left.clone()
    right[0, -1] = -7
    cancel_head = fp([[1, 1, 1, -2 * b], [0, 0, 0, 0]])

    # Class sensitivities cancel in CE, exposing the predictor's rounding audit.
    ten_head = fp([[q, 0] for q in [1.5, 2.5, 0.5] + [1.5] * 7])
    before = (fp([[0, 0.75]]), fp([[1, -1.5]]), head)
    after = (fp([[0, 1.25]]), fp([[1, -0.5]]), head)
    nonzero = (1, x, *before, *after)

    zero = (1, x, inactive, fp([[1, -1]]), head, inactive, fp([[1, 1]]), head)

    # The bilinear U,V path gives two rational roots or an irrational root;
    # the latter also requires interpolating the head at the exact event time.
    two_roots = (1, x, u, fp([[0, 0.1875]]), head, twice, fp([[1, -1.8125]]), head)
    before = (u, fp([[0, -0.5]]), head)
    after = (twice, fp([[1, -1.5]]), fp([[2, 0], [0, 0]]))
    irrational = (1, x, *before, *after)

    cancellation = (1, x, u, left, cancel_head, u, right, cancel_head)
    refusal = (0, fp([0.5]), u, fp([[1, -1.5]]), ten_head, u, fp([[1, -0.5]]), ten_head)
    endpoints = (nonzero, zero, two_roots, irrational, cancellation, refusal)

    return {
        name: Case(SegmentID("c4-synthetic", "controls", 0, i, 0, 1), *params)
        for i, (name, params) in enumerate(zip(CASES, endpoints, strict=True))
    }


def rank_groups(
    rows: Iterable[tuple[str, int, EventID]], *, salt: str, limit: int
) -> dict[str, int]:
    """Apply one premeasurement cap to all CE labels in each dataset/split/seed."""
    groups: dict[tuple[str, str, int], list[EventID]] = defaultdict(list)
    seen: set[str] = set()

    for loss, _label, event in rows:
        if loss != LOSS:
            raise ValueError("only cross_entropy events belong to this study")
        if event.key in seen:
            raise ValueError("duplicate geometric ID across groups")

        seen.add(event.key)
        seg = event.segment
        groups[(seg.dataset, seg.split, seg.seed)].append(event)

    return {
        item.key: rank
        for ids in groups.values()
        for rank, item in enumerate(rank_for_seed(ids, salt=salt, limit=limit), 1)
    }
