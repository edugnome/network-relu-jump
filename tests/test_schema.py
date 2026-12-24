"""Check canonical event serialization, validation, and byte-addressed identity."""

import hashlib
import json
import tomllib
from dataclasses import replace
from fractions import Fraction as F

# isort: split
from pathlib import Path
from typing import Literal

import pytest
import torch

from relu_jump.events import schema


def record_arrays():
    """Supply replay arrays for a single bias-driven V crossing."""
    x = torch.zeros(2, dtype=torch.float64)
    u = torch.tensor([[0, 0, 0.125], [0, 0, -1]], dtype=torch.float64)
    v0 = torch.tensor([[0, 0, 1], [0, 0, 0.5], [0, 0, -1]], dtype=torch.float64)

    v1 = v0.clone()
    v1[1, -1] = -0.5
    return x, u, v0, u, v1


def record():
    """Build a complete immutable crossing record with explicit coordinate axes."""
    segment = schema.SegmentID("synthetic", "test", 101, 3, 9, 10)
    h = hashlib.sha256(b"fixture").hexdigest()
    provenance = schema.Provenance(h, h, h, h, h, h, h, "3.12", "2.12")
    phase: schema.Phase = "pilot"

    masks = (True, False), (True, True, False), (True, False, False)
    left, right = (0.25, 0.375, 0.4375), (0.75, 0.625, 0.5625)
    branches = schema.BranchEvidence(*masks, left, right, 0.125, 0.0)

    identity = schema.EventID(segment, 0.5, "V", 1)
    coordinates = schema.Coordinates.row_major((2, 3), (3, 3))
    context = identity, phase, coordinates, provenance
    policy = schema.SearchTolerances(), schema.MeasurementTolerances()

    orientation: Literal["active-minus-inactive"] = "active-minus-inactive"
    direction: schema.Direction = "active-to-inactive"
    digest = schema.arrays_sha(*record_arrays())
    crossing = orientation, direction, branches, digest

    arguments = context + policy + crossing
    return schema.EventRecord(*arguments, exact_time=F(1, 2))


def test_json_carries_replay_identity_coordinates_and_distinct_operators(tmp_path):
    """A JSON round trip preserves replay data and both coordinate layouts."""
    r = record()
    path = schema.save_new(r, tmp_path)
    obj = json.loads(path.read_bytes())

    assert obj["schema_version"] == 2
    assert obj["exact_time"] == {"rational": "1/2"}

    assert obj["event_key"] == r.event_id.key
    assert obj["segment_arrays_sha256"] == schema.arrays_sha(*record_arrays())
    r.verify_arrays(*record_arrays())
    assert obj["event_id"]["segment"]["step_after"] == 10

    assert obj["orientation"] == "active-minus-inactive"
    assert obj["direction"] == "active-to-inactive"
    assert obj["dtype"] == "float64" and obj["device"] == "cpu"

    assert obj["coordinates"]["flatten"] == "row-major-bias-last"
    assert obj["coordinates"]["v_bias"] == [2, 5, 8]
    assert obj["coordinates"]["u_weights"] == [0, 1, 3, 4]

    assert obj["operators"]["delta_h_minus_g_uv"] == {
        "rows_u": list(range(6)),
        "cols_v": list(range(9)),
        "status": "not_measured",
    }

    assert obj["operators"]["delta_h_bw"] == {
        "rows_u": [2, 5],
        "cols_v": [3, 4],
        "status": "not_measured",
    }

    after = r.provenance.snapshot_after_sha256
    assert obj["provenance"]["snapshot_after_sha256"] == after
    assert obj["measurement"]["matrix_rtol"] == 1e-7
    assert obj["branches"]["other_margin"] == 0.125

    assert r.event_id.key == record().event_id.key
    assert r.event_id.key != replace(r.event_id, fraction=0.5000000000000001).key
    other_seed = replace(r.event_id.segment, seed=102)
    assert r.event_id.key != replace(r.event_id, segment=other_seed).key


def test_event_key_retains_canonical_fp64_identity():
    """A binary64 event coordinate has one canonical hexadecimal spelling."""
    golden = "e9739d9abe1362025a45288bf8968f23cc4908e62fadf5f38a6e71e00319611f"
    assert record().event_id.key == golden


_PRECEDENCE_METADATA = (
    ({"phase": "invalid", "residual_status": "invalid"}, "phase and"),
    ({"segment_arrays_sha256": "invalid", "residual_status": "invalid"}, "digest"),
)

_PRECEDENCE_EVIDENCE = (
    ({"residual_status": "invalid", "exact_time": 0.5}, "measurement status"),
    ({"direction": "inactive-to-active", "exact_time": 0.5}, "direction"),
)


@pytest.mark.parametrize("changes,message", _PRECEDENCE_METADATA + _PRECEDENCE_EVIDENCE)
def test_record_failure_precedence(changes, message):
    """Invalid metadata takes precedence over malformed branch evidence."""
    with pytest.raises(ValueError, match=message):
        replace(record(), **changes)


def test_event_record_cannot_be_overwritten(tmp_path):
    """Reusing an event key leaves the original record intact."""
    r = replace(record(), residual_status="numerical_zero", slice_status="unresolved")
    path = schema.save_new(r, tmp_path)
    before = path.read_bytes()
    obj = json.loads(before)

    assert obj["operators"]["delta_h_minus_g_uv"]["status"] == "numerical_zero"
    assert obj["operators"]["delta_h_bw"]["status"] == "unresolved"

    with pytest.raises(FileExistsError):
        schema.save_new(
            replace(r, phase="confirm", residual_status="resolved"), tmp_path
        )

    assert path.read_bytes() == before


_INVALID_SEGMENT = (
    lambda r: replace(r.event_id.segment, dataset=""),
    lambda r: replace(r.event_id.segment, step_after=11),
    lambda r: replace(r.event_id.segment, example=True),
)

_INVALID_EVENT = (
    lambda r: replace(r.event_id, fraction=float("nan")),
    lambda r: replace(r.event_id, layer=""),
    lambda r: replace(r, event_id=replace(r.event_id, neuron=3)),
)

_INVALID_TIME = (
    lambda r: replace(r, exact_time=0.5),
    lambda r: replace(r, exact_time=F(3, 8)),
)

_INVALID_IDENTITY = (
    lambda r: replace(r.provenance, protocol_sha256="local.txt"),
    lambda r: replace(r, segment_arrays_sha256="manual-filename"),
)

_INVALID_ORIENTATION = (
    lambda r: replace(r, orientation="traversal"),
    lambda r: replace(r, direction="inactive-to-active"),
)

_INVALID_COORDINATES = (
    lambda r: replace(r.coordinates, v_bias=(2, 5, 7)),
    lambda r: schema.Coordinates.row_major((2, 3), (3, 2)),
)

_INVALID_MASKS = (
    lambda r: replace(r, branches=replace(r.branches, left_v=(True, True, True))),
    lambda r: replace(r, branches=replace(r.branches, u_mask=(1, False))),
)

_INVALID_PROBES = (
    lambda r: replace(r, branches=replace(r.branches, left_probes=(0.25, 0.25, 0.25))),
    lambda r: replace(r, branches=replace(r.branches, right_probes=(0.75,))),
)

_INVALID_MARGINS = (
    lambda r: replace(r, branches=replace(r.branches, other_margin=0.0)),
    lambda r: replace(r, branches=replace(r.branches, boundary_residual=1.0)),
)

_INVALID_POLICY = (
    lambda r: replace(r.search, time_atol=-1e-4),
    lambda r: replace(r.measurement, denominator_atol=float("inf")),
    lambda r: replace(r, residual_status="zero_or_unresolved"),
)

_INVALID_STRUCTURE = (
    _INVALID_SEGMENT + _INVALID_EVENT + _INVALID_TIME + _INVALID_IDENTITY
)

_INVALID_GEOMETRY = _INVALID_ORIENTATION + _INVALID_COORDINATES + _INVALID_MASKS
_INVALID_EVIDENCE = _INVALID_PROBES + _INVALID_MARGINS + _INVALID_POLICY
_INVALID_RECORDS = _INVALID_STRUCTURE + _INVALID_GEOMETRY + _INVALID_EVIDENCE


@pytest.mark.parametrize("modify", _INVALID_RECORDS)
def test_incomplete_or_inconsistent_record_is_rejected(modify):
    """Missing identity, geometry or branch data invalidates an event."""
    with pytest.raises((ValueError, TypeError)):
        modify(record())


def test_empty_input_is_outside_coordinate_schema():
    """The first layer requires a positive input dimension."""
    with pytest.raises(ValueError):
        schema.Coordinates.row_major((1, 1), (1, 2))


def test_search_parameters_match_the_measurement_protocol():
    """Default search margins agree with the recorded settings."""
    data = Path(__file__).resolve().parents[1] / "results"
    protocol = json.loads((data / "protocol.json").read_bytes())
    assert schema.SearchTolerances(**protocol["search"]) == schema.SearchTolerances()
    assert protocol["response"]["orientation"] == "active-minus-inactive"


def test_synthetic_and_training_configuration_contracts():
    """Synthetic and training cases share search and measurement tolerances."""
    root = Path(__file__).resolve().parents[1]

    smoke = tomllib.loads((root / "src/relu_jump/config/smoke.toml").read_text())
    confirm = tomllib.loads((root / "tests/fixtures/confirm.toml").read_text())

    assert (smoke["phase"], confirm["phase"]) == ("pilot", "confirm")
    for config in (smoke, confirm):
        assert config["protocol_status"] == "fixed"
        assert schema.SearchTolerances(**config["search"]) == schema.SearchTolerances()

        measurement = schema.MeasurementTolerances(**config["measurement"])
        assert measurement == schema.MeasurementTolerances()

    assert not confirm["run_enabled"]
    assert confirm["cohorts"]["digits"]["seeds"] == list(range(101, 111))
    assert confirm["cohorts"]["fashion_mnist"]["seeds"] == list(range(201, 211))
    assert confirm["selection"]["max_per_seed"] == 12
    assert confirm["selection"]["hash_salt"]


def fixture_arrays():
    """Supply signed-zero and matrix fixtures for canonical byte-digest checks."""
    x = torch.tensor([-0.0, 1.5], dtype=torch.float64)
    u = torch.tensor([[1, 2, 3], [-4, 5, 6]], dtype=torch.float64)
    v = torch.tensor([[7, 8, -9]], dtype=torch.float64)
    return x, u, v, u + 1.0, v - 1.0


def test_canonical_arrays_sha_matches_numpy_golden_and_ignores_layout():
    """Digests preserve shape, order and signed zero across different strides."""
    x, u, v, u1, v1 = fixture_arrays()
    golden = "b988413c75f1a00f4a62a5f85dbd057ddd6a6b286967e2629eeb6b0feb61131a"
    assert schema.arrays_sha(x, u, v, u1, v1) == golden
    strided = u.T.contiguous().T

    assert not strided.is_contiguous()
    assert schema.arrays_sha(x, strided, v, u1, v1) == golden
    assert schema.arrays_sha(x, u.flatten(), v, u1, v1) != golden
    assert schema.arrays_sha(x, u1, v, u, v1) != golden
    assert schema.arrays_sha(x.abs(), u, v, u1, v1) != golden

    with pytest.raises(TypeError):
        schema.arrays_sha(x.float())
