"""Check root inventories, ordinary branch witnesses, and event selection identity."""

import math
from dataclasses import replace
from typing import Any

import pytest
import torch

from relu_jump.events import schema
from relu_jump.events.detection import rank_for_seed, scan_segment


def fp(data):
    """Construct explicit CPU binary64 tensors without implicit detector casts."""
    return torch.tensor(data, dtype=torch.float64, device="cpu")


def provenance():
    """Supply complete synthetic provenance for event-record construction."""
    digest = "0" * 64
    return schema.Provenance(
        digest, digest, digest, digest, digest, digest, digest, "3.12", "2.12"
    )


def as_record(result, segment):
    """Attach fixture provenance and measurement policy to an eligible scan."""
    source = provenance()
    policy = schema.MeasurementTolerances()

    return result.to_record(
        segment, provenance=source, phase="pilot", measurement=policy
    )


def quadratic(a, b, c):
    """Realize a*t² + b*t + c as a bias-augmented second-layer preactivation."""
    return fp([0]), fp([[0, 1]]), fp([[0, c]]), fp([[0, 2]]), fp([[a, c + (b - a)]])


def test_equal_endpoint_signs_preserve_both_simple_internal_roots():
    """One quadratic crosses zero twice despite equal signs at both ends."""
    result = scan_segment(*quadratic(1.0, -1.0, 0.1875))
    assert result.status == "multiple_roots"
    assert result.branches is None

    assert [(r.layer, r.neuron, r.fraction, r.kind) for r in result.roots] == [
        ("V", 0, 0.25, "simple"),
        ("V", 0, 0.75, "simple"),
    ]


_QUADRATICS = (
    ((1.0, -1.0, 0.25), "touch", [0.5]),
    ((1.0, 0.0, -0.5), "eligible", [math.sqrt(0.5)]),
)

type RootCase = tuple[tuple[float, float, float], str, list[float]]

_CONSTANTS: tuple[RootCase, ...] = (
    ((0.0, 0.0, 1.0), "no_event", []),
    ((0.0, 0.0, 0.0), "unresolved", []),
    ((0.0, 0.0, 1e-20), "unresolved", []),
)

_LINES = (
    ((0.0, 1.0, -0.5), "eligible", [0.5]),
    ((0.0, 1.0, 0.0), "boundary", [0.0]),
    ((0.0, 1.0, -1.0), "boundary", [1.0]),
)


@pytest.mark.parametrize("abc,status,roots", _QUADRATICS + _CONSTANTS + _LINES)
def test_degree_reductions_boundaries_and_tangencies(abc, status, roots):
    """Linear and constant cases retain their own root classifications."""
    result = scan_segment(*quadratic(*abc))
    assert result.status == status
    assert [r.fraction for r in result.roots] == pytest.approx(roots)

    if status == "unresolved":
        assert result.issues


def test_all_first_layer_cells_are_searched_including_after_a_kink():
    """A first-layer kink splits the search before a later second-layer zero."""
    result = scan_segment(
        fp([1]), fp([[1, -1.5]]), fp([[1, -0.25]]), fp([[2, -1.5]]), fp([[1, -0.25]])
    )

    assert "first_layer_root" in result.reasons and result.status != "eligible"
    assert [(r.layer, r.fraction) for r in result.roots] == [("U", 0.5), ("V", 0.75)]


def test_coincident_root_at_first_layer_knot_counted_once_per_neuron():
    """Adjacent closed cells share a single copy of each root at the knot."""
    result = scan_segment(
        fp([0]), fp([[0, -0.5]]), fp([[1, -0.5]]), fp([[0, 0.5]]), fp([[1, 0.5]])
    )

    assert result.status == "coincident"
    assert [(r.layer, r.fraction) for r in result.roots] == [("U", 0.5), ("V", 0.5)]


def test_overlapping_failures_keep_all_reasons_in_priority_order():
    """The primary exclusion leaves the other reasons in priority order."""
    x, u0, u1 = fp([0]), fp([[0, -0.5]]), fp([[0, 0.5]])
    v0, v1 = fp([[1, 0], [0, 0]]), fp([[1, 0], [0, 1]])
    result = scan_segment(x, u0, v0, u1, v1)
    assert result.status == "unresolved"

    expected = "unresolved", "coincident", "boundary", "first_layer_root"
    assert result.reasons == expected
    assert [issue.detail for issue in result.issues] == ["identically_zero"]
    assert result.branches is None


def test_distinguish_exact_shared_irrational_root_from_close_distinct_roots():
    """Distinct irrational roots can be too close to resolve without coinciding."""
    x, u0, v0, u1, v1 = quadratic(1.0, 0.0, -0.5)
    result = scan_segment(x, u0, torch.cat((v0, -2 * v0)), u1, torch.cat((v1, -2 * v1)))
    assert result.status == "coincident" and len(result.roots) == 2

    v0, v1 = fp([[0, -0.5], [0, -0.5 - 1e-13]]), fp([[0, 0.5], [0, 0.5 - 1e-13]])
    close = scan_segment(x, u0, v0, u1, v1)
    assert close.status == "unresolved" and "coincident" not in close.reasons
    assert len(close.roots) == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_branch_witness_uses_input_biases_every_neuron_and_shrinking_offsets(reverse):
    """Both traversal orders recover all gates on shrinking offsets."""
    x, u = fp([2, -1]), fp([[1, 1, 2], [0, 0, -1]])
    v0, v1 = fp([[0, 0, -2], [1, 100, -2]]), fp([[0, 0, -1], [1, -100, -4]])

    before, after = (v1, v0) if reverse else (v0, v1)
    result = scan_segment(x, u, before, u, after)
    assert result.status == "eligible"
    segment = schema.SegmentID("fixture", "test", 101, 2, 4, 5)

    record = as_record(result, segment)

    direction = "inactive-to-active" if reverse else "active-to-inactive"
    assert record.event_id == schema.EventID(segment, 0.5, "V", 1)
    assert record.direction == direction
    assert record.orientation == "active-minus-inactive"

    b = record.branches
    assert b.u_mask == (True, False)
    assert b.left_v == (False, direction == "active-to-inactive")
    assert b.right_v == (False, direction != "active-to-inactive")

    assert b.other_margin == pytest.approx(1.0)
    assert len(b.left_probes) == len(b.right_probes) >= 2
    probes = zip(b.left_probes, b.right_probes, strict=True)
    assert all(before < 0.5 < after for before, after in probes)

    assert b.left_probes[0] < b.left_probes[-1]
    assert b.right_probes[0] > b.right_probes[-1]


def test_hidden_small_quadratic_and_constant_are_never_an_absence_certificate():
    """Severe cancellation leaves the root search inconclusive."""
    x, u0, u1 = fp([0]), fp([[0, 1]] * 3), fp([[0, 2]] * 3)
    v0, v1 = fp([[0, 0, 0, -0.75]]), fp([[2**60, 1, -(2**60), -0.75]])
    lost_a = scan_segment(x, u0, v0, u1, v1)

    assert lost_a.status in ("eligible", "unresolved")
    assert lost_a.roots[0].fraction == 0.5

    tiny = 2.0**-600
    near = scan_segment(
        x, fp([[0, tiny]]), fp([[-tiny, 0]]), fp([[0, 1]]), fp([[1, 0]])
    )

    assert near.status == "unresolved" and len(near.roots) == 1
    assert 0.0 < near.roots[0].fraction < 1e-12


def test_subulp_quadratic_pair_is_not_reported_as_one_exact_tangency():
    """Two simple roots can round to the same float without forming a tangency."""
    tiny = 2.0**-600
    x, u0, u1 = fp([0]), fp([[0, 1], [0, tiny]]), fp([[0, 2], [0, tiny]])
    v0, v1 = fp([[0, -tiny, 0.25]]), fp([[1, -tiny, -1.75]])
    result = scan_segment(x, u0, v0, u1, v1)

    assert result.status == "unresolved" and len(result.roots) == 2
    assert all(r.kind == "simple" for r in result.roots)
    assert "coincident" not in result.reasons


def test_near_tangent_without_exact_root_is_not_accepted_as_safe_margin():
    """A positive minimum within the tolerance leaves the sign unresolved."""
    assert scan_segment(*quadratic(1, -1, 0.25 + 2**-42)).status == "unresolved"


def test_zero_first_layer_over_full_segment_and_nonfinite_fp64_probe_fail_closed():
    """A flat zero or an overflowing probe leaves the crossing unresolved."""
    zero = scan_segment(
        fp([0]), fp([[0, 0]]), fp([[0, -1]]), fp([[0, 0]]), fp([[0, 1]])
    )
    assert zero.status == "unresolved"

    over = scan_segment(
        fp([1e300]), fp([[1e300, 0]]), fp([[0, -1]]), fp([[1e300, 0]]), fp([[0, 1]])
    )
    assert over.status == "unresolved"


def test_empty_input_is_outside_detector_domain_even_with_matching_bias_only_u():
    """The input vector needs at least one feature in addition to the bias."""
    with pytest.raises(ValueError):
        scan_segment(fp([]), fp([[1]]), fp([[0, -1]]), fp([[1]]), fp([[0, 1]]))


def test_bad_shapes_dtype_device_and_nonfinite_inputs_do_not_enter_denominator():
    """Malformed endpoint tensors are rejected before the root search."""
    x, u0, v0, u1, v1 = quadratic(0, 1, -0.5)
    for bad in [x.float(), fp([[0]]), fp([float("nan")]), x.to("meta")]:
        with pytest.raises((ValueError, TypeError)):
            scan_segment(bad, u0, v0, u1, v1)

    with pytest.raises(ValueError):
        scan_segment(x, u0, v0, u1, fp([[0, 0, 1]]))
    unexpected: dict[str, Any] = {"alpha": 0}
    with pytest.raises(TypeError):
        scan_segment(x, u0, v0, u1, v1, **unexpected)


def test_hash_cap_is_per_seed_reproducible_and_has_no_effect_inputs():
    """Selection within a seed is order independent; mixed seeds are invalid."""
    segment = schema.SegmentID("synthetic", "test", 101, 0, 9, 10)
    ids = [schema.EventID(replace(segment, example=i), 0.5, "V", 0) for i in range(20)]
    chosen = rank_for_seed(ids, salt="test", limit=12)

    assert len(chosen) == 12
    assert rank_for_seed(reversed(ids), salt="test", limit=12) == chosen

    assert rank_for_seed(ids[:4], salt="test", limit=12) == rank_for_seed(
        ids[:4], salt="test", limit=4
    )

    other_seed = replace(ids[0], segment=replace(segment, seed=102))
    with pytest.raises(ValueError):
        rank_for_seed([*ids, other_seed], salt="test", limit=12)
    with pytest.raises(ValueError):
        rank_for_seed([ids[0], ids[0]], salt="test", limit=12)


def test_root_without_resolved_shrinking_branch_probes_has_no_event_record():
    """A recorded crossing requires distinct FP64 probes on both sides."""
    result = scan_segment(*quadratic(0, 8e-12, -4e-12))
    assert result.status == "unresolved" and result.roots[0].fraction == 0.5
    assert result.issues[0].detail == "ordinary_branch_mismatch"
    segment = schema.SegmentID("fixture", "test", 101, 0, 4, 5)

    with pytest.raises(ValueError):
        as_record(result, segment)


def test_scanned_input_and_both_optimizer_endpoints_are_bound_to_event_record():
    """Replay depends on the input and both endpoints, including biases."""
    inputs = quadratic(0, 1, -0.5)
    segment = schema.SegmentID("fixture", "test", 101, 0, 4, 5)
    row = as_record(scan_segment(*inputs), segment)

    assert row.segment_arrays_sha256 == schema.arrays_sha(*inputs)
    row.verify_arrays(*inputs)
    with pytest.raises(ValueError):
        row.verify_arrays(fp([3]), *inputs[1:])


def test_schema_agrees_with_scan_on_resolvable_distance_to_right_endpoint():
    """The right-endpoint gap survives conversion from a scan to a record."""
    tol = schema.SearchTolerances(time_atol=1e-13, value_atol=0.0)
    t = 1.0 - tol.time_atol
    assert 1.0 - t > tol.time_atol

    scan = scan_segment(*quadratic(0.0, 1.0, -t), tolerances=tol)
    assert scan.status == "eligible"

    segment = schema.SegmentID("fixture", "test", 1, 0, 0, 1)
    row = as_record(scan, segment)
    assert row.event_id.fraction == t


def test_detector_exports_the_event_schema():
    """The detector exposes the same event types and array digest as the schema."""
    from relu_jump.events.detection import EventRecord, SegmentID, arrays_sha

    assert EventRecord is schema.EventRecord
    assert SegmentID is schema.SegmentID
    assert arrays_sha(fp([1.5])) == schema.arrays_sha(fp([1.5]))
