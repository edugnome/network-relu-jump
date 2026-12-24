"""Check exact dyadic geometry independently of rounded ordinary witnesses."""

from dataclasses import replace
from fractions import Fraction as F

import pytest
import torch

from relu_jump.events import schema
from relu_jump.events.detection import scan_segment


def fp(values):
    """Construct binary64 endpoint fixtures with explicitly controlled values."""
    return torch.tensor(values, dtype=torch.float64)


def traversal(inputs, reverse):
    """Reverse both optimizer endpoints without altering the fixed input."""
    x, u0, v0, u1, v1 = inputs
    return (x, u1, v1, u0, v0) if reverse else inputs


def line(start, stop, scale=1.0):
    """Realize a scaled affine V bias with a constant active first layer."""
    u = fp([[0, 1]])
    return fp([0]), u, fp([[0, start * scale]]), u, fp([[0, stop * scale]])


def record(scan):
    """Bind a resolved scan to complete fixture identity and analysis policy."""
    h = "1" * 64
    source = schema.Provenance(h, h, h, h, h, h, h, "3.12", "2.12")
    segment = schema.SegmentID("fixture", "test", 1, 0, 4, 5)
    policy = schema.MeasurementTolerances()

    return scan.to_record(segment, phase="pilot", provenance=source, measurement=policy)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scale,value_atol", [(1.0, 0.001), (2.0**-30, 1e-12)])
def test_rounding_cannot_move_a_root_out_of_the_endpoint_band(
    reverse, scale, value_atol
):
    """The exact endpoint distance decides eligibility before rounding."""

    distance = F(1, 10001000000000)
    tol = schema.SearchTolerances(time_atol=1e-13, value_atol=value_atol)
    assert distance < F(tol.time_atol) < 1 - float(1 - distance)

    inputs = traversal(line(-10000999999999, 1, scale), reverse)
    scan = scan_segment(*inputs, tolerances=tol)
    assert len(scan.roots) == 1 and scan.roots[0].kind == "simple"
    assert scan.status == "unresolved"
    assert [i.detail for i in scan.issues] == ["near_endpoint"]

    with pytest.raises(ValueError):
        record(scan)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scale", [1.0, 2.0**-28])
def test_exact_endpoint_distance_and_rounded_witness(reverse, scale):
    """Root clearance and the FP64 residual constrain different quantities."""
    distance = F(1, 999999999999)
    tol = schema.SearchTolerances()

    assert 1 - float(1 - distance) < F(tol.time_atol) < distance
    inputs = traversal(line(-1, 999999999998, scale), reverse)
    scan = scan_segment(*inputs)
    time = 1 - distance if reverse else distance
    assert [r.fraction for r in scan.roots] == [float(time)]

    if reverse and scale == 1.0:
        assert scan.status == "unresolved"
        assert [i.detail for i in scan.issues] == ["ordinary_boundary_residual"]
        with pytest.raises(ValueError):
            record(scan)

    else:
        assert scan.status == "eligible"
        row = record(scan)
        row.verify_arrays(*inputs)
        assert row.to_dict()["exact_time"] == {"rational": str(time)}

        direction = "active-to-inactive" if reverse else "inactive-to-active"
        assert row.direction == direction
        assert row.orientation == "active-minus-inactive"


def test_geometrically_interior_root_may_lack_distinct_fp64_probe_coordinates():
    """Adjacent floats can leave too little room to probe an interior root."""
    inputs = line(-(2**52 - 1), 1)
    tol = schema.SearchTolerances(time_atol=0, value_atol=0)
    scan = scan_segment(*inputs, tolerances=tol)
    assert scan.roots[0].exact_time == F(2**52 - 1, 2**52)

    assert scan.status == "unresolved"
    assert [i.detail for i in scan.issues] == ["ordinary_probe_coordinates"]
    with pytest.raises(ValueError):
        record(scan)

    assert scan_segment(*traversal(inputs, True), tolerances=tol).status == "eligible"


def polynomials(rows):
    """Realize quadratics with a controllable sub-ulp constant perturbation."""
    eps = 2.0**-40
    x, u0, u1 = fp([0]), fp([[0, 1], [0, eps]]), fp([[0, 2], [0, eps]])

    v0 = fp([[0, sign * eps, c] for a, b, c, sign in rows])
    v1 = fp([[a, sign * eps, c + b - a] for a, b, c, sign in rows])
    return x, u0, v0, u1, v1


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_closed_endpoint_band_irrational_subulp_neighbors_and_exact_equality(
    reverse, sign
):
    """The endpoint exclusion band includes equality, even at sub-ulp scales."""

    inputs = traversal(polynomials([(1, 0, -1 / 16, sign)]), reverse)
    tol = schema.SearchTolerances(time_atol=0.25, value_atol=1e-13)
    scan = scan_segment(*inputs, tolerances=tol)
    assert [r.fraction for r in scan.roots] == [0.75 if reverse else 0.25]

    if sign < 0:
        assert scan.status == "eligible"
        row = record(scan)

        assert row.to_dict()["exact_time"] == {
            "center": "1" if reverse else "0",
            "radical": str(F(1, 16) + F(1, 2**80)),
            "side": -1 if reverse else 1,
        }

        with pytest.raises(ValueError):
            replace(row, exact_time=F(row.event_id.fraction))
    else:
        assert scan.status == "unresolved"
        assert [i.detail for i in scan.issues] == ["near_endpoint"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sign", [-1, 0, 1])
@pytest.mark.parametrize("kind", ["rational", "mixed", "irrational"])
def test_distance_between_roots_is_exact_in_both_directions(kind, sign, reverse):
    """Rational and irrational roots obey the same exact separation rule."""

    if kind == "irrational":
        rows = [(1, 0, -1 / 8, 0), (1, -1 / 4, 1 / 64 - 1 / 8, sign)]
        gap = 0.125
    else:
        a, b, c = (0, 1, -5 / 8) if kind == "rational" else (1, 0, -((5 / 8) ** 2))

        rows = [(0, 1, -3 / 8, 0), (a, b, c, sign)]
        gap = 0.25

    inputs = traversal(polynomials(rows), reverse)
    tol = schema.SearchTolerances(time_atol=gap, value_atol=1e-13)
    scan = scan_segment(*inputs, tolerances=tol)
    assert len(scan.roots) == 2 and "multiple_roots" in scan.reasons

    assert [i.detail for i in scan.issues] == (
        ["unseparated_roots"] if sign >= 0 else []
    )
    assert scan.status == ("unresolved" if sign >= 0 else "multiple_roots")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("second", [1, 3])
def test_subulp_gap_between_irrationals_with_different_shifted_centers(reverse, second):
    """A shifted radical retains gaps smaller than one floating-point spacing."""
    rows = [(1, 0, -((3 / 8) ** 2), -1), (1, 1 / 4, 1 / 64 - (3 / 4) ** 2, -second)]
    inputs = traversal(polynomials(rows), reverse)

    tol = schema.SearchTolerances(time_atol=0.25, value_atol=1e-13)
    scan = scan_segment(*inputs, tolerances=tol)
    assert [r.fraction for r in scan.roots] == [0.375, 0.625]

    assert [i.detail for i in scan.issues] == (
        ["unseparated_roots"] if second == 1 else []
    )
    assert "multiple_roots" in scan.reasons


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_order_when_several_distinct_irrational_roots_round_together(reverse):
    """Exact ordering separates rounded ties from coincident roots."""
    rows = [(1, 0, -1 / 8, -1), (1, 0, -1 / 8, 1), (1, 0, -1 / 8, -1)]
    inputs = traversal(polynomials(rows), reverse)
    tol = schema.SearchTolerances(time_atol=0, value_atol=1e-13)

    scan = scan_segment(*inputs, tolerances=tol)
    assert len({r.fraction for r in scan.roots}) == 1
    assert scan.reasons == ("coincident", "multiple_roots") and not scan.issues
    assert [r.neuron for r in scan.roots] == ([0, 2, 1] if reverse else [1, 0, 2])
