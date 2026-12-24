"""Independent full-side controls at the *same* exact segment root."""

import json
import math
from dataclasses import replace
from fractions import Fraction as F

import pytest
import torch
from block_cases import ce, fp, rectangular_case
from torch import Tensor

from relu_jump.events import schema
from relu_jump.events.detection import scan_segment

# isort: split

from relu_jump.hessian.analytic import predict_jump
from relu_jump.hessian.bridge import PredictionUnresolved, measure_event
from relu_jump.hessian.numeric import NumericalUnresolved
from relu_jump.hessian.reference import boundary_blocks


def record(
    x: Tensor, u0: Tensor, v0: Tensor, u1: Tensor, v1: Tensor
) -> schema.EventRecord:
    """Build a replayable record from an eligible segment with fixed provenance."""

    scan = scan_segment(x, u0, v0, u1, v1)
    assert scan.status == "eligible"
    sha = "0" * 64
    source = schema.Provenance(sha, sha, sha, sha, sha, sha, sha, "3.12", "test")

    segment = schema.SegmentID("synthetic", "test", 1, 0, 0, 1)

    tolerance = schema.MeasurementTolerances()

    return scan.to_record(
        segment, phase="pilot", provenance=source, measurement=tolerance
    )


def irrational():
    """Supply a quadratic-root crossing with changing hidden layers and readout."""
    x, u0, u1 = fp([0.5]), fp([[0, 0.25]]), fp([[0, 1.25]])
    v0, v1 = fp([[-0.25, -0.4375], [1, 0]]), fp([[0.75, -0.4375], [1, 0]])
    a0, a1 = fp([[1, 0.5, -0.5]]), fp([[2, 0.5, 0]])
    return x, u0, v0, a0, u1, v1, a1


def loss(z: Tensor) -> Tensor:
    """Sum a linear term and half the squared logits."""
    return (z + 0.5 * z.square()).sum()


@pytest.mark.parametrize("reverse", [False, True])
def test_irrational_two_complete_limits_changing_head(reverse: bool) -> None:
    """Both segment orientations recover physical limits at a quadratic root."""
    x, u0, v0, a0, u1, v1, a1 = irrational()
    if reverse:
        u0, v0, a0, u1, v1, a1 = u1, v1, a1, u0, v0, a0

    event = record(x, u0, v0, u1, v1)
    assert isinstance(event.exact_time, schema.QuadraticTime)
    if not reverse:
        assert event.branches.boundary_residual > 0
    out = measure_event(x, u0, v0, a0, u1, v1, a1, event, loss)

    json.dumps(out.diagnostics, allow_nan=False)
    assert out.diagnostics["exact_time"] == event.to_dict()["exact_time"]
    assert (
        out.diagnostics["method"] and out.diagnostics["event_key"] == event.event_id.key
    )

    t = math.sqrt(0.5)
    h, w, q = t + 0.25, t - 0.25, 1 + t
    p = 1 + 0.5 * h - 0.5 + 0.5 * t
    xb = fp([0.5, 1])

    for on, side in ((1, out.reference.active), (0, out.reference.inactive)):
        ju = (on * q * w + 0.5) * xb
        jv = fp([on * q * h, on * q, 0.5 * h, 0.5])
        g = torch.outer(ju, jv)
        hh = g + p * torch.outer(xb, fp([on * q, 0, 0.5, 0]))

        torch.testing.assert_close(side.g_uv, g, rtol=0, atol=2e-15)
        torch.testing.assert_close(side.h_uv, hh, rtol=0, atol=2e-15)
    pred = out.prediction
    assert pred.alpha.item() == pytest.approx(p * q, abs=1e-15)
    torch.testing.assert_close(pred.residual, p * torch.outer(xb, fp([q, 0, 0, 0])))

    for known, pred_slice in (
        (out.reference.delta_g, pred.delta_g_bw),
        (out.reference.delta_h, pred.delta_h_bw),
    ):
        torch.testing.assert_close(out.reference.bias_weight_slice(known), pred_slice)

    print(
        f"reverse={reverse} alpha={pred.alpha.item():.16g} "
        f"H+={out.reference.active.h_uv.tolist()} "
        f"G+={out.reference.active.g_uv.tolist()}"
    )


def test_dyadic_full_rectangular_network_matches_direct_differentiation() -> None:
    """Midpoint replay matches independently measured rectangular boundary blocks."""
    x, u, v, a, j = rectangular_case()
    left, right = v.clone(), v.clone()
    left[j, -1] -= 0.25
    right[j, -1] += 0.25

    event = record(x, u, left, u, right)
    out = measure_event(x, u, left, a - 0.125, u, right, a + 0.125, event, ce)
    ref, pred = boundary_blocks(x, u, v, a, ce, j), predict_jump(x, u, v, a, ce, j)

    for got, want in (
        (out.reference.active, ref.active),
        (out.reference.inactive, ref.inactive),
    ):
        torch.testing.assert_close(got.h_uv, want.h_uv, rtol=0, atol=1e-14)

        torch.testing.assert_close(got.g_uv, want.g_uv, rtol=0, atol=1e-14)
    for key in ("alpha", "residual", "delta_h_bw", "delta_g_bw"):
        torch.testing.assert_close(
            getattr(out.prediction, key), getattr(pred, key), rtol=0, atol=0
        )


@pytest.mark.parametrize("tamper", ["segment", "time", "direction", "mask", "probe"])
def test_forged_geometry_not_a_measurement(tamper: str) -> None:
    """Altered segment identity or branch geometry prevents event measurement."""
    x, u0, v0, a0, u1, v1, a1 = irrational()
    e = record(x, u0, v0, u1, v1)
    b = e.branches

    if tamper == "segment":
        u0[0, 0] = -0.0

    elif tamper == "time":
        e = replace(e, exact_time=F(e.event_id.fraction))

    elif tamper == "direction":
        branches = replace(b, left_v=b.right_v, right_v=b.left_v)

        e = replace(
            e,
            branches=branches,
            direction="active-to-inactive",
        )

    elif tamper == "mask":
        e = replace(e, branches=replace(b, u_mask=(False,)))

    else:
        e = replace(
            e,
            branches=replace(b, left_probes=(b.left_probes[0] / 2, *b.left_probes[1:])),
        )

    with pytest.raises(ValueError):
        measure_event(x, u0, v0, a0, u1, v1, a1, e, loss)


def test_3_times_two_to_51_checks_forward_precision() -> None:
    """Inaccurate first-layer cancellation is refused before block measurement."""
    x, w = fp([1 + 2**-52]), 3 * 2**51
    u, a = fp([[w, -w], [w, -w]]), fp([[1, 0]])
    left, right = fp([[1, -1, -1]]), fp([[1, -1, 1]])
    e = record(x, u, left, u, right)

    with pytest.raises(NumericalUnresolved, match="U preactivation"):
        measure_event(x, u, left, a, u, right, a, e, loss)


@pytest.mark.parametrize(
    "n,ok", [(32, True), (485, True), (486, False), (2**58, False)]
)
def test_contraction_budget_on_replayed_event(n: int, ok: bool) -> None:
    """Replayed cancelling paths pass or fail the backward contraction budget."""
    x, u = fp([0]), fp([[0, 1]])

    left = fp([[8, -9], [n, -n + 128], [-n, n + 128]])
    right = left.clone()
    right[0, -1] += 2
    a = fp([[1, 1, 1, -256], [0, 0, 0, 0]])
    e = record(x, u, left, u, right)

    if not ok:
        with pytest.raises(NumericalUnresolved, match="backward contraction"):
            measure_event(x, u, left, a, u, right, a, e, ce)
        return
    out = measure_event(x, u, left, a, u, right, a, e, ce)

    torch.testing.assert_close(out.reference.delta_g[1], fp([2] * 6))
    torch.testing.assert_close(out.reference.delta_h[1], fp([2.5, 2, 2, 2, 2, 2]))

    print(
        f"n={n} G={out.reference.delta_g[1].tolist()} "
        f"H={out.reference.delta_h[1].tolist()}"
    )


def test_nondyadic_rational_and_grad_context() -> None:
    """Root replay enables gradients locally and rejects inference mode."""
    x, u = fp([0]), fp([[0, 1]])
    v0, v1 = fp([[1, -2]]), fp([[2, 0]])
    a0, a1 = fp([[1, 0]]), fp([[1, 1]])
    e = record(x, u, v0, u, v1)

    assert e.exact_time == F(1, 3)
    with torch.no_grad():
        out = measure_event(x, u, v0, a0, u, v1, a1, e, loss)
    assert not out.diagnostics["forward_audited"]
    assert out.diagnostics["common_logits"] == [float(F(1, 3))]

    torch.testing.assert_close(out.reference.active.g_uv, fp([[0, 0], [4 / 3, 4 / 3]]))
    torch.testing.assert_close(out.reference.active.h_uv, fp([[0, 0], [8 / 3, 4 / 3]]))
    with torch.inference_mode(), pytest.raises(ValueError, match="inference mode"):
        measure_event(x, u, v0, a0, u, v1, a1, e, loss)


def test_rounded_head_must_not_erase_exact_contrast() -> None:
    """A lost readout contrast leaves both full blocks available for inspection."""
    x, u0, v0, a0, u1, v1, a1 = irrational()

    other = fp([[1 + math.sqrt(0.5), 0, 0]])
    a0, a1 = torch.cat((a0, other)), torch.cat((a1, other))

    with pytest.raises(PredictionUnresolved, match="exact-root contraction") as refusal:
        measure_event(
            x, u0, v0, a0, u1, v1, a1, record(x, u0, v0, u1, v1), lambda z: z[0] - z[1]
        )
    assert refusal.value.reference.active.h_uv.shape == (u0.numel(), v0.numel())

    assert refusal.value.diagnostics["forward_audited"] is False


def test_underresolved_algebraic_head_coefficient_not_zeroed() -> None:
    """Underflow of a nonzero readout coefficient makes the result unresolved."""
    x, u0, v0, a0, u1, v1, a1 = irrational()
    a0[0, 0], a1[0, 0] = 0.0, 2.0**-1074
    e = record(x, u0, v0, u1, v1)

    with pytest.raises(
        NumericalUnresolved, match="head weights loses sign or relative"
    ):
        measure_event(x, u0, v0, a0, u1, v1, a1, e, loss)


def test_single_switch_keeps_two_active_rows_and_nonzero_incoming_weights() -> None:
    """A single gate with two live inputs retains two residual singular directions."""
    x, u = fp([1]), fp([[1, 0], [0, 2]])
    v, a = fp([[2, -1, 0]]), fp([[1, 0], [-1, 0]])
    left, right = v.clone(), v.clone()
    left[0, -1], right[0, -1] = -0.5, 0.5

    event = record(x, u, left, u, right)
    result = measure_event(x, u, left, a, u, right, a, event, ce)
    expected = fp([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]])

    assert event.branches.u_mask == (True, True)
    assert v[0, :-1].count_nonzero() == 2
    torch.testing.assert_close(result.reference.residual, expected)
    torch.testing.assert_close(result.prediction.residual, expected)

    singular = torch.linalg.svdvals(result.reference.residual)
    torch.testing.assert_close(singular[:2], fp([math.sqrt(2)] * 2))
    assert singular[2] == 0


def test_budget_diagnostic_keeps_the_live_differentiator(monkeypatch):
    """Budget diagnostics inspect live branches without replacing differentiation."""
    from relu_jump.diagnostics import error_budget
    from relu_jump.hessian import bridge

    x, u0, v0, a0, u1, v1, a1 = irrational()
    event = record(x, u0, v0, u1, v1)
    differentiate = bridge._differentiate
    original = error_budget.snapshot

    def observe(*args):
        """Assert the differentiator is unchanged before taking a budget snapshot."""
        assert bridge._differentiate is differentiate
        return original(*args)

    monkeypatch.setattr(error_budget, "snapshot", observe)
    endpoints = (u0, v0, a0), (u1, v1, a1)
    result = error_budget.spectrum_filter(event, x, *endpoints, torch.tensor([0]), None)
    assert result["active"]["live"] == 2
    assert result["inactive"]["live"] == 1
