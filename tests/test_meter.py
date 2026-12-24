"""Compare cross-entropy intervals with direct and synthetic derivatives."""

import math
import sys
from fractions import Fraction

import pytest
import torch

from relu_jump.events.detection import scan_segment
from relu_jump.events.schema import MeasurementTolerances, Provenance, SegmentID
from relu_jump.hessian import meter
from relu_jump.hessian.compact import prepare
from relu_jump.hessian.numeric import NumericalUnresolved

ENTRY_BLOCKS: tuple[str, ...] = ("h_active", "h_inactive", "g_active", "g_inactive")
ENTRY_BLOCKS += ("delta_h", "delta_g", "residual")


def fp(data):
    """Build float64 fixture tensors from scalar or row data."""
    return torch.tensor(data, dtype=torch.float64)


def ce_point(n=32, order=(0, 1, 2), *, shared=False):
    """Prepare a CE crossing with permutable opposing paths and optional sharing."""
    x, u = fp([0]), fp([[0, 1]])
    weights = (8, n, -n)
    j = order.index(0)

    v = fp([(weights[k], -weights[k] + (128 if k else 0)) for k in order])
    a = fp([[1, 1, 1, -256], [0, 0, 0, 0]])

    if shared:
        a[1] = fp([int(k != 0) for k in order] + [-256])

    before, after = v.clone(), v.clone()
    before[j, -1] -= 1
    after[j, -1] += 1

    scan = scan_segment(x, u, before, u, after)

    sha = "0" * 64
    identity = SegmentID("synthetic", "test", 1, 0, 0, 1)
    origin = Provenance(*(sha,) * 7, "3.12", "test")
    tol = MeasurementTolerances()

    record = scan.to_record(identity, phase="pilot", provenance=origin, measurement=tol)
    return prepare(x, u, before, a, u, after, a, record, 1)


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0)])
@pytest.mark.parametrize("n", [32, 2**58])
def test_signed_real_ce(n, order):
    """CE intervals recover signed blocks and identify actual FP64 entry failures."""
    p = ce_point(n, order)

    r = meter.measure(p)

    exact = 105**-0.5
    assert r["eta_source"] == "ce_interval" and r["eta_status"] == "resolved"
    assert r["eta_interval"][0] <= exact <= r["eta_interval"][1]
    assert r["eta_f"] == pytest.approx(exact, rel=1e-14)

    j = order.index(0)
    gp, gm = fp([[2.0] * 6]), fp([[0.0] * 6])
    hp, hm = gp.clone(), gm.clone()

    hp[0, ::2] += 0.5
    hm[0, ::2] += 0.5
    hm[0, 2 * j] = 0.0

    expected = dict(h_active=hp, g_active=gp, h_inactive=hm, g_inactive=gm)
    expected.update(delta_h=hp - hm, delta_g=gp - gm, residual=hp - hm - gp + gm)

    with pytest.warns(meter.compact.UncheckedFP64Warning):
        raw = meter.compact.direct(p)

    failed = any(
        not torch.allclose(raw[k], t, rtol=0, atol=1e-12) for k, t in expected.items()
    )
    # Cancellation depends on the order of the terms. Compare the signed blocks
    # for each permutation.

    assert (r["matrix_status"] == "checked_fp64") == (not failed)

    if n == 32:
        assert not failed
    if n == 2**58 and order == (0, 1, 2):
        assert failed

    for key, want in expected.items():
        torch.testing.assert_close(r["matrices"][key], want, rtol=0, atol=1e-12)

    assert set(r["block_checks"]) == set(expected)


def test_positive_common_mode_ce():
    """Shared readout paths permit a checked CE measurement with unchanged contrast."""
    # Both readouts contain identical large paths, zero at the common logits.
    r = meter.measure(ce_point(32, shared=True))
    assert r["matrix_status"] == "checked_fp64"
    torch.testing.assert_close(r["matrices"]["g_active"], fp([[2, 2, 0, 0, 0, 0]]))
    assert r["eta_f"] == pytest.approx(0.5 / math.hypot(2.5, 2.0))


def synthetic_gate(monkeypatch, *, eta=1.0, den=1.0, num=1.0, edit=None, refuse=False):
    """Exercise matrix admission using independently editable candidates and bounds."""
    f = Fraction(1)

    p = meter.compact.Point(
        fp([0]), (f,), ((f,),), ((f,),), (f,), (True,), (False,), 0, 0
    )

    raw = {k: fp([[1.0, 1e10]]) for k in meter.BLOCKS}
    raw["residual"] = fp([[num, 0.0]])
    raw["delta_h"] = fp([[den, 0.0]])
    sides = {k: (t.clone(), t.clone()) for k, t in raw.items()}

    cert = dict(eta_status="resolved" if eta is not None else "undefined", eta_f=eta)
    cert["eta_interval"] = (eta, eta) if eta is not None else None
    cert["reason"] = None if eta is not None else "zero denominator"
    cert["sides"] = sides

    if edit:
        edit(raw, cert)

    def direct(_):
        """Return edited blocks or raise a controlled arithmetic refusal."""
        if refuse:
            raise NumericalUnresolved("test arithmetic refusal")
        return raw

    monkeypatch.setattr(meter.compact, "direct", direct)
    monkeypatch.setattr(meter.precision, "enclose_ce", lambda _: cert)
    return meter.measure(p)


@pytest.mark.parametrize("key", ENTRY_BLOCKS)
def test_small_entry_not_hidden_by_neighbor(monkeypatch, key):
    """Entrywise admission detects a small error beside a much larger neighbor."""

    def edit(raw, cert):
        """Perturb one signed entry while leaving its certificate unchanged."""
        raw[key][0, 0] += 1e-4

    r = synthetic_gate(monkeypatch, edit=edit)
    assert r["matrix_status"] == "ce_interval_fallback"
    assert r["eta_status"] == "resolved" and r["eta_f"] == 1.0
    assert r["matrices"][key][0, 0] == 1.0 and r["matrix_reason"]
    assert "not_established" in r["t1_validation"]


def test_wide_interval_enclosing_ad_is_not_a_check(monkeypatch):
    """An interval wider than tolerance leaves the matrix unresolved."""

    def edit(raw, cert):
        """Widen one inactive Hessian enclosure without altering its candidate value."""
        cert["sides"]["h_inactive"][0][0, 0] -= 1.0
        cert["sides"]["h_inactive"][1][0, 0] += 1.0

    r = synthetic_gate(monkeypatch, edit=edit)
    assert r["matrix_status"] == "unresolved" and r["matrices"] is None
    assert r["eta_source"] == "ce_interval" and r["eta_interval"] == (1.0, 1.0)


def test_bad_ratio_or_small_norm_not_covered_by_absolute_entry_floor(monkeypatch):
    """The relative check detects a factor-of-two error in a tiny residual."""

    def edit(raw, cert):
        """Double the candidate residual without changing its certified enclosure."""
        raw["residual"] *= 2

    r = synthetic_gate(monkeypatch, eta=1e-100, den=1.0, num=1e-100, edit=edit)
    assert r["matrix_status"] == "ce_interval_fallback"
    assert r["eta_f"] == 1e-100 and r["ad_eta_status"] == "mismatch"


def test_direct_failure_preserves_eta_and_bounded_signed_values(monkeypatch):
    """Arithmetic failure preserves certified eta and signed fallback enclosures."""

    def edit(raw, cert):
        """Give one GGN-jump entry an enclosure spanning both signs."""
        lo, hi = cert["sides"]["delta_g"]
        lo[0, 0], hi[0, 0] = -1e-15, 1e-15

    r = synthetic_gate(monkeypatch, edit=edit, refuse=True)
    assert r["matrix_status"] == "ce_interval_fallback"
    assert r["eta_f"] == 1.0 and r["matrix_reason"]
    lo, hi = r["matrix_intervals"]["delta_g"]
    assert lo[0, 0] < 0 < hi[0, 0]


def test_zero_and_tiny(monkeypatch):
    """Zero denominators are undefined and tiny ratios require narrow enclosures."""
    zero = synthetic_gate(monkeypatch, eta=None, den=0.0, num=0.0)
    assert zero["eta_status"] == "undefined" and zero["eta_f"] is None
    assert zero["threshold_relation"] is None

    tiny = synthetic_gate(monkeypatch, eta=1e-250, den=1.0, num=1e-250)
    assert tiny["matrix_status"] == "checked_fp64" and tiny["eta_f"] == 1e-250

    def widen(raw, cert):
        """Make the eta enclosure broad relative to its tiny central value."""
        cert["eta_interval"] = (0.0, 2e-250)

    wide = synthetic_gate(monkeypatch, eta=1e-250, den=1.0, num=1e-250, edit=widen)
    assert wide["eta_status"] == "unresolved" and wide["eta_f"] is None


@pytest.mark.parametrize("kind", ["underflow", "overflow"])
def test_reject_unrepresentable_certificate(monkeypatch, kind):
    """A resolved eta survives underflow or overflow in the matrix bounds."""

    def edit(raw, cert):
        """Replace Hessian-jump bounds with an underresolved or overflowing scale."""
        lo, hi = cert["sides"]["delta_h"]

        if kind == "underflow":
            lo[0, 0], hi[0, 0] = 0.0, math.ulp(0.0)
        else:
            lo.fill_(sys.float_info.max)
            hi.fill_(sys.float_info.max)

    r = synthetic_gate(monkeypatch, edit=edit)
    assert r["matrix_status"] == "unresolved" and r["eta_f"] == 1.0


def test_tiny_norm_interval_does_not_authorize_fallback(monkeypatch):
    """A tiny residual needs a narrow relative interval for fallback."""

    def edit(raw, cert):
        """Widen a tiny residual bound to include zero at its own scale."""
        lo, hi = cert["sides"]["residual"]
        lo[0, 0], hi[0, 0] = 0.0, 2e-100

    r = synthetic_gate(monkeypatch, eta=1e-100, num=1e-100, edit=edit)
    assert r["matrix_status"] == "unresolved" and r["eta_f"] == 1e-100


def test_tiny_sign_flip_not_validated_by_norm_or_ratio(monkeypatch):
    """A tiny sign error fails entrywise admission despite matching norms and eta."""

    def edit(raw, cert):
        """Reverse the candidate residual's sign without changing its norm."""
        raw["residual"].neg_()

    r = synthetic_gate(monkeypatch, eta=1e-100, num=1e-100, edit=edit)
    assert r["matrix_status"] == "ce_interval_fallback"
    assert r["ad_eta_status"] == "agree" and r["eta_f"] == 1e-100


def test_zero_denominator_real_ce():
    """A constant readout gives zero mixed blocks and leaves eta undefined."""
    from dataclasses import replace

    p = ce_point()
    p = replace(p, a_exact=tuple(tuple(Fraction() for _ in row) for row in p.a_exact))

    r = meter.measure(p)
    assert r["matrix_status"] == "checked_fp64"
    assert r["eta_status"] == "undefined" and r["denominator_status"] == "zero"
    assert r["eta_interval"] is None and r["eta_f"] is None
    assert all(torch.count_nonzero(t) == 0 for t in r["matrices"].values())


def single_gate(w, logits, readout, target):
    """Prepare a physical one-neuron crossing with prescribed logits and readout."""
    # Physical midpoint event, exact common logits from the untouched head bias.
    x, u = fp([0]), fp([[0, 1]])

    span = max(1.0, math.ulp(float(w)) * 8)
    left, right = fp([[w, -w - span]]), fp([[w, -w + span]])

    a = fp(list(zip(readout, logits, strict=True)))

    scan = scan_segment(x, u, left, u, right)

    sha = "0" * 64

    identity = SegmentID("synthetic", "test", 1, 0, 0, 1)
    origin = Provenance(*(sha,) * 7, "3.12", "test")
    tol = MeasurementTolerances()
    r = scan.to_record(identity, phase="pilot", provenance=origin, measurement=tol)

    return prepare(x, u, left, a, u, right, a, r, target)


def test_tiny_eta_real_ce_under_loss_of_fp64_residual():
    """CE fallback recovers a tiny eta when FP64 subtraction loses the residual."""
    w = 2**500
    r = meter.measure(single_gate(w, (0, 0), (1, 0), 1))

    exact = 0.5 / math.hypot(w * 0.25 + 0.5, w * 0.25)
    assert r["eta_f"] == pytest.approx(exact, rel=1e-14, abs=0)
    assert r["eta_status"] == "resolved" and r["denominator_status"] == "positive"

    assert r["matrix_status"] == "ce_interval_fallback"
    assert r["ad_eta_status"] == "mismatch"

    torch.testing.assert_close(
        r["matrices"]["residual"], fp([[0.5, 0.0]]), rtol=0, atol=0
    )


def test_zero_eta_not_undefined_and_large_common_shift_is_positive_control():
    """Zero residual can have positive denominator; common logit shifts stay checked."""
    # At equal scores the target slope equals the mean. The nonconstant readout
    # gives positive curvature and a nonzero Hessian jump.
    r = meter.measure(single_gate(8, (0, 0, 0), (-1, 0, 1), 1))
    assert r["eta_status"] == "resolved" and r["eta_interval"] == (0.0, 0.0)
    assert r["denominator_status"] == "positive"

    for offset in (0, 2**58):
        s = meter.measure(single_gate(8, (offset, offset), (1, 0), 1))
        assert s["matrix_status"] == "checked_fp64"
        torch.testing.assert_close(s["matrices"]["h_active"], fp([[2.5, 2.0]]))
        torch.testing.assert_close(s["matrices"]["g_active"], fp([[2.0, 2.0]]))


def test_threshold_distance_uses_exact_decimal_tenth():
    """Adjacent FP64 bounds enclose the exact threshold 1/10."""
    bounds = math.nextafter(0.1, 0.0), 0.1

    out = meter._eta(
        dict(eta_status="resolved", eta_f=0.1, eta_interval=bounds, reason=None)
    )

    assert out["threshold_relation"] == "contains_threshold"

    low, high = out["eta_minus_threshold_interval"]
    assert low <= Fraction(bounds[0]) - Fraction(1, 10) < 0
    assert 0 < Fraction(bounds[1]) - Fraction(1, 10) <= high


def test_missing_block_preserves_candidate_but_refuses_partial_fallback(monkeypatch):
    """A missing interval leaves the raw candidate available for diagnosis."""

    def edit(raw, cert):
        """Remove one required GGN-jump certificate while retaining the candidate."""
        del cert["sides"]["delta_g"]

    measured = synthetic_gate(monkeypatch, edit=edit)
    assert measured["matrix_status"] == "unresolved"
    assert measured["matrices"] is None

    assert measured["ad_candidate"] is not None
    assert measured["block_checks"]["delta_g"]["status"] == "no_certificate"
    assert measured["eta_status"] == "resolved"


def test_bad_candidate_axes_are_not_an_arithmetic_fallback(monkeypatch):
    """Candidate axes inconsistent with compact geometry raise a validation error."""

    def edit(raw, cert):
        """Replace one candidate block with incompatible physical compact axes."""
        raw["delta_g"] = fp([[1.0]])

    with pytest.raises(ValueError, match="AD block names or physical compact axes"):
        synthetic_gate(monkeypatch, edit=edit)


def test_nonfinite_candidate_is_retained_only_as_a_reason(monkeypatch):
    """Nonfinite candidates are discarded while certified fallback records the cause."""

    def edit(raw, cert):
        """Insert infinity into one candidate GGN-jump entry."""
        raw["delta_g"][0, 0] = math.inf

    measured = synthetic_gate(monkeypatch, edit=edit)
    assert measured["matrix_status"] == "ce_interval_fallback"
    assert measured["ad_candidate"] is None

    assert measured["ad_reason"] == "nonfinite AD entry"
    assert measured["ad_eta_status"] == "unavailable"
    assert measured["block_checks"]["delta_g"]["status"] == "no_ad"
