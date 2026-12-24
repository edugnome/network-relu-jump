"""Signed block validation, stable relative errors, and seed-level cohort decisions."""

import json
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from block_cases import ce, rectangular_case
from torch import Tensor

from relu_jump.events.schema import MeasurementTolerances
from relu_jump.hessian.analytic import Prediction, predict_jump
from relu_jump.hessian.metrics import EtaObservation, cohort_verdict, event_metrics
from relu_jump.hessian.reference import BoundaryBlocks, SideBlocks, boundary_blocks

TOL = MeasurementTolerances()
X = torch.zeros(1, dtype=torch.float64)


def example(
    k: int = 2, alpha: float = 1.0, cancel: bool = False, m: int = 2
) -> tuple[BoundaryBlocks, Prediction, Tensor, Tensor]:
    """Construct bias-row residuals with optional GGN cancellation at zero input."""
    u = torch.ones(m, 2, dtype=torch.float64)
    v = u.new_ones(1, m + 1)

    e = u.new_zeros(2 * m, m + 1)
    e[1 : 2 * k : 2, :k] = alpha * torch.eye(k, dtype=u.dtype)

    g = torch.zeros_like(e)
    if cancel:
        g[1, 0] = -alpha

    zero = torch.zeros_like(e)

    ref = BoundaryBlocks(
        SideBlocks(e + g, g), SideBlocks(zero, zero), slice(1, None, 2), slice(0, m)
    )

    pred = Prediction(
        u.new_tensor(alpha), e, ref.bias_weight_slice(e + g), ref.bias_weight_slice(g)
    )

    return ref, pred, u, v


def test_eta_sqrt_two_is_not_rank_two_error_and_keeps_update_sign() -> None:
    """Relative residual error differs from rank approximation and keeps update sign."""
    r, p, u, v = example(cancel=True)
    v[0, 0] = -3

    a = event_metrics(r, p, 2, u, v, TOL, x=X)
    assert a["eta_status"] == "resolved" and a["eta_f"] == pytest.approx(math.sqrt(2))
    assert torch.linalg.svdvals(r.delta_h)[2:].norm().item() == 0

    assert a["directed"]["update_value"] == pytest.approx(-2.0)
    assert a["directed"]["control_ij"] == [1, 0]
    assert a["directed"]["control_value"] == 1

    print("eta_F", a["eta_f"], "best rank-2 error", 0, "directed", a["directed"])

    json.dumps(a, allow_nan=False)


@pytest.mark.parametrize("field", ["residual", "delta_h_bw", "delta_g_bw"])
def test_signed_failure_with_identical_spectrum_does_not_censor_eta(field: str) -> None:
    """A sign error fails matrix validation despite matching singular values and eta."""
    r, p, u, v = example(cancel=True)
    wrong = replace(p, **{field: -getattr(p, field)})

    a = event_metrics(r, wrong, 2, u, v, TOL, x=X)

    if field == "residual":
        report = a["t1"]["e"]
    elif field == "delta_h_bw":
        report = a["t2"]["delta_h_bw"]

    else:
        report = a["t2"]["delta_g_bw"]

    assert report["matrix_status"] == "fail" and report["svd_status"] == "pass"
    assert a["t1_status" if field == "residual" else "t2_status"] == "fail"
    assert a["eta_f"] == pytest.approx(math.sqrt(2))


@pytest.mark.parametrize("k", [0, 1, 4])
def test_distinguish_t1_directions_and_t2_minimum(k: int) -> None:
    """Residual direction counts differ from the bias/weight plateau lower bound."""
    r, p, u, v = example(k, m=4)
    a = event_metrics(r, p, k, u, v, TOL, x=X)

    assert a["t1_status"] == a["t2_status"] == "pass"
    assert a["t1"]["expected_directions"] == k
    assert a["t2"]["minimum_multiplicity"] == max(0, k - 2)

    if k:
        assert a["t2"]["multiplicity"] == k
        assert a["t1"]["plateau_scale"] == 1

    else:
        assert a["t1"]["signal_status"] == "numerical_zero"
        assert a["t1"]["plateau_scale"] is None

    if k == 4:
        print("T1 directions, T2 observed/min:", k, a["t2"]["multiplicity"], 2)


def test_zero_alpha_and_small_nonzero_signal_are_not_a_rank_certificate() -> None:
    """The multiplicity check requires a distinguishable nonzero alpha."""
    for alpha in (0.0, 8e-10, 1e-12):
        r, p, u, v = example(4, alpha, m=4)
        a = event_metrics(r, p, 4, u, v, TOL, x=X)

        assert a["t2"]["multiplicity"] is None

        if alpha:
            assert a["t1_status"] == a["t2_status"] == "unresolved"
        else:
            assert a["t1"]["signal_status"] == "numerical_zero"
            assert a["t2"]["alpha_status"] == "numerical_zero"


DENOMINATORS = [(0.0, 1.0, "undefined"), (1e-12, 0.0, "unresolved")]
DENOMINATORS += [(1e-5, 1e3, "unresolved")]


@pytest.mark.parametrize("jump,scale,status", DENOMINATORS)
def test_denominator_uses_unmodified_sides(
    jump: float, scale: float, status: str
) -> None:
    """Eta resolution scales its denominator against the original one-sided blocks."""
    r, p, u, v = example(1)

    hm = r.inactive.h_uv + scale
    hp = hm.clone()
    hp[0, 0] += jump

    rr = replace(
        r,
        active=SideBlocks(hp, r.active.g_uv),
        inactive=SideBlocks(hm, r.inactive.g_uv),
    )

    a = event_metrics(rr, p, 1, u, v, TOL, x=X)
    assert a["eta_status"] == status and a["eta_f"] is None

    assert a["eta"]["denominator_scale"] == pytest.approx(
        max(hm.norm(), hp.norm()).item()
    )


def test_eta_sensitivity_budget_includes_accumulated_entry_budget() -> None:
    """Accumulated entry uncertainty can make eta unresolved above its norm cutoff."""
    r, p, u, v = example(1, 2e-9)
    a = event_metrics(r, p, 1, u, v, TOL, x=X)
    assert a["eta"]["denominator_f"] > a["eta"]["denominator_cutoff"]

    assert a["eta_status"] == "unresolved" and a["eta_f"] is None
    assert a["eta"]["radius"] > a["eta"]["radius_limit"]


def test_t2_nonvacuous_plateau_can_fail_without_t1_failure() -> None:
    """A high-rank GGN jump can violate the slice plateau despite a valid residual."""
    r, p, u, v = example(4, m=4)
    g = 2 * r.active.h_uv  # invalid G has rank four; H has no |alpha| plateau
    rr = replace(r, active=SideBlocks(r.delta_h + g, g))

    pp = replace(
        p,
        delta_h_bw=rr.bias_weight_slice(rr.delta_h),
        delta_g_bw=rr.bias_weight_slice(rr.delta_g),
    )

    a = event_metrics(rr, pp, 4, u, v, TOL, x=X)
    assert a["t1_status"] == "pass" and a["t2_status"] == "fail"
    assert a["t2"]["multiplicity"] == 0 and a["t2"]["minimum_multiplicity"] == 2
    assert a["t2"]["g_rank_status"] == "fail"


def test_real_rectangular_blocks_and_varied_directions() -> None:
    """Physical rectangular blocks validate spectra and signed update contractions."""
    x, u, v, head, j = rectangular_case()
    r = boundary_blocks(x, u, v, head, ce, j)
    p = predict_jump(x, u, v, head, ce, j)

    a = event_metrics(r, p, 4, u, v, TOL, x=x)
    assert a["t1_status"] == a["t2_status"] == "pass"
    assert a["t1"]["plateau_scale"] == pytest.approx(1.5 * abs(p.alpha.item()))

    assert a["directed"]["update_value"] == pytest.approx(
        (u.flatten() @ r.residual @ v.flatten()).item()
    )

    fields = ("ReLU boundary", "alpha", a["alpha"], "eta_F", a["eta_f"])
    print(*fields, "E residual_F", a["t1"]["e"]["error_f"])


def test_extreme_magnitudes_do_not_create_spurious_zero_or_infinite_json() -> None:
    """Stable norms retain extreme finite signals and JSON excludes nonfinite data."""
    r, p, u, v = example(2, 1e180)
    a = event_metrics(r, p, 2, u, v, TOL, x=X)

    assert a["eta_status"] == "resolved" and a["eta_f"] == pytest.approx(1.0)
    assert a["eta"]["denominator_f"] == pytest.approx(math.sqrt(2) * 1e180)
    # Only the optional directed update overflows; keep the matrix measurement.

    b = event_metrics(r, p, 2, u * 1e200, v * 1e200, TOL, x=X)
    assert b["directed"]["update_status"] == "unresolved" and b["eta_f"] == a["eta_f"]

    json.dumps(b, allow_nan=False)

    r, p, u, v = example(2, 1e-200)
    c = event_metrics(r, p, 2, u, v, TOL, x=X)
    assert c["eta_status"] == "unresolved" and c["eta"]["denominator_f"] > 0


def test_shapes_and_missing_slice_are_not_silently_broadcast() -> None:
    """Incompatible physical axes raise errors; absent slices leave eta available."""
    r, p, u, v = example()

    with pytest.raises(ValueError):
        event_metrics(r, replace(p, residual=p.residual[:1]), 2, u, v, TOL, x=X)

    with pytest.raises(ValueError):
        event_metrics(r, p, 2, u, v, TOL, x=X.float())

    with pytest.raises(ValueError):
        event_metrics(r, p, 2, u, v, TOL, x=X.repeat(2))

    with pytest.raises(ValueError):
        event_metrics(r, p, 3, u, v, TOL, x=X)

    with pytest.raises(ValueError):
        event_metrics(r, p, 2, u.float(), v, TOL, x=X)

    a = event_metrics(
        r, replace(p, delta_h_bw=None, delta_g_bw=None), 2, u, v, TOL, x=X
    )
    assert a["t2_status"] == "unresolved" and a["eta_status"] == "resolved"


def obs(value: float | None) -> EtaObservation:
    """Encode a resolved eta or an explicitly unavailable event observation."""
    return {
        "eta_status": "resolved" if value is not None else "unresolved",
        "eta_f": value,
    }


def test_primary_and_replication_are_separate_and_missing_data_dominate() -> None:
    """Cohorts use seed medians, strict thresholds, and require every declared seed."""
    for start, n, verdict in [(101, 9, "positive"), (201, 8, "negative")]:
        seeds = list(range(start, start + 10))

        # A run with twelve observations at the cutoff counts once and falls in
        # the nonpositive group.
        events = {
            s: [obs(0.1)] * 12 if i >= n else [obs(0), obs(0.3), obs(None)]
            for i, s in enumerate(seeds)
        }

        a = cohort_verdict(seeds, events)
        assert a["status"] == verdict and a["positive_seeds"] == n
        assert a["seeds"][0]["median"] == 0.15

        events[seeds[-1]] = [obs(None)]
        assert cohort_verdict(seeds, events)["status"] == "insufficient_data"

        del events[seeds[-1]]
        assert cohort_verdict(seeds, events)["status"] == "insufficient_data"

        print("cohort control", start, verdict, n, "of 10; missing = insufficient_data")


def test_cohort_validates_denominator_and_declared_seeds() -> None:
    """Cohorts reject invalid seed sets and inconsistent or nonfinite observations."""
    seeds = list(range(101, 111))

    with pytest.raises(ValueError):
        cohort_verdict(seeds[:-1], {})

    with pytest.raises(ValueError):
        cohort_verdict([101] * 10, {})

    with pytest.raises(ValueError):
        cohort_verdict(seeds, {201: [obs(1.0)]})

    with pytest.raises(ValueError):
        cohort_verdict(seeds, {101: [obs(math.nan)]})

    with pytest.raises(ValueError):
        cohort_verdict(seeds, {101: [{"eta_status": "undefined", "eta_f": 0.0}]})


def test_measurable_zero_is_primary_and_failure_does_not_filter_a_seed() -> None:
    """A measured zero eta remains in cohort decisions despite residual failure."""
    r, p, u, v = example(cancel=True)
    # Identical H and G jumps give a measured zero with a positive denominator.

    no_e = replace(r, active=SideBlocks(r.active.h_uv, r.active.h_uv))
    a = event_metrics(no_e, p, 2, u, v, TOL, x=X)
    assert a["t1_status"] == "fail" and a["eta_status"] == "resolved"
    assert a["eta_f"] == 0 and a["eta"]["numerical_zero"]

    seeds = list(range(101, 111))
    assert cohort_verdict(seeds, {s: [a] for s in seeds})["status"] == "negative"


def test_near_threshold_is_a_diagnostic_not_an_abstention_zone() -> None:
    """The exact midpoint above the cutoff counts as positive before rounding."""
    seeds = list(range(201, 211))

    above = math.nextafter(0.10, 1.0)
    values = {s: [obs(0.10), obs(above)] for s in seeds}
    cohort = cohort_verdict(seeds, values)
    assert cohort["status"] == "positive"

    seed = cohort["seeds"][0]
    assert seed["above_threshold"] and seed["threshold_margin"] == (above - 0.10) / 2


def test_wholly_unrepresentable_norm_is_not_reported_as_a_number() -> None:
    """A norm outside binary64 range yields unresolved eta and JSON-safe output."""
    r, p, u, v = example(2, 1.7e308)
    a = event_metrics(r, p, 2, u, v, TOL, x=X)
    assert a["eta_status"] == "unresolved" and a["eta_f"] is None

    json.dumps(a, allow_nan=False)


def test_t1_uses_physical_scale_even_if_both_matrices_share_a_scale_error() -> None:
    """A shared scale error is detected against the augmented input length."""
    r, p, u, v = example()
    wrong = 2 * p.residual
    rr = replace(r, active=SideBlocks(wrong, r.active.g_uv))

    pp = replace(p, residual=wrong)
    a = event_metrics(rr, pp, 2, u, v, TOL, x=X)
    assert a["t1"]["e"]["matrix_status"] == a["t1"]["e"]["svd_status"] == "pass"

    assert a["t1"]["plateau_status"] == a["t1_status"] == "fail"
    assert a["t1"]["plateau_scale"] == 1.0


def test_observed_weak_signals_cannot_certify_rank_or_plateau_count() -> None:
    """Weak signals can leave rank and multiplicity unresolved within tolerance."""
    r, p, u, v = example(1, 1.2e-9, m=1)
    rr = replace(r, active=SideBlocks(0.5 * r.active.h_uv, r.active.g_uv))

    a = event_metrics(rr, p, 1, u, v, TOL, x=X)
    assert a["t1"]["e"]["matrix_status"] == "pass"
    assert a["t1_status"] == a["t1"]["rank_status"] == "unresolved"

    assert a["t2"]["multiplicity"] is None
    assert a["t2"]["multiplicity_range"] == [0, 1]


@pytest.mark.parametrize("field", ["alpha", "residual", "delta_h_bw"])
def test_numerical_prediction_error_preserves_direct_metrics(field: str) -> None:
    """Nonfinite prediction fields leave reference eta and directed metrics intact."""
    r, p, u, v = example(cancel=True)
    good = event_metrics(r, p, 2, u, v, TOL, x=X)

    bad = replace(p, **{field: torch.full_like(getattr(p, field), math.nan)})

    measured = event_metrics(r, bad, 2, u, v, TOL, x=X)
    assert measured["eta_status"] == "resolved"
    assert measured["eta_f"] == good["eta_f"]
    assert measured["eta"] == good["eta"] and measured["directed"] == good["directed"]

    assert measured["t1_status"] == ("pass" if field == "delta_h_bw" else "unresolved")
    assert measured["t2_status"] == ("pass" if field == "residual" else "unresolved")
    assert measured["alpha"] == (None if field == "alpha" else good["alpha"])

    json.dumps(measured, allow_nan=False)


def test_unrepresentable_prediction_norm_preserves_finite_matrix_error() -> None:
    """An overflowing prediction norm leaves slice checks and reference eta usable."""
    r, p, u, v = example(cancel=True)
    p = replace(p, residual=torch.full_like(p.residual, 1.7e308))
    a = event_metrics(r, p, 2, u, v, TOL, x=X)

    assert a["t1_status"] == "unresolved" and "binary64 range" in a["t1"]["reason"]
    assert a["t2_status"] == "pass" and a["eta_status"] == "resolved"
    assert a["eta_f"] == pytest.approx(math.sqrt(2))

    json.dumps(a, allow_nan=False)


@pytest.mark.parametrize("size", [0.0, 1e-12, 1.0])
def test_reference_only_uses_same_eta_including_nonmeasurements(size: float) -> None:
    """Omitting predictions preserves reference-only eta and directed diagnostics."""
    r, p, u, v = example(1, size)
    full = event_metrics(r, p, 1, u, v, TOL, x=X)

    partial = event_metrics(r, None, 1, u, v, TOL, x=X)
    assert partial["alpha"] is None
    assert partial["t1_status"] == partial["t2_status"] == "unresolved"

    for key in ("eta_status", "eta_f", "eta", "directed"):
        assert partial[key] == full[key]

    assert (
        partial["eta_status"]
        == {0.0: "undefined", 1e-12: "unresolved", 1.0: "resolved"}[size]
    )

    with pytest.raises(ValueError):
        event_metrics(r, None, 1, u, v, TOL, x=X.repeat(2))


def test_cohort_summary_preserves_declared_order_and_all_refusals() -> None:
    """Cohort summaries preserve seed order and count all unavailable observations."""
    seeds = list(reversed(range(101, 111)))
    unavailable: EtaObservation = {"eta_status": "undefined", "eta_f": None}
    events = {s: [unavailable, obs(None), obs(0.2)] for s in seeds}

    summary = cohort_verdict(seeds, events)

    assert [row["seed"] for row in summary["seeds"]] == seeds
    assert all(row["selected"] == 3 for row in summary["seeds"])
    assert all(row["measurable"] == 1 for row in summary["seeds"])
    assert summary["status"] == "positive"


def test_cohort_even_median_remains_finite_near_binary64_limit() -> None:
    """Even-sample medians avoid overflow near the binary64 upper limit."""
    seeds = list(range(101, 111))
    rows = [obs(1.6e308), obs(1.7e308)]
    summary = cohort_verdict(seeds, {s: rows for s in seeds})

    midpoint = (Fraction(1.6e308) + Fraction(1.7e308)) / 2
    assert summary["seeds"][0]["median"] == float(midpoint)
    assert summary["status"] == "positive"

    json.dumps(summary, allow_nan=False)
