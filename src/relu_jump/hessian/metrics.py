"""Measure full-coordinate blocks and the relative error eta = ||E||F / ||M||F.

The record key t1 concerns the spectrum of E (Theorem 1); t2 concerns the
submatrix of M for first-layer biases and incoming weights of the switching
unit (Theorem 3). Each comparison allows for uncertainty in the singular
values before counting those above a numerical rank threshold.
"""

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from sys import float_info
from typing import Literal, TypedDict, cast

import torch
from torch import Tensor

from relu_jump.events.schema import MeasurementTolerances
from relu_jump.hessian.analytic import Prediction
from relu_jump.hessian.numeric import NumericalUnresolved, fp64
from relu_jump.hessian.reference import BoundaryBlocks

Status = Literal["pass", "fail", "unresolved"]
EtaStatus = Literal["resolved", "undefined", "unresolved"]
Signal = Literal["resolved", "numerical_zero", "unresolved"]
_EPS = float_info.epsilon
_ENTRY_BUDGET = 1e-11  # Roundoff allowance per network contraction entry


class EtaObservation(TypedDict):
    """Relative matrix error, with a distinct status for a zero denominator."""

    eta_f: float | None
    eta_status: EtaStatus


class Comparison(TypedDict):
    """Matrix and spectral discrepancies with uncertainty in the numerical rank."""

    reference_f: float
    prediction_f: float
    error_f: float

    matrix_cutoff: float
    matrix_radius: float
    matrix_status: Status

    reference_s: list[float]
    prediction_s: list[float]
    svd_cutoff: float

    svd_max_error: float
    svd_radius: float
    svd_status: Status
    reference_sv_radius: float

    rank_cutoff: float
    rank_radius: float
    resolved_direction_floor: float
    rank_counts: list[int]  # definitely, nominally, possibly above cutoff


class T1(TypedDict, total=False):
    """Residual spectrum compared with k equal singular values and a zero tail."""

    reason: str
    e: Comparison
    signal_status: Signal

    expected_directions: int
    plateau_scale: float | None
    xbar_norm: float | None
    level_radius: float

    plateau_cutoff: float
    plateau_radius: float
    plateau_error: float
    plateau_status: Status

    rank_status: Status


class T2(TypedDict, total=False):
    """Rank and multiplicity checks on the bias versus incoming-weight slice."""

    reason: str
    delta_h_bw: Comparison
    delta_g_bw: Comparison
    alpha_status: Signal

    minimum_multiplicity: int
    multiplicity: int | None
    multiplicity_nominal: int | None
    multiplicity_range: list[int] | None
    match_cutoff: float

    match_radius: float
    plateau_status: Status
    h_rank_status: Status
    g_rank_status: Status


class EtaDetails(TypedDict, total=False):
    """Norms and uncertainty used to decide whether eta can be reported."""

    reason: str

    numerator_f: float
    denominator_f: float
    denominator_scale: float
    denominator_cutoff: float

    numerator_radius: float
    denominator_radius: float
    radius: float

    radius_limit: float
    numerical_zero: bool


class Directed(TypedDict, total=False):
    """Signed residuals for a coordinate pair and the observed two-layer step."""

    reason: str
    control_ij: list[int]
    control_value: float
    control_status: Signal

    control_radius: float
    update_status: Signal

    update_value: float | None
    update_radius: float


class EventMetrics(EtaObservation):
    """Joint record of the two spectral checks, norm ratio and bilinear response."""

    k: int
    alpha: float | None
    t1_status: Status
    t2_status: Status

    t1: T1
    t2: T2
    eta: EtaDetails
    directed: Directed


def _finite(x: float) -> float:
    """Refuse a scalar metric outside the finite binary64 range."""
    if not math.isfinite(x):
        raise NumericalUnresolved("metric outside binary64 range")
    return x


def _peak(a: Tensor) -> float:
    """Return the largest absolute entry for scaling the matrix."""
    return _finite(a.abs().max().item())


def _norm(a: Tensor) -> float:
    """Scale before squaring so that small nonzero norms remain visible."""
    scale = _peak(a)
    return _finite(scale * (a / scale).norm().item()) if scale else 0.0


def _spectrum(a: Tensor) -> Tensor:
    """Compute singular values at unit peak magnitude and restore their scale."""
    scale = _peak(a)
    if not scale:
        return a.new_zeros(min(a.shape))

    try:
        s = torch.linalg.svdvals(a / scale) * scale
    except torch.linalg.LinAlgError as exc:
        raise NumericalUnresolved("SVD did not converge") from exc

    _peak(s)
    return s


def _budget(
    a: Tensor, sides: Sequence[Tensor], intermediates: Sequence[Tensor] = ()
) -> float:
    """Combine per-entry allowances and roundoff in the subtractions."""

    # Difference of two sides or of four sides; one source for the prediction.
    operands = [*sides, *intermediates, a]

    return _finite(
        max(1, len(sides)) * _ENTRY_BUDGET * math.sqrt(a.numel())
        + sum((8 * _EPS) * _norm(m) for m in operands)
    )


def _band(error: float, cutoff: float, radius: float) -> Status:
    """Decide a tolerance comparison only if the error band lies on one side."""
    if error <= cutoff - radius:
        return "pass"
    return "fail" if error - radius > cutoff else "unresolved"


def _combine(*checks: Status) -> Status:
    """Give failures precedence over inconclusive comparisons."""
    if "fail" in checks:
        return "fail"
    return "unresolved" if "unresolved" in checks else "pass"


def _compare(
    a: Tensor, p: Tensor, radius: float, t: MeasurementTolerances
) -> Comparison:
    """Compare signed entries and singular values with separate error radii."""
    na, np = _norm(a), _norm(p)
    error = _norm(a - p)

    cutoff = _finite(t.matrix_atol + t.matrix_rtol * na)
    bp = _budget(p, ())
    both = _finite(bp + (1 + t.matrix_rtol) * radius)

    s, sp = _spectrum(a).tolist(), _spectrum(p).tolist()
    factor = _EPS * max(a.shape)
    bs, bsp = _finite(radius + factor * na), _finite(bp + factor * np)
    bs_both = _finite(bsp + (1 + t.svd_rtol) * bs)

    sc = _finite(t.svd_atol + t.svd_rtol * s[0])
    se = [abs(x - y) for x, y in zip(s, sp, strict=True)]

    rc = _finite(t.rank_atol + t.rank_rtol * na)
    rb = _finite(bs + t.rank_rtol * radius)
    floor = _finite(max(rc + rb, t.svd_atol + bs))

    ranks = [
        sum(x > floor for x in s),
        sum(x > rc for x in s),
        sum(x > rc - rb for x in s),
    ]

    out = cast(Comparison, dict(reference_f=na, prediction_f=np, error_f=error))
    out["matrix_cutoff"] = cutoff
    out["matrix_radius"] = both
    out["matrix_status"] = _band(error, cutoff, both)

    out["reference_s"] = s
    out["prediction_s"] = sp
    out["svd_cutoff"] = sc
    out["svd_max_error"] = max(se)

    out["svd_radius"] = bs_both
    out["svd_status"] = _band(max(se), sc, bs_both)
    out["reference_sv_radius"] = bs
    out["rank_cutoff"] = rc
    out["rank_radius"] = rb

    out["resolved_direction_floor"] = floor
    out["rank_counts"] = ranks
    return out


def _t1(
    a: Tensor, p: Prediction, k: int, be: float, t: MeasurementTolerances, x: Tensor
) -> tuple[Status, T1]:
    """Test the residual prediction, its repeated singular value and its rank."""

    fp64(p.residual, 2, "predicted residual")
    c = _compare(a, p.residual, be, t)
    zero = k == 0 or p.alpha.item() == 0
    count = 0 if zero else k

    # Column V[j,i] contains alpha * xbar on the U parameters of active unit i.
    # These columns have disjoint support and equal norm.
    xnorm = _norm(torch.cat((x, x.new_ones(1)))) if k else 0.0
    alpha = abs(p.alpha.item())
    level = _finite(alpha * xnorm)
    bl = _finite(xnorm * (_ENTRY_BUDGET + 8 * _EPS * alpha) + 8 * _EPS * level)

    cut = _finite(t.svd_atol + t.svd_rtol * level)
    rad = _finite(c["reference_sv_radius"] + (1 + t.svd_rtol) * bl)
    s = c["reference_s"]

    error = max(abs(x - (level if i < count else 0)) for i, x in enumerate(s))
    plateau = _band(error, cut, rad)

    signal, rank = _t1_rank(c, zero, count, level, cut, rad, bl)
    out = T1(e=c, signal_status=signal, expected_directions=count)
    out["plateau_scale"] = level if k else None
    out["xbar_norm"] = xnorm if k else None

    out["level_radius"] = bl
    out["plateau_cutoff"] = cut
    out["plateau_radius"] = rad

    out["plateau_error"] = error
    out["plateau_status"] = plateau
    out["rank_status"] = rank

    return _combine(c["matrix_status"], c["svd_status"], plateau, rank), out


def _t1_rank(c: Comparison, zero: bool, count: int, level, cut, rad, bl):
    """Distinguish an undetectable spectral level from a rank discrepancy."""
    s = c["reference_s"]
    lo, _, hi = c["rank_counts"]

    if zero:
        # Test consistency with zero at the chosen numerical resolution.
        signal = "numerical_zero"

        if not s[0] or hi == 0:
            rank = "pass"
        else:
            rank = "fail" if lo > 0 and s[0] > cut + rad else "unresolved"

    elif level <= cut + rad or level <= c["rank_cutoff"] + c["rank_radius"] + bl:
        signal, rank = "unresolved", "unresolved"

    else:
        signal = "resolved"
        rank = "fail" if not lo <= count <= hi else "pass" if lo == hi else "unresolved"

    return signal, rank


def _t2(
    r: BoundaryBlocks, p: Prediction, k: int, t: MeasurementTolerances
) -> tuple[Status, T2]:
    """Compare both bias–weight slices over all first-layer units."""
    if p.delta_h_bw is None or p.delta_g_bw is None:
        return "unresolved", T2(reason="no bias-weight prediction")

    sl = r.bias_weight_slice
    h, g = sl(r.delta_h), sl(r.delta_g)
    n = h.shape[0]

    incompatible = h.shape != (n, n) or p.delta_h_bw.shape != h.shape
    incompatible = incompatible or p.delta_g_bw.shape != h.shape or k > n
    if incompatible:
        raise ValueError("incompatible T2 slice or active count")

    for m in (p.delta_h_bw, p.delta_g_bw):
        fp64(m, 2, "T2 prediction")

    ch = _compare(
        h, p.delta_h_bw, _budget(h, [sl(r.active.h_uv), sl(r.inactive.h_uv)]), t
    )

    cg = _compare(
        g, p.delta_g_bw, _budget(g, [sl(r.active.g_uv), sl(r.inactive.g_uv)]), t
    )

    a = abs(p.alpha.item())
    cut = _finite(t.svd_atol + t.svd_rtol * a)
    rad = _finite(
        ch["reference_sv_radius"] + (1 + t.svd_rtol) * (_ENTRY_BUDGET + 8 * _EPS * a)
    )

    out = _t2_multiplicity(ch, cg, a, k, cut, rad)

    checks: tuple[Status, ...] = ch["matrix_status"], ch["svd_status"]
    checks += cg["matrix_status"], cg["svd_status"]

    return _combine(
        *checks, out["plateau_status"], out["h_rank_status"], out["g_rank_status"]
    ), out


def _t2_multiplicity(ch: Comparison, cg: Comparison, a, k, cut, rad):
    """Bound the count near |alpha| and test both numerical rank constraints."""
    # A rank-one update of alpha I can move at most two singular values
    # away from |alpha|, so only k - 2 matches are required.
    min_count = max(0, k - 2)
    match: Status = "pass"
    hr: Status = "pass"

    lo, _, hi = cg["rank_counts"]
    gr: Status = "fail" if lo > 1 else "pass" if hi <= 1 else "unresolved"

    nominal, interval = None, None
    separated = a > ch["rank_cutoff"] + ch["rank_radius"] + (
        _ENTRY_BUDGET + 8 * _EPS * a
    )

    if not a:
        signal: Signal = "numerical_zero"
    elif a > cut + rad and separated:
        signal = "resolved"

    else:
        signal = "unresolved"

    if signal == "resolved":
        gaps = [abs(x - a) for x in ch["reference_s"]]
        nominal = sum(d <= cut for d in gaps)

        resolved = (
            d <= cut - rad and x > ch["resolved_direction_floor"]
            for d, x in zip(gaps, ch["reference_s"], strict=True)
        )

        interval = [sum(resolved), sum(d - rad <= cut for d in gaps)]
        if interval[0] < min_count:
            match = "fail" if interval[1] < min_count else "unresolved"

        lo, _, hi = ch["rank_counts"]
        if lo < k - 1:
            hr = "fail" if hi < k - 1 else "unresolved"

    elif signal == "unresolved":
        match = "unresolved" if min_count else "pass"
        hr = "unresolved" if k >= 2 else "pass"

    out = T2(delta_h_bw=ch, delta_g_bw=cg, alpha_status=signal)
    out["minimum_multiplicity"] = min_count
    out["multiplicity"] = nominal if interval and interval[0] == interval[1] else None

    out["multiplicity_nominal"] = nominal
    out["multiplicity_range"] = interval
    out["match_cutoff"] = cut
    out["match_radius"] = rad
    out["plateau_status"] = match

    out["h_rank_status"] = hr
    out["g_rank_status"] = gr
    return out


def _eta(
    r: BoundaryBlocks, be: float, bh: float, t: MeasurementTolerances
) -> tuple[EtaStatus, float | None, EtaDetails]:
    """Propagate the two norm errors through eta if its denominator is resolved."""

    n, d = _norm(r.residual), _norm(r.delta_h)
    scale = max(_norm(r.active.h_uv), _norm(r.inactive.h_uv))
    cut = _finite(t.denominator_atol + t.denominator_rtol * scale)

    out = EtaDetails(numerator_f=n, denominator_f=d, denominator_scale=scale)
    out["denominator_cutoff"] = cut
    out["numerator_radius"] = be
    out["denominator_radius"] = bh
    out["numerical_zero"] = n == 0

    if not d:
        out["reason"] = "numerical zero denominator"
        return "undefined", None, out

    if d - bh <= cut:
        out["reason"] = "denominator not separated from cutoff"
        return "unresolved", None, out

    eta = _finite(n / d)
    if n and not eta:
        raise NumericalUnresolved("nonzero ratio below binary64 range")

    radius = _finite(be / (d - bh) + eta * (bh / (d - bh)))
    limit = 0.01 * max(1.0, eta)
    out["radius"], out["radius_limit"] = radius, limit

    if radius > limit:
        out["reason"] = "ratio sensitivity exceeds budget"
        return "unresolved", None, out

    return "resolved", eta, out


def _product(*factors: float) -> float:
    """Round an exact product once, rejecting overflow and underflow to zero."""
    p = Fraction(1)
    for f in factors:
        p *= Fraction(_finite(f))

    try:
        x = float(p)
    except OverflowError as exc:
        raise NumericalUnresolved("directed diagnostic outside binary64 range") from exc

    if p and not x:
        raise NumericalUnresolved("directed diagnostic below binary64 range")
    return x


def _signal(value: float, radius: float) -> Signal:
    """Distinguish a computed zero from a nonzero value within the error radius."""
    if not value:
        return "numerical_zero"
    return "resolved" if abs(value) > radius else "unresolved"


def _contraction(e: Tensor, du: Tensor, dv: Tensor, be: float):
    """Compute the signed bilinear form on two updates and its error radius."""
    fp64(du, 2, "U update")
    fp64(dv, 2, "V update")
    ue, ve, ee = _peak(du), _peak(dv), _peak(e)

    if not ue or not ve:
        return 0.0, 0.0
    u, v = du.reshape(-1) / ue, dv.reshape(-1) / ve
    value = _product((u @ (e / ee) @ v).item(), ue, ve, ee) if ee else 0.0

    radius = _product(be + _EPS * sum(e.shape) * _norm(e), _norm(u), _norm(v), ue, ve)
    return value, radius


def _directed(e: Tensor, du: Tensor, dv: Tensor, be: float) -> Directed:
    """Contrast the actual update with the largest coordinate response of E."""
    i, j = divmod(int(e.abs().argmax().item()), e.shape[1])
    control = e[i, j].item()

    out = Directed(control_ij=[i, j], control_value=control)
    out["control_status"], out["control_radius"] = _signal(control, be), be
    out["update_value"], out["update_status"] = None, "unresolved"

    try:
        value, radius = _contraction(e, du, dv, be)
        out["update_value"], out["update_radius"] = value, radius
        out["update_status"] = _signal(value, radius)

    except NumericalUnresolved as exc:
        out["reason"] = str(exc)
    return out


def _validate_event(r: BoundaryBlocks, k: int, update_u, update_v, x: Tensor):
    """Match both augmented updates with all seven full-coordinate blocks."""
    for m in (update_u, update_v):
        invalid = m.ndim != 2 or not m.numel() or m.device.type != "cpu"
        if invalid or m.dtype != torch.float64:
            raise ValueError("expected nonempty FP64 CPU update matrices")

    fp64(x, 1, "physical input")
    if x.numel() + 1 != update_u.shape[1]:
        raise ValueError("physical input incompatible with augmented U")

    if type(k) is not int or not 0 <= k <= update_u.shape[0]:
        raise ValueError("invalid active count")
    if update_u.shape[1] < 2 or update_v.shape[1] != update_u.shape[0] + 1:
        raise ValueError("expected augmented U,V updates")

    shape = (update_u.numel(), update_v.numel())
    sides = [r.active.h_uv, r.inactive.h_uv, r.active.g_uv, r.inactive.g_uv]

    for m in (*sides, r.delta_h, r.delta_g, r.residual):
        fp64(m, 2, "mixed block")
        if m.shape != shape:
            raise ValueError("incompatible mixed block/update shapes")

    return shape, sides


def _reference_metrics(r, k, update_u, update_v, t, sides):
    """Compute eta and signed contractions from the reference blocks."""
    be: float | None = None
    budget_reason = ""
    es: EtaStatus = "unresolved"
    eta: float | None = None

    try:
        be = _budget(r.residual, sides, [r.delta_h, r.delta_g])

    except NumericalUnresolved as exc:
        budget_reason = str(exc)
        detail = EtaDetails(reason=budget_reason)

        direction = Directed(
            reason=str(exc), update_status="unresolved", update_value=None
        )

    else:
        try:
            es, eta, detail = _eta(r, be, _budget(r.delta_h, sides[:2]), t)

        except NumericalUnresolved as exc:
            detail = EtaDetails(reason=str(exc))

        direction = _directed(r.residual, update_u, update_v, be)

    if es == "unresolved" and not torch.count_nonzero(r.delta_h).item():
        # A zero Hessian jump makes eta undefined independently of the other
        # norms.
        es = "undefined"
        detail["denominator_f"] = 0.0
        detail["reason"] = "numerical zero denominator; " + detail["reason"]

    metrics = cast(EventMetrics, dict(t1_status="unresolved", t2_status="unresolved"))
    metrics["eta_status"], metrics["eta_f"] = es, eta
    metrics["alpha"], metrics["k"] = None, k

    metrics["t1"] = T1(reason="no admitted prediction")
    metrics["t2"] = T2(reason="no admitted prediction")
    metrics["eta"], metrics["directed"] = detail, direction
    return metrics, be, budget_reason


def _prediction_metrics(metrics, p, r, k, be, budget_reason, t, x, shape):
    """Evaluate both predictions separately so either check can remain usable."""
    if p.residual.shape != shape:
        raise ValueError("incompatible mixed block/update shapes")

    try:
        fp64(p.alpha, 0, "alpha")

    except NumericalUnresolved as exc:
        metrics["t1"], metrics["t2"] = T1(reason=str(exc)), T2(reason=str(exc))
        return metrics

    metrics["alpha"] = p.alpha.item()
    if be is None:
        metrics["t1"] = T1(reason=budget_reason)

    else:
        try:
            metrics["t1_status"], metrics["t1"] = _t1(r.residual, p, k, be, t, x)

        except NumericalUnresolved as exc:
            metrics["t1"] = T1(reason=str(exc))

    try:
        metrics["t2_status"], metrics["t2"] = _t2(r, p, k, t)

    except NumericalUnresolved as exc:
        metrics["t2"] = T2(reason=str(exc))

    return metrics


@torch.no_grad()
def event_metrics(reference: BoundaryBlocks, prediction: Prediction | None, k: int,
                  update_u: Tensor, update_v: Tensor, tolerances: MeasurementTolerances,
                  *, x: Tensor) -> EventMetrics:  # fmt: skip
    """Measure one selected event in augmented [U,V] axes, retaining signed errors.

    Eta and signed contractions use only the directly differentiated blocks.
    The optional prediction supplies the sensitivity alpha, the full residual
    and the two bias–weight submatrices for independent comparisons.
    """

    shape, sides = _validate_event(reference, k, update_u, update_v, x)
    metrics, be, reason = _reference_metrics(
        reference, k, update_u, update_v, tolerances, sides
    )

    if prediction is None:
        return metrics

    return _prediction_metrics(
        metrics, prediction, reference, k, be, reason, tolerances, x, shape
    )


class SeedSummary(TypedDict):
    """Median of measurable events in one run and its margin above the cutoff."""

    seed: int
    selected: int
    measurable: int

    median: float | None
    threshold_margin: float | None
    above_threshold: bool | None


class Cohort(TypedDict):
    """Ten-run diagnostic decision with a separate outcome for missing medians."""

    status: Literal["positive", "negative", "insufficient_data"]
    positive_seeds: int
    seeds: list[SeedSummary]


def cohort_verdict(
    declared_seeds: Sequence[int],
    events_by_seed: Mapping[int, Sequence[EtaObservation]],
) -> Cohort:
    """Aggregate preselected observations into ten equally weighted seed medians."""

    invalid = len(declared_seeds) != 10 or len(set(declared_seeds)) != 10
    invalid = invalid or any(type(s) is not int for s in declared_seeds)

    invalid = invalid or any(
        type(s) is not int or s not in declared_seeds for s in events_by_seed
    )
    if invalid:
        raise ValueError("expected ten distinct seeds and results from those seeds")

    seeds = [
        _seed_summary(seed, events_by_seed.get(seed, ())) for seed in declared_seeds
    ]

    n = sum(s["above_threshold"] is True for s in seeds)
    status: Literal["positive", "negative", "insufficient_data"]

    if any(s["median"] is None for s in seeds):
        status = "insufficient_data"
    else:
        status = "positive" if n >= 9 else "negative"

    return Cohort(positive_seeds=n, seeds=seeds, status=status)


def _resolved_eta(value):
    """Accept only finite nonnegative numerical observations of eta."""
    invalid = type(value) not in (int, float) or value is None
    invalid = invalid or not math.isfinite(value) or value < 0
    if invalid:
        raise ValueError("invalid resolved eta")

    return value


def _eta_values(rows: Sequence[EtaObservation]):
    """Sort measured errors and require null values for unmeasured events."""
    values = []

    for row in rows:
        value, status = row["eta_f"], row["eta_status"]
        if status == "resolved":
            values.append(_resolved_eta(value))

        elif status not in ("unresolved", "undefined") or value is not None:
            raise ValueError("expected named nonmeasurement with null eta")

    values.sort()
    return values


def _seed_summary(seed: int, rows: Sequence[EtaObservation]) -> SeedSummary:
    """Compare the unrounded median with the cutoff before exporting floats."""
    values = _eta_values(rows)
    midpoint = None

    if values:
        lo, hi = values[(len(values) - 1) // 2], values[len(values) // 2]
        # Average exact binary inputs before one rounding, avoiding overflow.
        midpoint = (Fraction(lo) + Fraction(hi)) / 2

    out = cast(SeedSummary, dict(seed=seed, selected=len(rows), measurable=len(values)))
    out["median"] = None if midpoint is None else float(midpoint)

    out["threshold_margin"] = (
        None if midpoint is None else float(midpoint - Fraction(0.10))
    )
    out["above_threshold"] = None if midpoint is None else midpoint > Fraction(0.10)
    return out
