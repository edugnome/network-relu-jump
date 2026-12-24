"""Compare reduced automatic derivatives with cross-entropy intervals.

For each entry take the distance to the farther interval endpoint. The Frobenius
norm of these distances bounds the error. Divide by the norm of the
closest-to-zero entries to test relative accuracy.

Checked derivatives support both responses and spectra. If differentiation fails
the check, a complete set of interval centers supplies the responses.
"""

import math
import warnings
from fractions import Fraction
from sys import float_info
from typing import Any

import torch
from torch import Tensor

from relu_jump.hessian import compact, precision
from relu_jump.hessian.numeric import NumericalUnresolved

BLOCKS: tuple[str, ...] = ("h_active", "g_active", "h_inactive", "g_inactive")
BLOCKS += ("delta_h", "delta_g", "residual")

ATOL, RTOL = 1e-10, 1e-9
THRESHOLD = Fraction(1, 10)
type Row = dict[str, Any]
type Matrices = dict[str, Tensor]


def _norm(t: Tensor) -> float:
    """Compute the Frobenius norm on the reduced axes with scaled summation."""
    return math.hypot(*t.detach().reshape(-1).tolist())


def _normal_or_zero(x: float) -> bool:
    """Exclude subnormal and nonfinite values from relative comparisons."""
    return math.isfinite(x) and (x == 0 or abs(x) >= float_info.min)


def _rel(a: float, b: float) -> bool:
    """Compare positive magnitudes relative to the smaller, or accept two zeros."""
    if not (_normal_or_zero(a) and _normal_or_zero(b)):
        return False

    if min(a, b) <= 0:
        return a == b == 0
    return abs(a - b) / min(a, b) <= RTOL


def _threshold_offset(value: float, *, lower: bool) -> float:
    """Round the difference from the exact decimal threshold outwards."""
    exact = Fraction(value) - THRESHOLD
    rounded = float(exact)

    if (lower and rounded > exact) or (not lower and rounded < exact):
        return math.nextafter(rounded, -math.inf if lower else math.inf)
    return rounded


def _eta_admission(cert: Row) -> tuple[str, str | None, str | None]:
    """Determine whether eta is resolved and where it lies relative to 10%."""
    status, val, bounds = cert["eta_status"], cert["eta_f"], cert["eta_interval"]
    reason = cert.get("reason")

    if status != "resolved":
        if status not in ("unresolved", "undefined"):
            raise ValueError("unknown CE eta status")
        return status, reason, None

    if bounds is not None:
        lo, hi = bounds
    invalid = bounds is None or val is None or not _normal_or_zero(val)
    invalid = invalid or not 0 <= lo <= val <= hi or not _rel(lo, hi)

    if invalid:
        return "unresolved", "invalid, subnormal or wide CE eta interval", None

    if hi < THRESHOLD:
        relation = "below"
    elif lo > THRESHOLD:
        relation = "above"

    else:
        relation = "contains_threshold"
    return status, reason, relation


def _eta(cert: Row) -> Row:
    """Retain the original interval separately from the reported value of eta."""
    status, reason, relation = _eta_admission(cert)
    val, bounds = cert["eta_f"], cert["eta_interval"]

    out = dict(
        eta_status=status,
        eta_f=val if status == "resolved" else None,
        eta_interval=bounds if status == "resolved" else None,
    )

    finite_bounds = bounds is not None and all(math.isfinite(v) for v in bounds)
    out.update(
        ce_eta_interval=bounds if finite_bounds else None,
        ce_eta_status=cert["eta_status"],
    )

    denominators = {"resolved": "positive", "undefined": "zero"}
    denominator = denominators.get(cert["eta_status"], "unresolved")

    out.update(
        denominator_status=denominator,
        eta_source="ce_interval" if status != "unresolved" else None,
    )

    offset = None
    if relation is not None:
        lo, hi = bounds
        offset = (_threshold_offset(lo, lower=True), _threshold_offset(hi, lower=False))

    out.update(
        eta_reason=reason,
        threshold_relation=relation,
        eta_minus_threshold_interval=offset,
    )

    return out


def _tensor(t: Tensor, shape: tuple[int, int]) -> bool:
    """Match the expected reduced shape, CPU placement and dense FP64 format."""
    layout = isinstance(t, Tensor) and t.shape == shape and t.device.type == "cpu"
    return layout and t.dtype == torch.float64 and t.layout == torch.strided


def _entry_bounds(pair: tuple[Tensor, Tensor], shape: tuple[int, int]):
    """Bound each entry's magnitude and check its signed interval width."""
    lo, hi = pair
    if not (_tensor(lo, shape) and _tensor(hi, shape)):
        raise ValueError("CE block is not in the physical compact CPU FP64 axes")

    if not ((torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all()):
        raise NumericalUnresolved("nonfinite or reversed entry interval")

    for t in (lo, hi):
        if ((t != 0) & (t.abs() < float_info.min)).any():
            raise NumericalUnresolved("subnormal CE entry bound")

    low_abs = torch.maximum(lo, -hi).clamp_min(0)
    high_abs = torch.maximum(hi, -lo)
    width = hi - lo
    budget = ATOL + RTOL * low_abs

    if (width > budget).any():
        raise NumericalUnresolved("wide signed entry interval")
    return low_abs, high_abs, width, budget


def _bounds(pair: tuple[Tensor, Tensor], shape: tuple[int, int]):
    """Return representative entries, tolerances and Frobenius norm bounds."""
    lo, hi = pair
    low_abs, high_abs, width, budget = _entry_bounds(pair, shape)
    small, large = _norm(low_abs), _norm(high_abs)

    if not (_normal_or_zero(small) and _normal_or_zero(large)):
        raise NumericalUnresolved("unrepresentable CE block norm")
    if not _rel(small, large) or (small and _norm(width) / small > RTOL):
        raise NumericalUnresolved("wide relative signed block enclosure")

    center = (lo + width * 0.5).clamp(min=lo, max=hi)
    # Use zero to represent a tiny midpoint if the interval contains zero. Only
    # [0, 0] establishes an exact zero.
    center = torch.where(
        (lo <= 0) & (hi >= 0) & (center.abs() < float_info.min), 0.0, center
    )

    return center, budget, (small, large)


def _finite_float(val: float) -> float | None:
    """Express an out-of-range diagnostic as a missing value in the report."""
    return val if math.isfinite(val) else None


def _compare(ad: Tensor, center: Tensor, pair, budget: Tensor, norms) -> Row:
    """Bound signed AD error by the distance to the farther endpoint per entry."""
    lo, hi = pair
    d = ad - center
    worst = torch.maximum((ad - lo).abs(), (ad - hi).abs())
    n = _norm(ad)

    finite_norm = _normal_or_zero(n)
    entry_ok = bool((worst <= budget).all())
    range_ok = not bool(((ad != 0) & (ad.abs() < float_info.min)).any())
    # A sign-definite interval exposes underflow to zero in the AD result.
    range_ok &= not bool(((ad == 0) & ((lo > 0) | (hi < 0))).any())
    norm_ok = finite_norm and all(_rel(n, other) for other in norms)

    # Equal norms can hide a sign error. Compare the signed matrices too.
    error_f = _norm(worst)
    direction_ok = error_f / norms[0] <= RTOL if norms[0] else error_f == 0
    admitted = entry_ok and range_ok and norm_ok and direction_ok
    out: Row = dict(status="agree" if admitted else "mismatch", entries_ok=entry_ok)

    out.update(signed_frobenius_ok=direction_ok, range_ok=range_ok, norm_ok=norm_ok)
    out.update(ad_norm=_finite_float(n), ce_norm_range=norms)

    out.update(
        signed_diff_min=_finite_float(d.min().item()),
        signed_diff_max=_finite_float(d.max().item()),
    )

    out.update(
        signed_error_f=_finite_float(_norm(d)),
        max_abs_error_bound=_finite_float(worst.max().item()),
    )
    return out


def _ad_eta(ad: dict[str, Tensor] | None, eta: Row) -> tuple[str, float | None]:
    """Compare the AD norm ratio with both interval endpoints when defined."""
    if ad is None:
        return "unavailable", None

    num, den = _norm(ad["residual"]), _norm(ad["delta_h"])
    if not all(_normal_or_zero(x) for x in (num, den)):
        return "unrepresentable_norm", None

    if den == 0:
        undefined = num == 0 and eta["eta_status"] == "undefined"
        return "both_undefined" if undefined else "mismatch", None

    value = num / den
    if not _normal_or_zero(value) or (value == 0 and num > 0):
        return "unrepresentable_ratio", None

    interval = eta["eta_interval"]
    if interval is None:
        return "not_verified", value

    return ("agree" if all(_rel(value, end) for end in interval) else "mismatch", value)


def _candidate(point: compact.Point, shape: tuple[int, int]):
    """Collect all seven reduced AD matrices or explain a numerical failure."""
    try:
        # The raw entry point warns about bypassing this admission gate.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", compact.UncheckedFP64Warning)
            candidate = compact.direct(point)

        if set(candidate) != set(BLOCKS) or not all(
            _tensor(t, shape) for t in candidate.values()
        ):
            raise ValueError("AD block names or physical compact axes mismatch")

        if not all(torch.isfinite(t).all() for t in candidate.values()):
            raise NumericalUnresolved("nonfinite AD entry")
        return candidate, None

    except (NumericalUnresolved, OverflowError) as exc:
        return None, str(exc)


def _certificate(point: compact.Point) -> Row:
    """Preserve a failed interval calculation as an unresolved observation."""
    try:
        return dict(precision.enclose_ce(point))

    except (NumericalUnresolved, OverflowError) as exc:
        out = dict(sides=None, eta_status="unresolved", eta_f=None, eta_interval=None)
        out["reason"] = str(exc)
        return out


def _check_block(pair, shape, candidate, ad_reason):
    """Check one signed block, separating proven zeros from uncertain signs."""
    try:
        center, budget, norms = _bounds(pair, shape)

    except NumericalUnresolved as exc:
        return None, dict(
            status="unresolved_interval", reason=str(exc), signed_error_f=None
        )

    if candidate is None:
        check = dict(status="no_ad", reason=ad_reason, ce_norm_range=norms)
        check["signed_error_f"] = None

    else:
        check = _compare(candidate, center, pair, budget, norms)

    lo, hi = pair

    check.update(
        interval_max_width=float((hi - lo).max()),
        exact_zero_entries=int(((lo == 0) & (hi == 0)).sum()),
        sign_indeterminate_entries=int(((lo <= 0) & (hi >= 0) & (lo != hi)).sum()),
    )

    return center, check


def _check_blocks(cert: Row, shape, candidate: Matrices | None, ad_reason):
    """Report each block's accuracy and collect available interval centers."""
    sides = cert.get("sides")
    checks: Row = {}
    centers: Matrices = {}

    for name in BLOCKS:
        if sides is None or sides.get(name) is None:
            checks[name] = dict(status="no_certificate", reason=cert.get("reason"))
            checks[name]["signed_error_f"] = None
            continue

        raw = None if candidate is None else candidate[name]
        center, checks[name] = _check_block(sides[name], shape, raw, ad_reason)
        if center is not None:
            centers[name] = center
    return checks, centers


def _select(candidate: Matrices | None, checks: Row, centers: Matrices, ratio_status):
    """Select a complete set of AD blocks or a complete set of interval centers."""
    good = all(c["status"] == "agree" for c in checks.values())
    ratio_ok = ratio_status in ("agree", "both_undefined")
    if good and ratio_ok:
        return "checked_fp64", candidate, None

    issues = [
        f"{k}: {c.get('reason') or c['status']}"
        for k, c in checks.items()
        if c["status"] != "agree"
    ]

    if not ratio_ok:
        issues.append("AD eta: " + ratio_status)

    reason = "; ".join(issues)
    if len(centers) == len(BLOCKS):
        return "ce_interval_fallback", centers, reason
    return "unresolved", None, reason


def measure(point: compact.Point) -> Row:
    """Check seven reduced matrices and report which set passed together.

    Only ``matrices`` is selected output. ``ad_candidate`` is raw diagnostic
    data, including on fallback or refusal. Interval midpoints approximate
    coefficients; only singleton [0,0] bounds certify exact zeros.
    """
    m = len(point.h_exact)
    shape = (m, len(point.w_exact) * (m + 1))

    candidate, ad_reason = _candidate(point, shape)
    cert = _certificate(point)
    eta = _eta(cert)

    ratio_status, ratio = _ad_eta(candidate, eta)
    checks, centers = _check_blocks(cert, shape, candidate, ad_reason)
    status, chosen, reason = _select(candidate, checks, centers, ratio_status)
    out = dict(**eta, matrix_status=status, matrices=chosen, matrix_reason=reason)

    out.update(matrix_intervals=cert.get("sides"), block_checks=checks)
    out.update(ad_candidate=candidate, ad_reason=ad_reason)
    out.update(ad_eta_f=ratio, ad_eta_status=ratio_status)

    validation = (
        "not_tested" if status == "checked_fp64" else "not_established_ce_dependent"
    )
    out.update(t1_validation=validation)
    return out
