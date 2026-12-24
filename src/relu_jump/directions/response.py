"""Bound the directional error R(ξ) = ||Eξ||F / ||Mξ||F for one recorded step.

The endpoints determine only the increment ξ. Both derivatives act at the
same boundary point. The fields a, b and e enclose the norms of Mξ, M_Gξ
and Eξ, respectively. Reduced first-layer coordinates preserve these norms.
"""

import math
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction as F
from statistics import median


def require(ok, message):
    """Reject inconsistent records before aggregating directional errors."""
    if not ok:
        raise ValueError(message)


def outward(q, up):
    """Round an exact endpoint to a finite float on the requested side."""
    x = float(q)
    if (up and x < q) or (not up and x > q):
        x = math.nextafter(x, math.inf if up else -math.inf)

    require(math.isfinite(x), "nonfinite bound")
    return x


def quotient(e, a):
    """Return bounds and midpoint for the ratio of two nonnegative norms.

    A zero denominator makes R undefined. An interval from zero to a positive
    upper bound leaves R unresolved at the available precision.
    """
    # Binary64 bounds are exact rational inputs; rounding widens the quotient.
    for lo, hi in (e, a):
        require(0 <= lo <= hi and math.isfinite(hi), "unordered response bounds")
    require(a[1] > 0, "undefined response: zero denominator")
    require(a[0] > 0, "unresolved response: denominator may be zero")

    lo = outward(F(e[0]) / F(a[1]), False)
    hi = outward(F(e[1]) / F(a[0]), True)
    require((F(hi) - F(lo)) * 10**6 <= F(hi), "unresolved response: wide ratio")
    return lo, hi, float((F(lo) + F(hi)) / 2)


def _response_norm(ar, bounds, step):
    """Enclose the response norm by accumulating interval products row by row."""
    from relu_jump.hessian.precision import _binary

    def component(lower, upper):
        """Enclose a row's signed action before squaring it for the norm."""
        pairs = zip(lower, upper, step, strict=True)

        terms = (
            ar.mul((Decimal.from_float(a), Decimal.from_float(b)), t)
            for a, b, t in pairs
            if a or b
        )

        return ar.total(terms)

    lo, hi = bounds
    rows = zip(lo.tolist(), hi.tolist(), strict=True)
    squares = (ar.square(component(lower, upper)) for lower, upper in rows)
    return _binary(ar.sqrt(ar.total(squares)))


def compute(left, right, intervals):
    """Apply each CE interval block to the exact V increment, including biases."""

    from relu_jump.hessian.precision import _Arithmetic

    ar = _Arithmetic()
    u = left.flatten().tolist()
    v = right.flatten().tolist()
    step = [ar.scalar(F(y) - F(x)) for x, y in zip(u, v, strict=True)]

    fields = [("a", "delta_h"), ("b", "delta_g"), ("e", "residual")]
    return {name: _response_norm(ar, intervals[field], step) for name, field in fields}


def fields(norms):
    """Flatten norm intervals and derive the bounds and midpoint of R."""
    result = {}
    for key, pair in norms.items():
        for side, value in zip(("lo", "hi"), pair, strict=True):
            result[key + "_" + side] = value

    result["R_lo"], result["R_hi"], result["R"] = quotient(norms["e"], norms["a"])
    return result


def values(row):
    """Parse paired response bounds and the reported directional ratio."""
    keys = ("a_lo", "a_hi", "b_lo", "b_hi", "e_lo", "e_hi", "R_lo", "R_hi", "R")
    return {key: float(row[key]) for key in keys}


def _check_response(event, row):
    """Match an observation to its event and check the response triangle."""
    key = event["event_key"]
    identity = ("network", "dataset", "seed", "selection_rank", "matrix_status")
    require(all(row[k] == event[k] for k in identity), "response identity: " + key)

    x = values(row)
    norms = {k: (x[k + "_lo"], x[k + "_hi"]) for k in "abe"}

    for k, (lo, hi) in norms.items():
        require(0 <= lo <= hi and math.isfinite(hi), "invalid norm: " + key)
        upper_sum = sum(F(norms[j][1]) for j in norms if j != k)
        require(F(lo) <= upper_sum, "inconsistent response triangle: " + key)

    require(fields(norms) == x, "inconsistent response ratio: " + key)
    require(x["R_hi"] < 1 or x["R_lo"] > 1, "uncertain comparison to one")
    return x


def _check_exception(above):
    """Identify the single R above one and check rounding across its intervals."""
    require(len(above) == 1, "occurrences above one")
    run, event, x = above[0]
    identity = run == ("C/fashion_mnist", "12001") and event["selection_rank"] == "8"

    identity = identity and event["matrix_status"] == "checked_fp64"
    require(identity and event["k"] == "8", "example identity")

    ratios = [((x["R_lo"], x["R_hi"]), "120.62")]
    ratios.append(((float(event["eta_lo"]), float(event["eta_hi"])), "78.04"))
    ratios.append(((float(event["f_lo"]), float(event["f_hi"])), "1.61"))
    for pair, printed in ratios:
        require(all(f"{100 * t:.2f}" == printed for t in pair), "example precision")


def _run_medians(by_run, direct):
    """Bound the median of each run, optionally using only checked AD blocks."""
    cells = defaultdict(list)
    n = 0

    for (cell, seed), group in by_run.items():
        require(len(group) == 12, "response quota")

        used = [
            (e, t)
            for e, t in group
            if not direct or e["matrix_status"] == "checked_fp64"
        ]

        n += len(used)
        lo, hi = (median(F(t[field]) for _, t in used) for field in ("R_lo", "R_hi"))
        gap = median(F(float(e["eta_lo"])) for e, _ in used) - hi
        require(gap > F(118, 10000), "run median gap: " + cell + "/" + seed)
        cells[cell].append((lo, hi))

    require(len(cells) == 9 and n == (320 if direct else 324), "response counts")
    return cells


def _summary(by_run):
    """Round the median of run medians only when both bounds agree in percent."""
    summary = {}
    for direct in (False, True):
        cells = _run_medians(by_run, direct)

        for cell, group in sorted(cells.items()):
            require(len(group) == 3, "response runs per cell")
            lo, hi = (median(v) for v in zip(*group, strict=True))

            require(
                round(lo * 10000) == round(hi * 10000), "response rounding: " + cell
            )

            pct = f"{100 * float((lo + hi) / 2):.2f}"

            if not direct:
                summary[cell] = pct
            else:
                expected = "4.11" if cell == "C/digits" else summary[cell]
                require(pct == expected, "response sensitivity: " + cell)

    return summary


def verify(events, responses):
    """Validate the fixed later-series population and return per-cell percentages."""

    later = [e for e in events if e["series"] in ("2", "3")]
    coverage = len(later) == len(responses) == 324

    require(
        coverage and {e["event_key"] for e in later} == set(responses),
        "response coverage",
    )

    steps = {(e["network"], e["dataset"], e["seed"], e["step_before"]) for e in later}
    examples = {(e["dataset"], e["example_id"]) for e in later}
    require(len(steps) == 293 and len(examples) == 109, "step and example counts")
    by_run = defaultdict(list)
    above = []

    counts: defaultdict[str, int] = defaultdict(int)
    for event in later:
        row = responses[event["event_key"]]
        run = event["network"] + "/" + event["dataset"], event["seed"]
        x = _check_response(event, row)

        if x["R_lo"] > 1:
            above.append((run, event, x))
        if x["R_hi"] < float(event["eta_lo"]):
            counts["below"] += 1

        elif x["R_lo"] > float(event["eta_hi"]):
            counts["above"] += 1
        else:
            raise ValueError("uncertain comparison with eta")
        by_run[run].append((event, x))

    require(
        len(by_run) == 27 and counts == {"below": 282, "above": 42},
        "paired comparisons",
    )

    _check_exception(above)
    return _summary(by_run)
