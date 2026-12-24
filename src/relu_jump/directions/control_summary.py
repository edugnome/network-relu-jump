"""Compare observed errors with control medians within and across training runs.

At fixed step length, the spherical RMS of ||Sξ|| is proportional to ||S||F. Thus
eta equals RMS(||Eξ||) / RMS(||Mξ||). A small relative error can coexist with an
above-RMS residual response.
"""

import hashlib
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from statistics import median

KINDS = ("sphere", "normal", "row", "other")
SEED_PREFIX = "direction-check-20261218"
SETTINGS = dict(scope="retrospective", series=[2, 3], samples_per_half=8192, halves=2)
SETTINGS.update(seed_prefix=SEED_PREFIX, other_steps=63, methods=list(KINDS))

SETTINGS.update(
    parent_archive_sha256="c309c7b0b26c3575b96a35e3400f8676c759cacc6b513f35ff0f52243b6bf614"
)


def need(ok, what):
    """Reject an inconsistent control comparison."""
    if not ok:
        raise ValueError(what)


def seeds(row):
    """Recover the two sample seeds from the run identity and step index."""
    parts = [SEED_PREFIX, row["network"], row["dataset"]]
    parts.extend([row["seed"], row["step_before"]])
    prefix = "|".join(parts)

    return [
        int(hashlib.sha256(f"{prefix}|{i}".encode()).hexdigest()[:16], 16) % (1 << 63)
        for i in (0, 1)
    ]


def above_rms(row, rsp, field):
    """Decide whether a response norm exceeds its spherical RMS using bounds."""
    # Squared inequalities compare exact binary64 endpoints without rounding a root.
    a, b = map(F, row["M_norm"])
    c, d = map(F, row["step_norm"])
    need(0 < a <= b and 0 < c <= d, "invalid RMS denominator")

    if field == "e":
        a *= F(row["eta_lo"])
        b *= F(row["eta_hi"])
    lo, hi = (F(float(rsp[field + "_" + end])) for end in ("lo", "hi"))
    n = row["dimension"]

    need(
        lo * lo * n > (b * d) ** 2 or hi * hi * n < (a * c) ** 2,
        "unresolved RMS comparison",
    )

    val = row["actual_E_over_rms" if field == "e" else "actual_H_over_rms"]
    middle = math.sqrt(n) * float((lo / (b * d) + hi / (a * c)) / 2)
    need(math.isclose(val, middle, rel_tol=1e-10), "RMS mismatch")
    return lo * lo * n > (b * d) ** 2


def _validate_baseline(row, event, rsp):
    """Match the event, reference errors and geometric constraints to the run."""
    identity = ("event_key", "seed", "network", "dataset", "series", "selection_rank")
    location = ("example_id", "step_before", "neuron")
    status = ("direction", "matrix_status", "k")

    need(
        all(row[k] == event[k] for k in identity + location + status),
        "control identity",
    )
    need(row["seeds"] == seeds(event), "control generator")

    need(
        row["dimension"] == (104 if event["network"] == "A" else 400),
        "control dimension",
    )

    need(
        0 <= row["geom_error"] < 1e-12 and 0 <= row["G_error"] < 1e-12,
        "projection or Jacobian",
    )

    need(
        0 < row["normal_radius"] <= 1 and 0 < row["row_radius"] <= 1,
        "degenerate control",
    )

    baseline = all(row[k] == float(event[k]) for k in ("eta", "eta_lo", "eta_hi"))
    need(
        baseline and all(row[k] == float(rsp[k]) for k in ("R", "R_lo", "R_hi")),
        "changed control baseline",
    )


def _validate_half(v):
    """Reconcile the pooled count and median with both independent batches."""
    h = v["half"]

    need(
        len(h) == 2 and all(0 <= w["cdf"] <= 1 and w["q50"] >= 0 for w in h),
        "half records",
    )

    need(sum(w["cdf"] for w in h) * 8192 == v["below"], "half counts")
    need(
        min(w["q50"] for w in h) <= v["q50"] <= max(w["q50"] for w in h), "half medians"
    )


def validate_record(row, event, rsp):
    """Validate sample sizes, quantiles and strict median order in each control."""
    _validate_baseline(row, event, rsp)
    need(set(row["control"]) == set(KINDS), "control types")

    for kind, v in row["control"].items():
        n = 63 if kind == "other" else 16384
        need(v["n"] == n and v["equal"] == 0, "direction quota or tie")

        ordered = 0 < v["min_norm"] and 0 < v["min_scale"]
        ordered = ordered and 0 <= v["q05"] <= v["q50"] <= v["q95"] < math.inf

        need(
            ordered and 0 <= v["q50_lo"] <= v["q50"] <= v["q50_hi"] < math.inf,
            "control median",
        )

        for name in ("below", "below_eta"):
            need(
                0 <= v[name + "_min"] <= v[name] <= v[name + "_max"] <= n,
                "direction count",
            )

        need(
            row["R_hi"] < v["q50_lo"] or row["R_lo"] > v["q50_hi"],
            "ambiguous numerical order",
        )

        # With exactly half the sample below the step error, the middle pair
        # determines the median order.
        if v["below"] * 2 != n:
            need((v["below"] * 2 < n) == (row["R"] < v["q50"]), "direction rank")
        if kind != "other":
            _validate_half(v)


def compare_run(pairs):
    """Compare each step to its control, then subtract the two run medians."""
    actual, controls = zip(*pairs, strict=True)
    observed, baseline = median(actual), median(controls)
    below = sum(x < y for x, y in zip(actual, controls, strict=True))

    stats = dict(R_lt_control=below, median_R=float(observed))
    stats["median_control"] = float(baseline)
    stats["control_gap_pp"] = float(100 * (baseline - observed))
    return stats


def compare_runs(runs):
    """Give each trajectory one vote in the median gap, regardless of event count."""
    gaps = []
    events = 0

    for run in runs:
        events += run["R_lt_control"]
        gaps.append(run["control_gap_pp"])
    return events, sum(gap > 0 for gap in gaps), median(gaps)


def summarize(entries, kind, direct):
    """Count lower step errors and report the median run gap in percentage points."""
    slots = defaultdict(list)
    selected = [
        v for v in entries if not direct or v["matrix_status"] == "checked_fp64"
    ]

    for v in selected:
        c = v["control"][kind]
        need(v["R_hi"] < c["q50_lo"] or v["R_lo"] > c["q50_hi"], "control order")
        slots[v["network"], v["dataset"], v["seed"]].append((v, c))

    need(
        len(slots) == 27 and len(selected) == (320 if direct else 324),
        "control population",
    )

    runs = []

    for g in slots.values():
        need(10 <= len(g) <= 12 if direct else len(g) == 12, "controls per run")
        a, b = [median(F(x["R_" + tag]) for x, _ in g) for tag in ("lo", "hi")]
        c, d = [median(F(y["q50_" + tag]) for _, y in g) for tag in ("lo", "hi")]

        need(b < c or d < a, "ambiguous run medians")
        runs.append(compare_run((F(x["R"]), F(y["q50"])) for x, y in g))

    return compare_runs(runs)


def _validate_split(vals, kind):
    """Count reversals of event and run comparisons between the random batches."""

    changed = sum(
        (r["R"] < r["control"][kind]["half"][0]["q50"])
        != (r["R"] < r["control"][kind]["half"][1]["q50"])
        for r in vals
    )

    need(changed == {"sphere": 0, "normal": 1, "row": 3}[kind], "split sample")
    slots = defaultdict(list)

    for r in vals:
        slots[r["network"], r["dataset"], r["seed"]].append(r)

    def below_half(g, i):
        """Compare a run's step median with the control median from batch i."""
        return median(F(r["R"]) for r in g) < median(
            F(r["control"][kind]["half"][i]["q50"]) for r in g
        )

    changed_runs = sum(below_half(g, 0) != below_half(g, 1) for g in slots.values())
    need(changed_runs == int(kind == "row"), "split run results")


def _validate_rms(items, later, responses):
    """Count above-RMS responses, including large residuals when R < eta."""
    rms: Counter[str] = Counter()
    for k, row in items.items():
        validate_record(row, later[k], responses[k])
        e = above_rms(row, responses[k], "e")

        rms["E"] += int(e)
        rms["M"] += int(above_rms(row, responses[k], "a"))
        rms["E_and_smaller_R"] += int(e and row["R_hi"] < row["eta_lo"])
    need(rms == {"E": 211, "M": 285, "E_and_smaller_R": 187}, "RMS totals")


def verify(events, responses, items, protocol):
    """Match each control to its event before comparing errors within runs."""

    need(protocol["controls"] == SETTINGS, "protocol of control directions")
    later = {e["event_key"]: e for e in events if e["series"] in ("2", "3")}

    need(
        later.keys() == items.keys() == responses.keys() and len(later) == 324,
        "control coverage",
    )
    _validate_rms(items, later, responses)

    ordered = all(
        r["control"]["other"]["q50_hi"] < r["control"]["sphere"]["q50_lo"]
        for r in items.values()
    )
    need(ordered, "other steps versus sphere")

    result, counts = {}, {}
    vals = list(items.values())

    for kind in KINDS:
        events_lower, runs_lower, gap = summarize(vals, kind, False)
        direct_events, direct_runs, _ = summarize(vals, kind, True)
        counts[kind] = events_lower, runs_lower, direct_events, direct_runs
        (size,) = {v["control"][kind]["n"] for v in vals}

        result[kind] = size, events_lower, runs_lower, gap
        if kind != "other":
            _validate_split(vals, kind)

    expected = {"sphere": (293, 27, 289, 27), "normal": (226, 26, 224, 26)}
    expected.update(row=(144, 15, 141, 15), other=(180, 12, 178, 13))
    need(counts == expected, "direction comparisons")
    return result
