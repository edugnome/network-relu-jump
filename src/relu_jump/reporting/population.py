"""Compare directional and matrix errors on every eligible training segment.

The first twelve ranks of each run form the sample for the paper tables.
Both populations use the same interval endpoints. Exact binary64 fractions
preserve strict inequalities through the two central terms of an even median.
"""

import json
from collections import defaultdict
from fractions import Fraction
from math import isclose, isfinite
from statistics import median

from relu_jump import WIDTHS
from relu_jump.archive.files import digest, member
from relu_jump.directions import control_summary

from .verify import DATA, check_panels, csv_rows, identity, indexed, require, run_name

EVIDENCE_SHA = "35c18dcd6557195e3d4258c5efa31a53ea0f3ac7ba2eca7846bfc40f7b51c772"

SLOTS = [f"R_{i:02d}" for i in range(64)]

EXACT = "run rank example_id step_before neuron root_f64_hex event_key".split()
EXACT += ["k", "direction"]
EXACT += "eta_lo eta_hi R_lo R_hi M_step_lo M_step_hi E_step_lo E_step_hi R".split()
FIELDS = [*EXACT, "R_other_median", *SLOTS]


def article_runs(root=DATA):
    """Keep the 40-example panels in the order of the recorded training windows."""
    return [r for r in csv_rows(root, "runs.csv") if r["series"] in ("2", "3")]


def bounds(row):
    """Enclose the quotient of the two norm intervals and resolve both comparisons."""
    key = row["event_key"]
    values = {}
    for field in ("eta", "R", "M_step", "E_step"):
        lo, hi = (float(row[field + side]) for side in ("_lo", "_hi"))

        require(0 < lo <= hi and isfinite(hi), f"{key}: {field} bounds")
        values[field] = Fraction(lo), Fraction(hi)

    lower, upper = values["R"]
    m, e = values["M_step"], values["E_step"]
    require(lower * m[1] <= e[0] and upper * m[0] >= e[1], key + ": norm ratio")

    eta = values["eta"]
    require(upper < eta[0] or lower > eta[1], key + ": overlapping error intervals")
    require(upper < 1 or lower > 1, key + ": R may equal one")
    return eta, (lower, upper)


def control_values(row):
    """Return the 63 off-step values in the chronological order of the window."""
    return [float(row[k]) for k in SLOTS if row[k] != ""]


def _observation(row, first):
    """Recover the observed ratio and its control at the same boundary point."""
    eta, ratio = bounds(row)
    key = row["event_key"]

    offset = int(row["step_before"]) - first
    empty = [i for i, field in enumerate(SLOTS) if row[field] == ""]
    require(empty == [offset], key + ": excluded step")

    values = control_values(row)
    require(all(isfinite(v) and v >= 0 for v in values), key + ": invalid control")
    other = median(values)
    require(other == float(row["R_other_median"]), key + ": control median")

    lo, hi = ratio
    actual = float((lo + hi) / 2)
    require(actual == float(row["R"]), key + ": observed step")
    require(hi < other or lo > other, key + ": unresolved control order")
    return eta, ratio, (actual, other)


def _sample(row, event, response, control):
    """Match both norms, error intervals and the Table 3 control at each selected rank."""
    key = row["event_key"]
    require(row["rank"] == event["selection_rank"], key + ": sample rank")
    for name in ("direction", "k", "eta_lo", "eta_hi"):
        require(row[name] == event[name], f"{key}: sample {name}")

    for name, alias in (("M_step", "a"), ("E_step", "e"), ("R", "R")):
        for side in ("_lo", "_hi"):
            require(row[name + side] == response[alias + side], f"{key}: sample {name}")

    other = control["control"]["other"]
    value = float(row["R_other_median"])
    same = isclose(other["q50"], value, rel_tol=1e-10, abs_tol=1e-13)
    require(other["n"] == 63 and same, key + ": sample control")


def _inventory(rows, root):
    """Pair the complete ranked detector output with the interval measurements."""
    runs = {run_name(r): r for r in article_runs(root)}
    candidates = [r for r in csv_rows(root, "candidates.csv") if r["run"] in runs]
    require(len(runs) == 27 and len(rows) == len(candidates) == 3909, "coverage")

    protocol = json.loads((root / "protocol.json").read_bytes())
    panels, _ = check_panels(root, protocol)
    groups: defaultdict[str, list[dict]] = defaultdict(list)
    previous: dict[str, tuple[str, str]] = {}

    for row, candidate in zip(rows, candidates, strict=True):
        name = candidate["run"]
        require(list(row) == FIELDS and None not in row.values(), name + ": columns")
        require(candidate.items() <= row.items(), name + ": candidate coordinates")

        run = runs[name]
        order = identity(candidate, run, panels, protocol)
        require(name not in previous or previous[name] < order, name + ": hash order")
        previous[name] = order

        require(row["rank"] == str(len(groups[name]) + 1), name + ": rank")
        require(0 < int(row["k"]) <= WIDTHS[run["network"]][0], name + ": active count")
        valid = row["direction"] in ("inactive-to-active", "active-to-inactive")
        require(valid, name + ": direction")
        groups[name].append(row)

    for name, run in runs.items():
        require(len(groups[name]) == int(run["eligible"]), name + ": eligible count")
    return groups, runs


def _medians(group):
    """Compare a run's step errors with both matrix errors and control medians."""
    matrices, steps, pairs = zip(*group, strict=True)
    lower = median(eta[0] for eta in matrices)
    upper = median(r[1] for r in steps)
    below = sum(r[1] < eta[0] for eta, r, _ in group)

    stats = control_summary.compare_run(pairs)
    stats.update(n=len(group), R_lt_eta=below, R_gt_eta=len(group) - below)
    stats["R_gt_one"] = sum(r[0] > 1 for r in steps)
    stats.update(median_eta_lo=float(lower), median_R_hi=float(upper))
    return dict(stats, gap_pp=float(100 * (lower - upper)), separated=lower > upper)


def _summary(groups):
    """Count events directly and compare medians separately within each run."""
    stats = {name: _medians(group) for name, group in groups.items()}
    fields = ("n", "R_lt_eta", "R_gt_eta", "R_gt_one")
    totals = {k: sum(s[k] for s in stats.values()) for k in fields}

    gap = min(s["gap_pp"] for s in stats.values())
    separated = sum(s["separated"] for s in stats.values())
    totals.update(separated_runs=separated, runs=len(stats), min_gap_pp=gap)

    below, runs, contrast = control_summary.compare_runs(stats.values())
    totals.update(R_lt_control=below, runs_below_control=runs)
    return dict(totals, median_control_gap_pp=contrast, per_run=stats)


def summarize(rows, root=DATA):
    """Use the same measurements for the complete runs and their first twelve ranks."""
    groups, runs = _inventory(rows, root)
    events = indexed(root, "events.csv")
    responses = indexed(root, "response.csv")
    controls = indexed(root, "controls.jsonl")

    selected = {r["event_key"]: r for g in groups.values() for r in g[:12]}
    keys = {key for key, row in events.items() if row["series"] in ("2", "3")}
    require(len(keys) == 324 and keys == responses.keys() == controls.keys(), "sample")
    require(selected.keys() == keys, "sample keys")

    for key, row in selected.items():
        _sample(row, events[key], responses[key], controls[key])

    full = {}
    for name, group in groups.items():
        first = int(runs[name]["first_step"])
        full[name] = [_observation(row, first) for row in group]
    sample = {name: group[:12] for name, group in full.items()}

    return {"selected": _summary(sample), "all": _summary(full)}


def check_ad(summary, ad):
    """Check every reported comparison and the control discrepancies in Appendix A."""
    require(not ad["mismatches"], "direct comparison mismatches")
    full = summary["all"]
    for key in ("n", "R_lt_eta", "R_gt_one"):
        require(ad[key] == full[key], "direct comparison: " + key)

    direct = ad["other_steps"]
    require(direct["n_controls"] == full["n"] * 63, "direct control coverage")
    require(0 <= direct["max_abs_error"] <= 2.01e-9, "direct control error")

    for name in ("selected", "all"):
        reference, measured = summary[name], direct[name]
        for field in ("n", "R_lt_control", "runs_below_control"):
            require(reference[field] == measured[field], name + ": " + field)

        error = abs(reference["median_control_gap_pp"] - measured["median_gap_pp"])
        require(error <= 1e-7, name + ": direct median gap in percentage points")


def verify(root=DATA):
    """Reconcile the archived AD counts and training windows with the interval data."""
    summary = summarize(csv_rows(root, "population.csv"), root)
    raw = member(root.parent, "data/evidence/population.json").read_bytes()
    require(digest(raw) == EVIDENCE_SHA, "population evidence checksum")
    evidence = json.loads(raw)

    check_ad(summary, evidence["autograd"])
    training = evidence["training"]["per_run"]
    full = summary["all"]["per_run"]
    require(training.keys() == full.keys(), "repeated runs")

    for name, run in training.items():
        n = full[name]["n"]
        require(run["ok"] and run["eligible"] == run["matched"] == n, name + ": replay")

    return {
        name: {k: v for k, v in stats.items() if k != "per_run"}
        for name, stats in summary.items()
    }
