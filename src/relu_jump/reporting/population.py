"""Compare directional and matrix errors on every eligible training segment.

The first twelve ranks of each run form the sample for the paper tables.
Both populations use the same interval endpoints. Exact binary64 fractions
preserve strict inequalities through the two central terms of an even median.
"""

import json
from collections import defaultdict
from fractions import Fraction
from math import isfinite
from statistics import median

from relu_jump import WIDTHS
from relu_jump.archive.files import digest, member

from .verify import DATA, check_panels, csv_rows, identity, indexed, require, run_name

EVIDENCE_SHA = "0237e68d0cf6710749d12a2c653059d91468f4765a435a06f248115860071810"

FIELDS = "run rank example_id step_before neuron root_f64_hex event_key".split()
FIELDS += ["k", "direction"]
FIELDS += "eta_lo eta_hi R_lo R_hi M_step_lo M_step_hi E_step_lo E_step_hi".split()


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


def _sample(row, event, response):
    """Match both norms as well as the error bounds at each selected crossing."""
    key = row["event_key"]
    require(row["rank"] == event["selection_rank"], key + ": sample rank")
    for name in ("direction", "k", "eta_lo", "eta_hi"):
        require(row[name] == event[name], f"{key}: sample {name}")

    for name, alias in (("M_step", "a"), ("E_step", "e"), ("R", "R")):
        for side in ("_lo", "_hi"):
            require(row[name + side] == response[alias + side], f"{key}: sample {name}")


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
    return groups


def _medians(group):
    """Bound the gap between the run medians from the two nearest endpoints."""
    lower = median(eta[0] for eta, _ in group)
    upper = median(r[1] for _, r in group)
    below = sum(r[1] < eta[0] for eta, r in group)
    above_one = sum(r[0] > 1 for _, r in group)

    counts = dict(n=len(group), R_lt_eta=below, R_gt_eta=len(group) - below)
    counts.update(
        R_gt_one=above_one, median_eta_lo=float(lower), median_R_hi=float(upper)
    )
    return dict(counts, gap_pp=float(100 * (lower - upper)), separated=lower > upper)


def _summary(groups):
    """Count events directly and compare medians separately within each run."""
    stats = {name: _medians(group) for name, group in groups.items()}
    fields = ("n", "R_lt_eta", "R_gt_eta", "R_gt_one")
    totals = {k: sum(s[k] for s in stats.values()) for k in fields}

    gap = min(s["gap_pp"] for s in stats.values())
    separated = sum(s["separated"] for s in stats.values())
    totals.update(separated_runs=separated, runs=len(stats), min_gap_pp=gap)
    return dict(totals, per_run=stats)


def summarize(rows, root=DATA):
    """Verify the nested samples and summarize their strict interval orderings."""
    groups = _inventory(rows, root)
    events = indexed(root, "events.csv")
    responses = indexed(root, "response.csv")
    selected = {r["event_key"]: r for g in groups.values() for r in g[:12]}

    keys = {key for key, row in events.items() if row["series"] in ("2", "3")}
    require(
        len(keys) == 324 and selected.keys() == keys == responses.keys(), "sample keys"
    )

    for key, row in selected.items():
        _sample(row, events[key], responses[key])

    full = {name: list(map(bounds, g)) for name, g in groups.items()}
    sample = {name: g[:12] for name, g in full.items()}
    return {"selected": _summary(sample), "all": _summary(full)}


def verify(root=DATA):
    """Reconcile the archived AD counts and training windows with the interval data."""
    summary = summarize(csv_rows(root, "population.csv"), root)
    raw = member(root.parent, "data/evidence/population.json").read_bytes()
    require(digest(raw) == EVIDENCE_SHA, "population evidence checksum")
    evidence = json.loads(raw)

    ad = evidence["autograd"]
    full = summary["all"]
    require(not ad["mismatches"], "direct comparison mismatches")
    for key in ("n", "R_lt_eta", "R_gt_one"):
        require(ad[key] == full[key], "direct comparison: " + key)

    training = evidence["training"]["per_run"]
    require(training.keys() == full["per_run"].keys(), "repeated runs")
    for name, run in training.items():
        n = full["per_run"][name]["n"]
        require(run["ok"] and run["eligible"] == run["matched"] == n, name + ": replay")

    return {
        name: {k: v for k, v in stats.items() if k != "per_run"}
        for name, stats in summary.items()
    }
