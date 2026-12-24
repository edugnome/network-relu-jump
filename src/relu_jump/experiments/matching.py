"""Locate the article's sample on another trajectory of the same network.

The archived root determines the original hash rank. Once that sample is
fixed, the run, example, update and switching unit identify a crossing.
The interval calculation covers all eligible events. The first twelve
ranks in each run define the sample for the detailed comparisons.
"""

import torch

from relu_jump.archive import windows
from relu_jump.archive.files import encode
from relu_jump.reporting.verify import DATA, csv_rows, require, run_name, sha

from . import reproduce as rep

# Absolute replication limits in native weight units and normalized step time.
WEIGHT_ATOL = 1e-9
ROOT_ATOL = 1e-9


def _index(network, events):
    """Require a unique crossing at each discrete event location."""
    result = {}

    for event in events:
        key = event.event_id.location(network)
        require(key not in result, f"ambiguous crossing: {key}")
        result[key] = event
    return result


def _masks(event):
    """Compare all hidden units on both sides in chronological order."""
    b = event.branches
    return b.u_mask, b.left_v, b.right_v


def match(network, reference, observed, report):
    """Record missing, extra and shifted crossings before any measurement."""
    original = _index(network, reference)
    fresh = _index(network, observed)
    common = original.keys() & fresh.keys()
    report.update(eligible=len(fresh), matched=len(common))

    report["missing"] = sorted(original.keys() - fresh.keys())
    report["extra"] = sorted(fresh.keys() - original.keys())
    errors = {}
    changed = []

    for key in sorted(common):
        a, b = original[key], fresh[key]
        errors[key] = abs(a.event_id.fraction - b.event_id.fraction)
        if a.direction != b.direction or _masks(a) != _masks(b):
            changed.append(key)

    report["changed_masks"] = changed
    report["max_root_error"] = max(errors.values(), default=None)
    report["exact_roots"] = sum(err == 0 for err in errors.values())
    report["shifted"] = {key: d for key, d in errors.items() if d > ROOT_ATOL}
    return fresh


def reference_events(run, states, x, labels, runtime):
    """Recover the original order from the 65 authenticated states."""
    name = run_name(run)
    expected = rep.WINDOWS[name]
    stamps = list(map(rep.state_hash, states))
    require(stamps == expected["states"], name + ": archived weights")

    found, counts = rep.scan_window(run, states, list(x), x, stamps, runtime)
    require(counts == expected["scan"], name + ": reference scan")
    ranked, ordered = rep.rank_candidates(run, found)
    saved = csv_rows(DATA, "candidates.csv")

    rows = [rep._saved_candidate(c) for c in saved if c["run"] == name]
    require(ranked == rows, name + ": reference candidates")

    sample = ordered[:12]
    recorded = [e for e in rep.SELECTED if run_name(e) == name]
    require(len(sample) == len(recorded) == 12, name + ": reference sample")

    for rec, row in zip(sample, recorded, strict=True):
        rep._check_event_identity(rec, row, labels[rec.event_id.segment.example])
    return ordered, recorded


def _weight_errors(states, reference):
    """Maximum absolute difference per step over all weights and biases."""
    errors = []

    for new, old in zip(states, reference, strict=True):
        pairs = zip(new, old, strict=True)
        deltas = []

        for a, b in pairs:
            require((a is None) == (b is None), "shortcut presence")
            if a is not None and b is not None:
                require(a.shape == b.shape, "weight shape")
                deltas.append((a - b).abs().max())

        peak = torch.stack(deltas).max()

        require(torch.isfinite(peak).item(), "nonfinite training state")
        errors.append(peak.item())
    return errors


def _trained(run, inputs, x, labels):
    """Rebuild the test panel before repeating the entire training trajectory."""
    tx, ty, data, y, _, ids = rep.dataset(inputs, run["dataset"])
    require(ids == list(x), "test example order")

    for i in ids:
        require(torch.equal(data[i], x[i]) and y[i].item() == labels[i], f"input {i}")
    return rep.train(run, tx, ty, strict=False)


def prepare(run, inputs, report):
    """Return the original twelve locations in rank order and fresh event records."""
    network = run["network"]
    reference, x, labels = windows.load(run, rep.PANELS)
    runtime = sha(encode(report["runtime"]))
    ranked, recorded = reference_events(run, reference, x, labels, runtime)

    states, observed = reference, ranked
    name = run_name(run)
    expected = rep.WINDOWS[name]
    counts = expected["scan"]

    if inputs is not None:
        states = _trained(run, inputs, x, labels)
        stamps = list(map(rep.state_hash, states))
        found, counts = rep.scan_window(run, states, list(x), x, stamps, runtime)
        observed = list(found.values())

    fresh = match(network, ranked, observed, report)
    report["scan"] = dict(counts)
    report["weight_errors"] = _weight_errors(states, reference)
    report["max_weight_error"] = max(report["weight_errors"])

    for field in ("missing", "extra", "changed_masks", "shifted"):
        require(not report[field], f"{name}: {field}")
    require(counts == expected["scan"], name + ": scan dispositions")
    require(report["max_weight_error"] <= WEIGHT_ATOL, name + ": weights")

    selected = [fresh[e.event_id.location(network)] for e in ranked[:12]]
    return states, x, labels, selected, recorded
