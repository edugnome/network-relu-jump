"""Compare full and reduced mixed Hessian blocks at the same ReLU switches.

Both methods use the same test examples and the same events. Coverage counts the
events with a resolved norm ratio for each method.
"""

import json
import platform
import re

# isort: split
from collections import Counter
from dataclasses import asdict
from fractions import Fraction

# isort: split
from collections.abc import Mapping
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from relu_jump.archive.files import same_frame
from relu_jump.archive.identity import digest, encode, new_directory, store_new
from relu_jump.archive.storage import file_sha
from relu_jump.events import detection as events
from relu_jump.events.schema import Coordinates

# isort: split
from relu_jump.events.schema import MeasurementTolerances, SearchTolerances, arrays_sha
from relu_jump.experiments import measurement
from relu_jump.experiments.training import DatasetBatch
from relu_jump.hessian import bridge, compact, meter, metrics
from relu_jump.hessian.numeric import ENTRY_LIMIT, NumericalUnresolved

FORMAT = "relu-jump.coverage-measurement/1"
SALT = "hesse-relu-v2-coverage-calibration-01"
CAP = 12

# These identifiers are part of the recorded event metadata.
DESIGN_SHA = "d65571c03821b78cf78907316773a9cb043fea1730447b915e9562426b2d867b"
BASE_MANIFEST_SHA = "928bfce1b4d13cd9e2eb7cfcdc18edcf4f9601b7cff459a341f8cb123d43d3fa"
LOCK_SHA = "07fbdd0c0c8ab26bcf9737242f79fe6cea7066b12041d9d041fd3b00aac088a9"

FRAMES = ("candidates.jsonl", "events.jsonl", "summary.json")
type Row = dict[str, Any]
type Inputs = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
type State = tuple[Tensor, Tensor, Tensor, str]


def _need(ok, message):
    """Report the reason for an invalid pair of measurements."""
    if not ok:
        raise ValueError(message)


def _sha(value):
    """Recognize a lowercase hexadecimal SHA-256 identity."""
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _tensor(t, dtype, ndim):
    """Match detached CPU data to the expected tensor rank and type."""
    if not isinstance(t, Tensor) or t.layout != torch.strided:
        return False
    if t.device.type != "cpu" or t.dtype != dtype or t.ndim != ndim:
        return False

    return t.numel() > 0 and not t.requires_grad and torch.isfinite(t).all().item()


def _slot_steps(states, dataset, architecture, seed, salt, binding_id):
    """Validate the calibration slot and its complete consecutive optimizer window."""

    _need(torch.get_num_threads() == 1, "require one CPU measurement thread")
    error = "unregistered dataset, architecture, identity or rank salt"
    _need(dataset in ("digits", "fashion_mnist", "synthetic"), error)
    _need(architecture in ("A", "B"), error)
    _need(type(seed) is int and seed >= 0 and _sha(binding_id) and salt == SALT, error)

    steps = sorted(states)
    error = "incomplete optimizer window"
    _need(len(steps) >= 2 and all(type(i) is int and i >= 0 for i in steps), error)
    _need(steps == list(range(steps[0], steps[0] + len(steps))), error)
    return steps


def _panel_axes(data, first):
    """Validate probe and first-endpoint axes and derive row-major U/V coordinates."""

    ids, x, y = data.probe_ids, data.probe_x, data.probe_y
    error = "invalid panel tensors/IDs"
    _need(_tensor(x, torch.float64, 2) and _tensor(y, torch.long, 1), error)
    _need(type(ids) is tuple and len(ids) == len(x) == len(y) == len(set(ids)), error)
    _need(all(type(i) is int and i >= 0 for i in ids), error)

    u, v, a, _ = first
    _need(
        all(_tensor(t, torch.float64, 2) for t in (u, v, a)), "invalid first endpoint"
    )

    coords = Coordinates.row_major(tuple(u.shape), tuple(v.shape))
    n, m, p, q = x.size(1), u.size(0), v.size(0), a.size(0)

    compatible = u.size(1) == n + 1 and a.size(1) == p + 1
    compatible = compatible and y.min().item() >= 0 and y.max().item() < q
    _need(compatible, "incompatible panel, label, or readout dimensions")
    return coords, [n, m, p, q]


def _registered_panel(data, steps, widths, dataset, architecture, seed):
    """Require the fixed real-data seed, 65-state window, widths, and class balance."""
    if dataset == "synthetic":
        return

    error = "expected a complete calibration run with the specified seed and panel"
    offset = {"digits": 11000, "fashion_mnist": 12000}[dataset]
    _need(seed in range(offset + 1, offset + 4) and len(steps) == 65, error)
    _need(steps[0] == (300 if dataset == "digits" else 12500), error)

    _need(len(data.probe_ids) == 40, error)
    _need(Counter(data.probe_y.tolist()) == dict.fromkeys(range(10), 4), error)
    expected = {"A": (64, 12, 8, 10), "B": (64, 24, 16, 10)}
    _need(tuple(widths) == expected[architecture], error)


def _endpoints(states, steps):
    """Check endpoint shapes and identify the ordered parameter values."""
    u, v, a, _ = states[steps[0]]
    endpoints = {}

    for step in steps:
        *uvw, sha = states[step]
        valid = _sha(sha) and all(
            _same_shape(t, expected) for t, expected in zip(uvw, (u, v, a), strict=True)
        )

        _need(valid, "invalid endpoint or digest")
        endpoints[str(step)] = arrays_sha(*uvw)
    return endpoints


def _same_shape(t, expected):
    """Require a detached FP64 matrix with the reference endpoint's shape."""
    return _tensor(t, torch.float64, 2) and t.shape == expected.shape


def _scope(data, states, dataset, architecture, seed, salt, binding_id):
    """Bind the fixed panel, full endpoint window, coordinates, and run provenance."""
    steps = _slot_steps(states, dataset, architecture, seed, salt, binding_id)
    coords, widths = _panel_axes(data, states[steps[0]])
    _registered_panel(data, steps, widths, dataset, architecture, seed)

    panel = _panel_rows(data)
    panel_sha = digest(encode(panel))

    endpoints = _endpoints(states, steps)
    cfg = _configuration(salt, widths)
    namespace = f"{binding_id}/{architecture}/{dataset}/{seed}"
    prov = _provenance(panel_sha, cfg, namespace)
    scope = dict(dataset=dataset, split="test", phase="pilot", seed=seed)

    scope.update(probe=panel, provenance=prov, **cfg)
    identity = dict(format=FORMAT, phase="calibration", binding_id=binding_id)
    identity.update(dataset=dataset, architecture=architecture, seed=seed)
    identity.update(namespace=namespace, panel_sha256=panel_sha)

    identity.update(endpoints_sha256=endpoints, panel=panel, provenance=prov, **cfg)
    return scope, coords, identity


def _panel_rows(data):
    """Record each ordered original example ID, label, and feature digest."""
    triples = zip(data.probe_ids, data.probe_x, data.probe_y.tolist(), strict=True)
    return [dict(example=i, label=y, x_sha256=arrays_sha(x)) for i, x, y in triples]


def _configuration(salt, widths):
    """Bind search tolerances, measurement tolerances, widths, salt, and event cap."""
    cfg: Row = dict(search=asdict(SearchTolerances()))
    cfg.update(measurement=asdict(MeasurementTolerances()), loss="cross_entropy")
    cfg.update(salt=salt, cap=CAP, widths=widths)
    return cfg


def _provenance(panel_sha, cfg, namespace):
    """Identify the panel, protocol, implementation, environment, and run namespace."""
    prov: Row = dict(dataset_sha256=panel_sha, protocol_sha256=DESIGN_SHA)
    prov["config_sha256"] = digest(encode(cfg))

    prov["source_sha256"] = digest(
        encode([BASE_MANIFEST_SHA, file_sha(Path(__file__))])
    )
    prov["lock_sha256"] = LOCK_SHA

    prov.update(
        python_version=platform.python_version(), torch_version=str(torch.__version__)
    )
    prov["namespace"] = namespace
    return prov


def _guard(exc, j):
    """Trace a numerical failure to the branch that exceeded its error budget."""

    while exc is not None:
        if isinstance(exc, NumericalUnresolved) and exc.budget is not None:
            break
        exc = exc.__cause__

    if exc is None:
        return None
    budget = exc.budget
    terms = budget.terms
    mass = budget.mass

    limit = ENTRY_LIMIT / budget.gamma
    dominant = [key for key, value in terms.items() if value == mass]
    above = [key for key, value in terms.items() if value > limit]

    result: Row = dict(dominant_terms=dominant, above_budget_terms=above)
    result["switch_active"] = j in budget.live
    result["budget_ratio_exact"] = str(budget.ratio)
    return result


def _short(obj):
    """Retain nested scalar diagnostics while excluding stored singular-value lists."""

    keep = ((k, v) for k, v in obj.items() if k not in ("reference_s", "prediction_s"))
    return {k: _short(v) if isinstance(v, dict) else v for k, v in keep}


def _failed_checks(d, prefix=""):
    """Enumerate nested failed or unresolved statuses with their diagnostic paths."""

    for key, value in d.items():
        if isinstance(value, dict):
            yield from _failed_checks(value, prefix + key + ".")
        elif key.endswith("_status") and value in ("unresolved", "fail"):
            yield f"{prefix}{key}={value}"


def _law(obs, name):
    """Extract one law's diagnostics and attach a refusal reason when absent."""
    value = _short(obs[name])
    if obs[name + "_status"] != "pass" and "reason" not in value:
        value["reason"] = ", ".join(_failed_checks(value)) or "unspecified"
    return value


def _full_refusal(exc, neuron):
    """Record where the full-coordinate calculation failed and why."""

    msg = str(exc)
    result: Row = dict(status="unresolved", stage="measure_event", reason=msg)
    result.update(guard=_guard(exc, neuron), reference_admitted=False, alpha=None)
    result.update(eta_source=None, eta_f=None, eta_status="unresolved")
    result.update(t1_status="unresolved", t2_status="unresolved")

    result.update(eta={"reason": msg}, t1={"reason": msg}, t2={"reason": msg})
    return result


def _full_observation(obs, prediction, reason, stage, guard):
    """Record admitted full blocks separately from analytic-prediction availability."""
    result: Row = dict(status="measured" if prediction is not None else "unresolved")
    result.update(stage=stage, reason=reason, guard=guard, reference_admitted=True)
    result["eta_source"] = "full_ad_norm_ratio"
    keys = ("alpha", "eta_f", "eta_status", "eta", "t1_status", "t2_status")

    result.update({key: obs[key] for key in keys})
    result.update(t1=_law(obs, "t1"), t2=_law(obs, "t2"))
    return result


def _full(args: Inputs, record, label):
    """Compute full-coordinate metrics from both differentiated branches."""
    reason: str | None
    x, u0, v0, _, u1, v1, _ = args
    target = torch.tensor([label], dtype=torch.long, device="cpu")
    k = sum(record.branches.u_mask)

    def loss(z):
        """Evaluate the selected label's cross-entropy on one logit vector."""
        return cross_entropy(z.unsqueeze(0), target)

    try:
        m = bridge.measure_event(*args, record, loss)

    except bridge.PredictionUnresolved as exc:
        b, p = exc.reference, None
        reason, stage = str(exc), "prediction"
        guard = _guard(exc, record.event_id.neuron)

    except NumericalUnresolved as exc:
        return _full_refusal(exc, record.event_id.neuron), None
    else:
        b, p, reason, stage, guard = m.reference, m.prediction, None, "complete", None

    obs = metrics.event_metrics(b, p, k, u1 - u0, v1 - v0, record.measurement, x=x)
    return _full_observation(obs, p, reason, stage, guard), b


def _compact_refusal(exc):
    """Mark both matrices and the norm ratio as unresolved during preparation."""
    result: Row = dict(matrix_status="unresolved", matrix_reason=str(exc))
    result.update(eta_status="unresolved", eta_f=None, eta_interval=None)
    result.update(ce_eta_status="unresolved", ce_eta_interval=None)
    result.update(eta_minus_threshold_interval=None, denominator_status="unresolved")

    result.update(threshold_relation=None, eta_reason=str(exc), eta_source=None)
    result.update(ad_eta_f=None, ad_eta_status="unavailable", ad_reason=str(exc))
    result.update(block_checks={}, t1_validation="not_tested", stage="prepare")
    return result


def _compact_arrays(chosen, intervals, candidate):
    """Use bare names for admitted matrices, prefixes for intervals and raw AD."""

    arrays = dict(chosen or {})
    for key, (lo, hi) in (intervals or {}).items():
        arrays[f"ce_lo.{key}"], arrays[f"ce_hi.{key}"] = lo, hi

    for key, tensor in (candidate or {}).items():
        arrays[f"raw_ad.{key}"] = tensor
    return arrays


def _compact(args: Inputs, record, label):
    """Measure the reduced blocks and record numerical failures during preparation."""
    try:
        point = compact.prepare(*args, record, label)
    except (NumericalUnresolved, OverflowError) as exc:
        return _compact_refusal(exc), None, {}

    # ValueError propagates to the caller for invalid inputs or replay data.
    result = meter.measure(point)
    chosen, intervals, candidate = (
        result.pop(k) for k in ("matrices", "matrix_intervals", "ad_candidate")
    )

    arrays = _compact_arrays(chosen, intervals, candidate)
    return dict(stage="meter", **result), chosen, arrays


def _describe(arrays):
    """Describe signed tensor axes, FP64 storage, and semantic array hashes."""
    return {
        k: {"dtype": "<f8", "shape": list(t.shape), "sha256": arrays_sha(t)}
        for k, t in arrays.items()
    }


def _signed_difference(x, chosen, reference, tol):
    """Compare a lifted compact block with signed full entries using a norm cutoff."""
    try:
        delta = compact.lift(chosen, x) - reference
        err = metrics._norm(delta)
        cutoff = tol.matrix_atol + tol.matrix_rtol * metrics._norm(reference)

        result: Row = dict(signed_min=delta.min().item(), signed_max=delta.max().item())
        result.update(error_f=err, cutoff_f=cutoff)
        result["status"] = "agree" if err <= cutoff else "mismatch"
        return result

    except NumericalUnresolved as exc:
        return {"status": "unresolved", "reason": str(exc)}


def _signed_agreement(x, reference, chosen, tol):
    """Lift compact row directions before comparing signed full-coordinate entries."""

    if reference is None or chosen is None:
        return None

    blocks = dict(h_active=reference.active.h_uv, g_active=reference.active.g_uv)
    blocks.update(
        h_inactive=reference.inactive.h_uv, g_inactive=reference.inactive.g_uv
    )

    blocks.update(
        delta_h=reference.delta_h,
        delta_g=reference.delta_g,
        residual=reference.residual,
    )

    return {
        key: _signed_difference(x, chosen[key], b, tol) for key, b in blocks.items()
    }


def _eta_agreement(full, checked):
    """Compare resolved eta intervals using rational endpoints and the full radius."""
    if full["eta_status"] != "resolved" or checked["eta_status"] != "resolved":
        return None

    # Rational endpoints keep overlap decisions independent of JSON float rounding.
    v, rad = Fraction(full["eta_f"]), Fraction(full["eta"]["radius"])
    lo, hi = map(Fraction, checked["eta_interval"])
    error = abs(v - Fraction(checked["eta_f"]))

    result: Row = dict(abs_error=float(error), full_radius=float(rad))
    result.update(full_in_ce_interval=lo <= v <= hi)
    result.update(intervals_overlap=(v - rad <= hi and v + rad >= lo))
    result["status"] = "agree" if max(abs(v - lo), abs(v - hi)) <= rad else "mismatch"
    return result


def _agreement(x, reference, chosen, full, checked, tol):
    """Report signed-block and eta agreement only where both methods admit it."""
    signed = _signed_agreement(x, reference, chosen, tol)
    eta = _eta_agreement(full, checked)
    return {"eta": eta, "signed": signed}


def _diversity(ids, labels, classes):
    """Count examples and classes and tabulate labels by event and by example."""
    examples = [eid.segment.example for eid in ids]

    def histogram(ex):
        """Count labels for the supplied example IDs, retaining absent classes."""
        counts = Counter(labels[i] for i in ex)
        return {str(c): counts[c] for c in range(classes)}

    result: Row = dict(unique_examples=len(set(examples)))
    result["unique_classes"] = len({labels[i] for i in examples})

    result.update(
        events_per_class=histogram(examples),
        examples_per_class=histogram(set(examples)),
    )
    return result


def _counts_of(rows, method, key, values):
    """Count allowed method statuses and reject unknown result categories."""
    counts = Counter(r[method][key] for r in rows)
    _need(set(counts) <= set(values), f"unknown {method}.{key}")
    return {k: counts[k] for k in values}


def _refusal_checks(full, checked, a, b):
    """Identify full and compact refusals separately for matrices, laws, and eta."""
    checks = [("full_bridge", full["stage"] != "complete", full["reason"])]
    checks.append(("full_eta", not a, full["eta"].get("reason")))
    checks.append(("full_t1", full["t1_status"] != "pass", full["t1"].get("reason")))
    checks.append(("full_t2", full["t2_status"] != "pass", full["t2"].get("reason")))

    checks.append(("compact_eta", not b, checked["eta_reason"]))
    matrix_refused = checked["matrix_status"] != "checked_fp64"
    checks.append(("compact_matrix", matrix_refused, checked["matrix_reason"]))
    return checks


def _comparison_counts(rows):
    """Tabulate paired eta coverage, refusal causes, and available disagreements."""
    cells = dict.fromkeys(("full_only", "compact_only", "both", "neither"), 0)
    guard_terms: Counter[str] = Counter()
    names: tuple[str, ...] = ("full_bridge", "full_t1", "full_t2", "full_eta")
    names += ("compact_matrix", "compact_eta")

    refusals: dict[str, Counter[str]] = {k: Counter() for k in names}
    mismatch = []

    for row in rows:
        full, checked = row["full"], row["compact"]
        a, b = full["eta_status"] == "resolved", checked["eta_status"] == "resolved"

        cell = "both" if a and b else "neither"
        if a != b:
            cell = "full_only" if a else "compact_only"
        cells[cell] += 1

        if full["guard"] is not None:
            guard_terms.update(full["guard"]["dominant_terms"])
        for key, refused, reason in _refusal_checks(full, checked, a, b):
            if refused:
                refusals[key][reason or "unspecified"] += 1

        cmp = row["agreement"]
        eta_mismatch = cmp["eta"] and cmp["eta"]["status"] != "agree"
        if eta_mismatch or _signed_mismatch(cmp):
            mismatch.append(row["full_event_id"])

    return cells, guard_terms, refusals, mismatch


def _signed_mismatch(comparison):
    """Detect disagreement in any signed block available for comparison."""
    return any(
        item["status"] != "agree" for item in (comparison["signed"] or {}).values()
    )


def _summary(identity, counts, diversity, statuses, reasons, issues, rows):
    """Summarize coverage and the median of the resolved compact ratios."""

    eta_states = ("resolved", "undefined", "unresolved")
    eta = _counts_of(rows, "compact", "eta_status", eta_states)
    matrix_states = ("checked_fp64", "ce_interval_fallback", "unresolved")
    matrix = _counts_of(rows, "compact", "matrix_status", matrix_states)
    cells, guard_terms, refusals, mismatch = _comparison_counts(rows)

    # Each resolved event contributes one value to the median.
    obs = [
        Fraction(r["compact"]["eta_f"])
        for r in rows
        if r["compact"]["eta_status"] == "resolved"
    ]

    result: Row = dict(**identity, counts=counts, diversity=diversity)
    result.update(
        scan_status=dict(statuses), scan_reasons=dict(reasons), scan_issues=dict(issues)
    )
    result.update(matrix_status=matrix, eta_status=eta)

    result["full_eta_status"] = _counts_of(rows, "full", "eta_status", eta_states)
    result["resolved_eta_by_matrix_status"] = _resolved_by_matrix(rows, matrix)

    law_states = ("pass", "fail", "unresolved")
    result["full_t1_status"] = _counts_of(rows, "full", "t1_status", law_states)
    result["full_t2_status"] = _counts_of(rows, "full", "t2_status", law_states)

    result.update(contingency=cells, guard_terms=dict(guard_terms))
    result.update(
        refusals={k: dict(v) for k, v in refusals.items()},
        overlap_disagreements=mismatch,
    )

    result["coverage_gate"] = counts["selected"] == CAP and eta["resolved"] >= 11
    result["descriptive_eta_median"] = float(median(obs)) if obs else None
    result["interpretation"] = "coverage calibration only; not a threshold decision"

    return result


def _resolved_by_matrix(rows, matrix):
    """Partition resolved compact eta observations by matrix-admission status."""

    resolved = [
        r["compact"]["matrix_status"]
        for r in rows
        if r["compact"]["eta_status"] == "resolved"
    ]

    return {key: sum(status == key for status in resolved) for key in matrix}


def measure_slot(
    *, data: DatasetBatch, states: Mapping[int, tuple[Tensor, Tensor, Tensor, str]],
    dataset: str, architecture: str, seed: int,
    salt: str, binding_id: str, out: Path,
) -> dict:  # fmt: skip
    """Rank the events in a full window and apply both methods to the same sample.

    Each method uses the same endpoints for a given event. Failed measurements
    retain their original selection ranks.
    """

    scope, coords, identity = _scope(
        data, states, dataset, architecture, seed, salt, binding_id
    )
    new_directory(out)
    (out / "compact").mkdir()

    candidates, records = measurement._scan(scope, coords, data.probe_x, states)
    selected = events.rank_for_seed(records, salt=salt, limit=CAP)
    ranks = {eid.key: n for n, eid in enumerate(selected, 1)}
    labels = {p["example"]: p["label"] for p in scope["probe"]}

    statuses, reasons, issues = _write_candidates(
        out, candidates, ranks, labels, identity
    )

    counts = dict(
        scanned=len(candidates), eligible=len(records), selected=len(selected)
    )
    del candidates

    groups = [("eligible", records), ("selected", selected)]
    diversity = {
        k: _diversity(ids, labels, identity["widths"][-1]) for k, ids in groups
    }

    rows, files = _measure_selected(
        data, states, selected, records, scope, identity, out
    )
    store_new(out / "events.jsonl", b"".join(encode(r) for r in rows))

    side = dict(
        files=files, input_files={str(i): state[3] for i, state in states.items()}
    )
    store_new(out / "archive-sha256.json", encode(side))

    result = _summary(identity, counts, diversity, statuses, reasons, issues, rows)
    store_new(out / "summary.json", encode(result))
    return result


def _write_candidates(out, candidates, ranks, labels, identity):
    """Write every scanned segment with its assigned rank and geometry counters."""
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    issues: Counter[str] = Counter()

    with (out / "candidates.jsonl").open("xb") as stream:
        for candidate in candidates:
            candidate["selection_rank"] = ranks.get(candidate["event_key"])
            candidate["label"] = labels[candidate["segment"]["example"]]
            candidate["namespace"] = identity["namespace"]

            geometry = candidate["geometry"]

            statuses[geometry["status"]] += 1
            reasons.update(geometry["reasons"])
            issues.update(issue["detail"] for issue in geometry["issues"])
            stream.write(encode(candidate))
    return statuses, reasons, issues


def _store_arrays(out, eid, checked, arrays, files):
    """Store available signed compact arrays and bind file and tensor identities."""
    checked["compact"] = None

    if arrays:
        path = f"compact/{eid.key}.pt"
        with (out / path).open("xb") as stream:
            torch.save(arrays, stream)

        files[path] = file_sha(out / path)
        checked["compact"] = {"path": path, "arrays": _describe(arrays)}


def _event_row(eid, rec, rank, label, probe, args, identity):
    """Bind one selected event to its exact root, panel, heads, and endpoint arrays."""

    row: Row = dict(
        event_key=eid.key, full_event_id=f"{identity['namespace']}/{eid.key}"
    )
    row.update(event_id=asdict(eid), selection_rank=rank, label=label)
    row.update(panel_sha256=identity["panel_sha256"], x_sha256=probe["x_sha256"])

    row.update(segment_arrays_sha256=rec.segment_arrays_sha256)
    row.update(head_arrays_sha256=arrays_sha(args[3], args[6]))

    steps = (eid.segment.step_before, eid.segment.step_after)
    row["endpoint_sha256"] = [identity["endpoints_sha256"][str(step)] for step in steps]
    row.update(direction=rec.direction, orientation=rec.orientation)
    row.update(exact_time=measurement._time(rec.exact_time), k=sum(rec.branches.u_mask))
    return row


def _measure_selected(data, states, selected, records, scope, identity, out):
    """Run both methods on the same selected IDs, preserving each refusal in place."""
    pos = {i: j for j, i in enumerate(data.probe_ids)}
    labels = {p["example"]: p["label"] for p in scope["probe"]}
    rows = []
    files: dict[str, str] = {}

    for rank, eid in enumerate(selected, 1):
        seg, rec = eid.segment, records[eid]

        x, label = data.probe_x[pos[seg.example]], labels[seg.example]
        args = (x, *states[seg.step_before][:3], *states[seg.step_after][:3])
        full, reference = _full(args, rec, label)
        checked, chosen, arrays = _compact(args, rec, label)
        cmp = _agreement(x, reference, chosen, full, checked, rec.measurement)

        _store_arrays(out, eid, checked, arrays, files)
        row = _event_row(
            eid, rec, rank, label, scope["probe"][pos[seg.example]], args, identity
        )

        row["alpha"] = full["alpha"]
        row["alpha_source"] = "full_predictor" if full["alpha"] is not None else None
        row.update(full=full, compact=checked, agreement=cmp)

        rows.append(row)
        del reference, chosen, arrays
    return rows, files


def _expected_arrays(rows):
    """Derive allowed compact archive paths from selected event records."""
    expected = {}

    for row in rows:
        manifest = row["compact"]["compact"]
        if manifest is not None:
            key = row["event_key"]

            valid = _sha(key) and manifest["path"] == f"compact/{key}.pt"
            _need(valid, "invalid signed archive path")
            expected[manifest["path"]] = manifest["arrays"]
    return expected


def _verify_inventory(root, side, expected):
    """Require exactly the declared frames, sidecar fields, and compact members."""

    members = list(root.rglob("*"))
    error = "measurement inventory mismatch"
    _need(not root.is_symlink() and all(not p.is_symlink() for p in members), error)
    inventory = {p.relative_to(root).as_posix() for p in members}
    names = set(FRAMES) | {"compact", "archive-sha256.json"} | set(expected)

    _need(inventory == names and (root / "compact").is_dir(), error)
    _need(set(side) == {"files", "input_files"}, error)
    _need(set(side["files"]) == set(expected), error)


def _verify_signed_arrays(root, side, expected):
    """Authenticate compact file bytes and their decoded signed tensor descriptions."""

    for path, desc in expected.items():
        _need(
            file_sha(root / path) == side["files"][path],
            f"signed file SHA mismatch: {path}",
        )

        arrays = torch.load(root / path, map_location="cpu", weights_only=True)
        valid = type(arrays) is dict and _describe(arrays) == desc
        _need(valid, f"signed array semantic mismatch: {path}")


def verify_measurement(original: Path, fresh: Path, *, source_ids=None) -> None:
    """Compare canonical frames, sidecar seals and decoded signed arrays."""

    for name in FRAMES:
        old, new = (original / name).read_bytes(), (fresh / name).read_bytes()
        same = same_frame(name, old, new, source_ids)
        _need(same, f"canonical measurement mismatch: {name}")

    verify_arrays(original, fresh)


def verify_arrays(original: Path, fresh: Path) -> None:
    """Check both sets of tensors against the already matched event records."""

    events_file = (fresh / "events.jsonl").read_bytes().splitlines()
    rows = [json.loads(line) for line in events_file]
    expected = _expected_arrays(rows)
    input_files = None

    for root in (original, fresh):
        side = json.loads((root / "archive-sha256.json").read_bytes())
        _verify_inventory(root, side, expected)

        if input_files is not None:
            _need(
                side["input_files"] == input_files, "source endpoint file SHA mismatch"
            )

        input_files = side["input_files"]
        _verify_signed_arrays(root, side, expected)
