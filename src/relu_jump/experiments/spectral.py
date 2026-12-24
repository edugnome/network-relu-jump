"""Measure residual and active bias/weight spectra at preselected switches.

M and M_G are active-minus-inactive mixed Hessian and generalized Gauss--Newton
blocks. For k active first-layer units and nonzero cross-entropy contrast alpha,
E = M - M_G has k nonzero singular values |alpha| * ||(x, 1)||. The active
bias–weight slice of M differs from alpha I by a matrix of rank at most one.
For k > 2, compare the k - 2 singular values closest to |alpha|. The fields
t1 and t2 refer to the residual and the slice, respectively.
"""

import json
import math
import platform
import re

# isort: split
from collections import Counter
from dataclasses import asdict
from decimal import Context, Decimal, DecimalException, localcontext
from fractions import Fraction

# isort: split
from collections.abc import Mapping
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import Tensor

from relu_jump.archive.files import same_frame
from relu_jump.archive.identity import digest, encode, new_directory, store_new
from relu_jump.archive.storage import file_sha
from relu_jump.events import detection as events
from relu_jump.events.schema import Coordinates

# isort: split
from relu_jump.events.schema import MeasurementTolerances, SearchTolerances, arrays_sha
from relu_jump.experiments import measurement
from relu_jump.experiments.training import DatasetBatch
from relu_jump.hessian import compact, meter
from relu_jump.hessian.numeric import NumericalUnresolved

SALT = "hesse-relu-v2-coverage-calibration-01"
CAP = 12
ATOL, RTOL = 1e-9, 1e-7

DESIGN_SHA = "7236adac377aa5ee358ed1917977a94853928a3c64f7d86c3e874231cd2e8d04"
LOCK_SHA = "07fbdd0c0c8ab26bcf9737242f79fe6cea7066b12041d9d041fd3b00aac088a9"
FRAMES = ("candidates.jsonl", "events.jsonl", "summary.json")
type Row = dict[str, Any]
type State = tuple[Tensor, Tensor, Tensor, Tensor | None, str]


def _need(condition, message):
    """Stop on inconsistent inputs or replayed spectra."""
    if not condition:
        raise ValueError(message)


def _sha(s):
    """Check the format of a spectral run digest."""
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None


def _tensor(t, dtype, ndim):
    """Require finite, detached, nonempty dense CPU tensors of the requested type."""
    if not isinstance(t, Tensor) or t.layout != torch.strided or t.is_nested:
        return False
    if t.device.type != "cpu" or t.dtype != dtype or t.ndim != ndim:
        return False

    return t.numel() > 0 and not t.requires_grad and torch.isfinite(t).all().item()


def _slot_steps(states, dataset, architecture, seed, salt, binding_id):
    """Validate a supported slot and its complete consecutive native-state window."""

    _need(torch.get_num_threads() == 1, "require one CPU measurement thread")
    error = "unregistered slot, identity or salt"
    _need(architecture in ("A", "B", "C"), error)
    _need(dataset in ("digits", "fashion_mnist", "kmnist", "synthetic"), error)
    _need(dataset in ("kmnist", "synthetic") or architecture == "C", error)

    _need(type(seed) is int and seed >= 0, error)
    _need(salt == SALT and _sha(binding_id), error)

    _need(isinstance(states, Mapping) and len(states) >= 2, "invalid endpoint steps")
    valid = all(type(i) is int and i >= 0 for i in states)
    _need(valid, "invalid endpoint steps")
    steps = sorted(states)

    complete = steps == list(range(steps[0], steps[0] + len(steps)))
    _need(complete, "incomplete optimizer window")
    return steps


def _panel(data):
    """Validate ordered unique probe IDs and finite FP64 inputs with integer labels."""

    x, y, ids = data.probe_x, data.probe_y, data.probe_ids
    error = "invalid probe IDs, inputs or labels"
    _need(_tensor(x, torch.float64, 2) and _tensor(y, torch.long, 1), error)
    _need(type(ids) is tuple and all(type(i) is int and i >= 0 for i in ids), error)
    _need(len(set(ids)) == len(ids) == len(x) == len(y), error)

    return x, y, ids


def _endpoint_axes(state, x, architecture, widths):
    """Validate augmented main axes and C's bias-free [classes,input] shortcut."""

    valid = isinstance(state, tuple) and len(state) == 5
    _need(valid, "expected (U,V,A,R_or_None,file_sha256)")
    u, v, a, r, sha = state
    valid = _sha(sha) and all(_tensor(t, torch.float64, 2) for t in (u, v, a))
    _need(valid, "invalid endpoint or digest")

    n, m, p, q = x.size(1), u.size(0), v.size(0), a.size(0)
    axes = (u.size(1), v.size(1), a.size(1)) == (n + 1, m + 1, p + 1)
    _need(axes, "invalid augmented endpoint axes")
    _need(widths is None or widths == [n, m, p, q], "inconsistent endpoint dimensions")
    widths = [n, m, p, q]

    if architecture == "C":
        valid = _tensor(r, torch.float64, 2) and r.shape == (q, n)
        _need(valid, "C requires [classes,input] R without bias at every endpoint")
    else:
        _need(r is None, "unexpected R at non-skip endpoint")

    return widths


def _endpoints(states, steps, x, architecture):
    """Bind native endpoints including R, while exposing U/V only to root detection."""
    endpoints, scan_states = {}, {}
    seen: dict[str, str] = {}
    widths = None

    for step in steps:
        state = states[step]
        widths = _endpoint_axes(state, x, architecture, widths)
        u, v, a, r, sha = state

        native = arrays_sha(u, v, a, r) if r is not None else arrays_sha(u, v, a)
        consistent = seen.setdefault(sha, native) == native
        _need(consistent, "one endpoint file digest names different native weights")

        endpoints[str(step)] = dict(
            file_sha256=sha,
            arrays_sha256=native,
            r_sha256=None if r is None else arrays_sha(r),
        )
        # The checkpoint digest covers the shortcut R as well as the hidden
        # layers.

        scan_states[step] = (u, v, a, sha)

    if widths is None:
        raise ValueError("An empty window has no endpoints")
    return endpoints, scan_states, widths


def _registered_panel(data, steps, widths, dataset, architecture, seed):
    """Require registered seeds, widths, a 65-state window, and 40 balanced probes."""
    if dataset == "synthetic":
        return

    error = "expected complete registered spectral slot"
    offset = {"digits": 11000, "fashion_mnist": 12000, "kmnist": 13000}[dataset]
    _need(seed in range(offset + 1, offset + 4) and len(steps) == 65, error)
    _need(steps[0] == (300 if dataset == "digits" else 12500), error)

    _need(len(data.probe_ids) == 40, error)
    _need(Counter(data.probe_y.tolist()) == dict.fromkeys(range(10), 4), error)
    expected = [64, 12, 8, 10] if architecture == "A" else [64, 24, 16, 10]
    _need(widths == expected, error)


def _configuration(salt, widths, architecture):
    """Bind geometry, matrix precision, spectral tolerances, and reference precision."""

    cfg: Row = dict(search=asdict(SearchTolerances()))
    cfg.update(measurement=asdict(MeasurementTolerances()), loss="cross_entropy")
    cfg.update(salt=salt, cap=CAP, widths=widths, has_skip=(architecture == "C"))
    cfg.update(spectrum_atol=ATOL, spectrum_rtol=RTOL, reference_precision=100)
    return cfg


def _provenance(panel_sha, cfg, namespace):
    """Bind panel, protocol, numerical sources, runtime, and namespace identities."""
    prov: Row = dict(dataset_sha256=panel_sha, protocol_sha256=DESIGN_SHA)
    prov["config_sha256"] = digest(encode(cfg))

    sources: tuple[str, ...] = (__file__, measurement.__file__, events.__file__)
    sources += (compact.__file__, meter.__file__)
    prov["source_sha256"] = digest(encode([file_sha(Path(p)) for p in sources]))
    prov["lock_sha256"] = LOCK_SHA

    prov.update(
        python_version=platform.python_version(), torch_version=str(torch.__version__)
    )
    prov["namespace"] = namespace
    return prov


def _scope(data, states, dataset, architecture, seed, salt, binding_id):
    """Bind the native trajectory and fixed panel before scanning or differentiation."""

    steps = _slot_steps(states, dataset, architecture, seed, salt, binding_id)
    x, y, ids = _panel(data)
    endpoints, scan_states, widths = _endpoints(states, steps, x, architecture)
    n, m, p, q = widths
    _need(0 <= y.min().item() and y.max().item() < q, "label outside readout")

    _registered_panel(data, steps, widths, dataset, architecture, seed)

    triples = zip(ids, y.tolist(), x, strict=True)
    panel = [
        dict(example=i, label=label, x_sha256=arrays_sha(xx))
        for i, label, xx in triples
    ]

    panel_sha = digest(encode(panel))
    namespace = f"{binding_id}/{architecture}/{dataset}/{seed}"

    cfg = _configuration(salt, widths, architecture)
    prov = _provenance(panel_sha, cfg, namespace)
    scope = dict(dataset=dataset, split="test", seed=seed, phase="pilot")
    scope.update(provenance=prov, probe=panel, **cfg)

    identity = dict(
        format="relu-jump.cal3-spectrum/1", phase="calibration", binding_id=binding_id
    )
    identity.update(dataset=dataset, architecture=architecture, seed=seed)
    identity.update(namespace=namespace, panel_sha256=panel_sha, panel=panel)

    identity.update(endpoints=endpoints, provenance=prov, **cfg)
    coords = Coordinates.row_major((m, n + 1), (p, m + 1))
    return scope, coords, scan_states, identity


def _decimal(q: Fraction):
    """Convert a rational to Decimal under the active arithmetic context."""
    return Decimal(q.numerator) / Decimal(q.denominator)


def _time(t):
    """Evaluate the exact root in Decimal, rationalizing cancellation-prone sums."""
    if isinstance(t, Fraction):
        return _decimal(t)

    root = _decimal(t.radical).sqrt()
    center = _decimal(t.center)
    # Rationalize the sum if the two terms nearly cancel.

    if t.center * t.side < 0:
        return _decimal(t.center**2 - t.radical) / (center - t.side * root)
    return center + t.side * root


def _interpolate(lo, hi, t):
    """Interpolate saved binary endpoint entries in Decimal at the selected root."""

    def value(lhs, rhs):
        """Interpolate one pair of exact binary64 endpoint values in Decimal."""
        a, b = Decimal.from_float(lhs), Decimal.from_float(rhs)
        return a + (b - a) * t

    return [
        [value(lhs, rhs) for lhs, rhs in zip(left, right, strict=True)]
        for left, right in zip(lo.tolist(), hi.tolist(), strict=True)
    ]


def _dot(a, b):
    """Compute a Decimal inner product, rejecting unequal coordinate lengths."""
    return sum((lhs * rhs for lhs, rhs in zip(a, b, strict=True)), Decimal(0))


def _affine(w, x):
    """Apply a row-oriented affine map with each bias in the last column."""
    return [row[-1] + _dot(row[:-1], x) for row in w]


def _finite(number):
    """Convert an observation to FP64 or refuse a nonfinite result."""

    value = float(number)
    if not math.isfinite(value):
        raise NumericalUnresolved(
            "spectral reference or observation outside finite FP64 range"
        )

    return value


def _first_layer(u, xx, rec):
    """Require Decimal first-layer signs to match the detector's fixed branch."""
    first = _affine(u, xx)
    mask = tuple(value > 0 for value in first)

    if 0 in first or mask != rec.branches.u_mask:
        raise NumericalUnresolved(
            "100-digit first layer disagrees with detector geometry"
        )

    return [max(0, value) for value in first], mask


def _second_layer(v, h, rec):
    """Validate the switching residual and other signs before setting the root zero."""
    second = _affine(v, h)
    j = rec.event_id.neuron
    # The exact root makes only the switching preactivation zero. Its residual
    # must first fit decimal roundoff; all other signs stay detector-constrained.
    scale = 1 + abs(v[j][-1]) + _dot(list(map(abs, v[j][:-1])), h)
    inconsistent = abs(second[j]) > Decimal("1e-80") * scale

    others = ((i, s) for i, s in enumerate(second) if i != j)
    wrong_signs = (s == 0 or (s > 0) != rec.branches.left_v[i] for i, s in others)

    if inconsistent or any(wrong_signs):
        raise NumericalUnresolved(
            "100-digit second layer disagrees with detector geometry"
        )

    second[j] = Decimal(0)
    return second


def _reference_values(z, a, xx, mask, j, label):
    """Compute physical cross-entropy contrast and augmented-input radius."""
    top = max(z)
    p = [(s - top).exp() for s in z]
    alpha = _dot(p, [row[j] - a[label][j] for row in a]) / sum(p)
    radius = (1 + _dot(xx, xx)).sqrt()

    result: Row = dict(status="resolved", alpha=_finite(alpha), radius=_finite(radius))
    result.update(alpha_decimal=str(alpha), radius_decimal=str(radius))
    result["signed_level"] = _finite(alpha * radius)
    result["active_indices"] = [i for i, active in enumerate(mask) if active]
    return result


def _reference(x, left, right, rec, label):
    """Calculate the reference sensitivity at the exact root with 100 decimal digits.

    Interpolate the physical parameters from the endpoints and recompute the
    class scores using the detector's root and activation masks.
    """

    try:
        with localcontext(Context(prec=100)):
            t = _time(rec.exact_time)
            xx = [Decimal.from_float(val) for val in x.tolist()]
            u, v, a = (_interpolate(left[i], right[i], t) for i in range(3))

            h, mask = _first_layer(u, xx, rec)
            second = _second_layer(v, h, rec)
            z = _affine(a, [max(0, value) for value in second])

            if left[3] is not None:
                r = _interpolate(left[3], right[3], t)
                z = [s + _dot(row, xx) for s, row in zip(z, r, strict=True)]

            return _reference_values(z, a, xx, mask, rec.event_id.neuron, label)
    except (DecimalException, OverflowError, NumericalUnresolved) as exc:
        return {"status": "unresolved", "reason": str(exc)}


def _measurement_refusal(exc):
    """Record the preparation error and mark the matrix and ratio as unresolved."""
    result: Row = dict(
        stage="prepare", matrix_status="unresolved", matrix_reason=str(exc)
    )

    result.update(eta_status="unresolved", eta_f=None, eta_interval=None)
    result.update(eta_reason=str(exc), eta_source=None, denominator_status="unresolved")
    result.update(block_checks={}, ad_reason=str(exc))
    return result


def _measurement(x, left: State, right: State, rec, label):
    """Measure native endpoints; separate matrices, intervals, and raw derivatives."""
    try:
        point = compact.prepare(
            x, *left[:3], *right[:3], rec, label, skip0=left[3], skip1=right[3]
        )

    except (NumericalUnresolved, OverflowError) as exc:
        return _measurement_refusal(exc), {}

    result = meter.measure(point)
    arrays = dict(result.pop("matrices") or {})
    for key, pair in (result.pop("matrix_intervals") or {}).items():
        if pair is not None:
            arrays[f"ce_lo.{key}"], arrays[f"ce_hi.{key}"] = pair

    for key, value in (result.pop("ad_candidate") or {}).items():
        arrays[f"raw_ad.{key}"] = value
    return dict(stage="meter", **result), arrays


def _residual_spectrum(e, target, k, level):
    """Compare signed residual entries and singular values with physical targets."""

    scale = _finite(math.sqrt(k) * level)
    signed_error = _finite(math.hypot(*(e - target).flatten().tolist()))
    sigmas = [_finite(s) for s in torch.linalg.svdvals(e).tolist()]
    targets = [level] * k + [0.0] * (len(sigmas) - k)
    errors = [abs(s - v) for s, v in zip(sigmas, targets, strict=True)]

    signed_tol, sv_tol = ATOL + RTOL * scale, ATOL + RTOL * level
    passed = signed_error <= signed_tol and max(errors) <= sv_tol
    result: Row = dict(status="pass" if passed else "fail", signed_error_f=signed_error)
    result.update(target_norm_f=scale, signed_tol=signed_tol, level=level)
    result["level_at_or_below_atol"] = level <= ATOL

    result.update(
        singular_values=sigmas, singular_targets=targets, singular_abs_errors=errors
    )
    result.update(sv_max_error=max(errors), sv_tol=sv_tol)
    return result


def _active_spectrum(h, active, block, m, alpha, radius):
    """Recover the physical active U-bias/V-weight slice of the Hessian jump.

    Compact U rows follow (x, 1) / radius, so divide by radius to recover bias
    rows. Restrict both axes to active units and omit the V-bias column. Count
    singular values near |alpha|; k <= 2 gives a vacuous multiplicity check.
    """

    physical = h[active, block : block + m][:, active] / radius
    k = len(active)
    sigmas = [_finite(s) for s in torch.linalg.svdvals(physical).tolist()] if k else []
    level = abs(alpha)
    errors = [abs(s - level) for s in sigmas]

    # A scalar matrix plus rank one can have at most two exceptional singular values.
    required, tol = max(k - 2, 0), ATOL + RTOL * level
    matching = sum(err <= tol for err in errors)
    status = "vacuous" if not required else "pass" if matching >= required else "fail"

    result: Row = dict(
        status=status, level=level, level_at_or_below_atol=(level <= ATOL)
    )

    result.update(required=required, matching=matching, singular_values=sigmas)
    result.update(singular_abs_errors=errors)
    result["required_error"] = sorted(errors)[required - 1] if required else None
    result["sv_tol"] = tol
    return result


def _spectrum(reference, j, checked, arrays):
    """Compare spectra of checked FP64 blocks against a resolved reference.

    Signed entries and singular values use the tolerance ATOL + RTOL * scale for
    their respective targets. Interval fallback leaves the spectral status at
    not_tested.
    """
    source, eta = checked["matrix_status"], checked["eta_status"]
    if source != "checked_fp64":
        reason = f"{source}; eta={eta}"
        return dict(status="not_tested", reason=reason, t1=None, t2=None)

    if reference["status"] != "resolved":
        return dict(status="unresolved", reason=reference["reason"], t1=None, t2=None)

    active = reference["active_indices"]
    k, alpha, radius = len(active), reference["alpha"], reference["radius"]
    e, h = arrays["residual"], arrays["delta_h"]
    m = e.size(0)
    block = j * (m + 1)

    target = torch.zeros_like(e)
    target[active, [block + i for i in active]] = reference["signed_level"]
    level = abs(reference["signed_level"])

    try:
        t1 = _residual_spectrum(e, target, k, level)
        t2 = _active_spectrum(h, active, block, m, alpha, radius)

    except (torch.linalg.LinAlgError, NumericalUnresolved, OverflowError) as exc:
        return dict(status="unresolved", reason=str(exc), t1=None, t2=None)
    status = "fail" if "fail" in (t1["status"], t2["status"]) else "pass"
    return dict(status=status, reason=None, t1=t1, t2=t2)


def _archived_tensor(key, tensor):
    """Recognize a named dense CPU FP64 matrix in a compact archive."""
    valid = type(key) is str and isinstance(tensor, Tensor)
    valid = valid and tensor.ndim == 2 and tensor.dtype == torch.float64
    valid = valid and tensor.device.type == "cpu" and tensor.layout == torch.strided
    return valid


def _describe(arrays):
    """Validate signed archive tensors and describe their axes and semantic hashes."""
    valid = type(arrays) is dict and all(
        _archived_tensor(k, t) for k, t in arrays.items()
    )
    _need(valid, "invalid archived compact tensor")

    return {
        k: {"dtype": "<f8", "shape": list(t.shape), "sha256": arrays_sha(t)}
        for k, t in arrays.items()
    }


def _histogram(seq, names):
    """Count declared measurement statuses, including zero-frequency outcomes."""
    freq = Counter(seq)
    _need(freq.keys() <= set(names), "unknown measurement status")
    return {name: freq[name] for name in names}


def _law_histogram(spectra, name, statuses):
    """Count one spectral diagnostic while preserving outer refusal states."""
    values = (s[name]["status"] if s[name] else s["status"] for s in spectra)
    return _histogram(values, statuses)


def _summary(identity, counts, scan, reasons, rows):
    """Aggregate event-level matrix, eta, and spectral outcomes with coverage counts."""
    ms = _histogram(
        (r["compact"]["matrix_status"] for r in rows),
        ("checked_fp64", "ce_interval_fallback", "unresolved"),
    )

    es = _histogram(
        (r["compact"]["eta_status"] for r in rows),
        ("resolved", "undefined", "unresolved"),
    )

    spectra = [r["spectrum"] for r in rows]
    ss = _histogram(
        (s["status"] for s in spectra), ("pass", "fail", "unresolved", "not_tested")
    )

    t1 = _law_histogram(spectra, "t1", ("pass", "fail", "unresolved", "not_tested"))
    t2 = _law_histogram(
        spectra, "t2", ("pass", "fail", "vacuous", "unresolved", "not_tested")
    )

    direct = len(rows) - ss["not_tested"]

    etas = [
        Fraction(r["compact"]["eta_f"])
        for r in rows
        if r["compact"]["eta_status"] == "resolved"
    ]

    result: Row = dict(
        **identity, counts=counts, scan_status=dict(scan), scan_reasons=dict(reasons)
    )
    result.update(matrix_status=ms, eta_status=es, spectrum_status=ss)
    result.update(t1_status=t1, t2_status=t2, direct_count=direct)

    confirmed = sum(
        r["compact"]["eta_status"] == "resolved" and r["spectrum"]["status"] == "pass"
        for r in rows
    )
    result["direct_confirmation_count"] = confirmed

    result["nonvacuous_t2"] = t2["pass"] + t2["fail"]
    result["coverage_gate"] = (
        counts["selected"] == CAP and es["resolved"] >= 11 and direct >= 11
    )

    result["descriptive_eta_median"] = float(median(etas)) if etas else None
    return result


def measure_slot(
    *, data: DatasetBatch, states: Mapping[int, State],
    dataset: str, architecture: str, seed: int,
    salt: str, binding_id: str, out: Path,
) -> dict:  # fmt: skip
    """Rank a complete native-endpoint window before observing either spectrum.

    Selected events supply the aggregation unit. Absolute signed and singular
    errors use physical cross-entropy levels; eta is a separate normalized ratio.
    """

    scope, coords, geometry_states, identity = _scope(
        data, states, dataset, architecture, seed, salt, binding_id
    )
    new_directory(out)
    (out / "compact").mkdir()

    candidates, records = measurement._scan(
        scope, coords, data.probe_x, geometry_states
    )
    selected = events.rank_for_seed(records, salt=salt, limit=CAP)
    ranks = {eid.key: rank for rank, eid in enumerate(selected, 1)}

    panel = {
        p["example"]: (p, xx)
        for p, xx in zip(scope["probe"], data.probe_x, strict=True)
    }

    scan, reasons = _write_candidates(
        out, candidates, ranks, panel, identity["namespace"]
    )

    counts = dict(
        scanned=len(candidates), eligible=len(records), selected=len(selected)
    )
    del candidates

    rows, files = _measure_selected(states, selected, records, panel, identity, out)

    store_new(out / "events.jsonl", b"".join(encode(r) for r in rows))
    store_new(out / "archive-sha256.json", encode({"files": files}))
    summary = _summary(identity, counts, scan, reasons, rows)
    store_new(out / "summary.json", encode(summary))
    return summary


def _write_candidates(out, candidates, ranks, panel, namespace):
    """Write all geometry outcomes and the derivative-independent selected ranks."""
    scan: Counter[str] = Counter()
    reasons: Counter[str] = Counter()

    with (out / "candidates.jsonl").open("xb") as stream:
        for candidate in candidates:
            probe, _ = panel[candidate["segment"]["example"]]

            candidate.update(
                namespace=namespace,
                label=probe["label"],
                selection_rank=ranks.get(candidate["event_key"]),
            )

            scan[candidate["geometry"]["status"]] += 1
            reasons.update(candidate["geometry"]["reasons"])
            stream.write(encode(candidate))
    return scan, reasons


def _store_arrays(out, eid, checked, arrays, files):
    """Store available signed arrays and bind their file and tensor identities."""
    checked["compact"] = None

    if arrays:
        path = f"compact/{eid.key}.pt"
        with (out / path).open("xb") as stream:
            torch.save(arrays, stream)

        files[path] = file_sha(out / path)
        checked["compact"] = {"path": path, "arrays": _describe(arrays)}


def _event_row(eid, rec, rank, probe, left, right, endpoints, identity):
    """Bind one event to its panel, exact geometry, native endpoints, and shortcut."""
    row: Row = dict(
        event_key=eid.key, full_event_id=f"{identity['namespace']}/{eid.key}"
    )
    row.update(event_id=asdict(eid), selection_rank=rank, label=probe["label"])

    row.update(panel_sha256=identity["panel_sha256"], x_sha256=probe["x_sha256"])
    row["segment_arrays_sha256"] = rec.segment_arrays_sha256

    row["endpoint_sha256"] = [s["file_sha256"] for s in endpoints]
    row["endpoint_arrays_sha256"] = [s["arrays_sha256"] for s in endpoints]
    row["r_sha256"] = [s["r_sha256"] for s in endpoints]
    row["head_arrays_sha256"] = arrays_sha(left[2], right[2])

    row.update(direction=rec.direction, orientation=rec.orientation)
    row.update(exact_time=measurement._time(rec.exact_time), k=sum(rec.branches.u_mask))
    return row


def _measure_selected(states, selected, records, panel, identity, out):
    """Evaluate references and matrices only at the preselected event identities."""
    rows = []
    files: dict[str, str] = {}

    for rank, eid in enumerate(selected, 1):
        seg, rec = eid.segment, records[eid]
        probe, x = panel[seg.example]
        label = probe["label"]

        steps = (seg.step_before, seg.step_after)
        left, right = (states[i] for i in steps)
        endpoints = [identity["endpoints"][str(i)] for i in steps]

        observed = [
            rec.provenance.snapshot_before_sha256,
            rec.provenance.snapshot_after_sha256,
        ]

        matches = observed == [s["file_sha256"] for s in endpoints]
        _need(matches, "detector endpoint provenance mismatch")

        reference = _reference(x, left, right, rec, label)
        checked, arrays = _measurement(x, left, right, rec, label)
        spectrum = _spectrum(reference, eid.neuron, checked, arrays)
        _store_arrays(out, eid, checked, arrays, files)

        row = _event_row(eid, rec, rank, probe, left, right, endpoints, identity)
        row.update(reference=reference, compact=checked, spectrum=spectrum)
        rows.append(row)
    return rows, files


def _canonical(raw):
    """Decode a record only if its bytes use the canonical JSON encoding."""
    obj = json.loads(raw)
    _need(encode(obj) == raw, "noncanonical measurement record")
    return obj


def _compare_frames(original, fresh, source_ids):
    """Compare canonical replay frames and return the matched event records."""
    rows = []

    for name in FRAMES:
        raw = (fresh / name).read_bytes()
        same = same_frame(name, (original / name).read_bytes(), raw, source_ids)
        _need(same, f"canonical measurement mismatch: {name}")

        lines = raw.splitlines(keepends=True) if name.endswith(".jsonl") else [raw]
        for line in lines:
            obj = _canonical(line)
            if name == "events.jsonl":
                rows.append(obj)

    return rows


def _expected_arrays(rows):
    """Derive unique permitted compact archive paths from event identities."""
    expected = {}

    for row in rows:
        desc = row["compact"]["compact"]
        if desc is not None:
            key, path = row["event_key"], desc["path"]

            valid = _sha(key) and path == f"compact/{key}.pt" and path not in expected
            _need(valid, "invalid compact member")
            expected[path] = desc["arrays"]
    return expected


def _verify_inventory(root, expected):
    """Require the exact measurement members and canonical archive seal inventory."""

    members = {p.relative_to(root).as_posix() for p in root.rglob("*")}
    valid = (root / "compact").is_dir()
    names = set(FRAMES) | {"compact", "archive-sha256.json"} | set(expected)
    valid = valid and members == names
    _need(valid, "measurement inventory mismatch")

    side = _canonical((root / "archive-sha256.json").read_bytes())
    valid = set(side) == {"files"} and set(side["files"]) == set(expected)
    _need(valid, "archive seal inventory mismatch")
    return side


def _verify_signed_arrays(root, side, expected):
    """Verify each compact file hash and its decoded signed tensor descriptions."""

    for path, desc in expected.items():
        _need(
            file_sha(root / path) == side["files"][path],
            f"compact file SHA mismatch: {path}",
        )

        tensors = torch.load(root / path, weights_only=True, map_location="cpu")
        _need(_describe(tensors) == desc, f"signed array semantic mismatch: {path}")


def verify_measurement(original: Path, fresh: Path, *, source_ids=None) -> None:
    """Validate both runs' canonical frames and decoded signed matrix payloads."""

    for root in (original, fresh):
        valid = root.is_dir() and not root.is_symlink()
        valid = valid and all(not p.is_symlink() for p in root.rglob("*"))
        _need(valid, "unexpected symlink or missing measurement directory")

    rows = _compare_frames(original, fresh, source_ids)
    expected = _expected_arrays(rows)
    for root in (original, fresh):
        side = _verify_inventory(root, expected)
        _verify_signed_arrays(root, side, expected)
