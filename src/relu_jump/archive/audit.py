"""Reconstruct the selected crossings and check two spectra at each one.

Rank all eligible events before checking numerical precision. For each accepted
matrix, recover the expected scales from the endpoints and compare the signed
residual E = M - M_G and the active bias–weight submatrix of M. Only directly
differentiated blocks enter the spectral checks: the interval calculation
itself uses the identities being checked.
"""

import csv
import hashlib
import io
import json
import sys

# isort: split
import math
import statistics as st
import struct
from fractions import Fraction

# isort: split
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cache
from pathlib import Path

import torch

from relu_jump.events.schema import Coordinates, SearchTolerances

# isort: split
from relu_jump.events.schema import MeasurementTolerances, arrays_sha
from relu_jump.experiments import measurement
from relu_jump.hessian import meter
from relu_jump.hessian.meter import BLOCKS
from relu_jump.hessian.numeric import NumericalUnresolved

if not __debug__:
    raise RuntimeError("spectral accounting requires assertions; do not use -O")

ATOL, RTOL = 1e-9, 1e-7


def sha(p):
    """Compute the SHA-256 digest of the stored file."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    """Read a JSON document from the supplied path."""
    return json.loads(p.read_bytes())


def rows(p):
    """Read the event journal in file order."""
    return [json.loads(line) for line in p.open()]


def enc(obj):
    """Produce finite canonical JSON bytes for exact evidence comparisons."""
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def table(out, items):
    """Write nonempty homogeneous records as an exclusive CSV with a header."""
    with out.open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


@cache
def reference_function():
    """Lazily obtain the endpoint-derived physical reference evaluator once."""
    from relu_jump.experiments.spectral import _reference

    return _reference


def verified_bytes(d, files, name):
    """Return member bytes only after matching the manifest's expected digest."""
    raw = (d / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == files[name], f"manifest mismatch: {name}"

    return raw


def load_pt(d, files, name):
    """Deserialize the same authenticated bytes using CPU weights-only loading."""

    return torch.load(
        io.BytesIO(verified_bytes(d, files, name)),
        weights_only=True,
        map_location="cpu",
    )


def ranked_candidates(cands, ev, summ, scope, coords, xs, states, examples, spec):
    """Reconstruct the candidate set and verify the selected events.

    Check the geometry of every example–step pair, including reasons for
    exclusion. Rank eligible events by hash and return the counts and selected
    records, including failed measurements.
    """
    geometry_states = {i: (u, v, a, sha) for i, (u, v, a, _, sha) in states.items()}
    physical, records = measurement._scan(scope, coords, xs, geometry_states)
    scan: Counter[str] = Counter()
    reasons: Counter[str] = Counter()

    assert len(cands) == len(physical) == (len(states) - 1) * len(xs)

    for reported, row in zip(cands, physical, strict=True):
        seg = row["segment"]
        row.update(namespace=scope["provenance"]["namespace"])
        row.update(label=examples[seg["example"]][1])
        status = row["geometry"]["status"]

        assert enc({**reported, "selection_rank": None}) == enc(row), (
            f"physical candidate mismatch: {seg} (expected {status}, "
            f"reported {reported['geometry']['status']})"
        )

        scan[status] += 1
        reasons.update(row["geometry"]["reasons"])

    assert enc(scan) == enc(summ["scan_status"]) and enc(reasons) == enc(
        summ["scan_reasons"]
    ), "physical geometry histogram mismatch"

    by_key = {eid.key: rec for eid, rec in records.items()}
    assert len(by_key) == len(records) == scan["eligible"]

    salt = spec["selection_salt"].encode() + b"\0"
    wanted = sorted(
        by_key, key=lambda k: (hashlib.sha256(salt + bytes.fromhex(k)).digest(), k)
    )[: spec["cap"]]
    ranks = {k: n for n, k in enumerate(wanted, 1)}

    for reported, row in zip(cands, physical, strict=True):
        assert enc(reported["selection_rank"]) == enc(ranks.get(row["event_key"]))

    assert [e["event_key"] for e in ev] == wanted
    counts = dict(scanned=len(physical), eligible=len(by_key), selected=len(wanted))
    assert enc(summ["counts"]) == enc(counts)

    return counts, [by_key[k] for k in wanted]


def physical_event(e, rec, rank, namespace, x, label, panel_sha, left, right):
    """Bind selected identity and signed physical reference to replayed endpoints."""
    _, _, a, r, before = left
    _, _, aa, rr, after = right

    assert [
        rec.provenance.snapshot_before_sha256,
        rec.provenance.snapshot_after_sha256,
    ] == [before, after]

    key = rec.event_id.key

    expected = dict(
        event_key=key,
        full_event_id=f"{namespace}/{key}",
        event_id=asdict(rec.event_id),
    )

    expected.update(selection_rank=rank, exact_time=measurement._time(rec.exact_time))
    expected.update(direction=rec.direction, orientation=rec.orientation)
    expected.update(k=sum(rec.branches.u_mask), label=label)
    expected.update(panel_sha256=panel_sha, x_sha256=arrays_sha(x))

    expected.update(
        endpoint_sha256=[before, after],
        head_arrays_sha256=arrays_sha(a, aa),
    )

    expected["endpoint_arrays_sha256"] = [
        arrays_sha(*s[:3]) if s[3] is None else arrays_sha(*s[:4])
        for s in (left, right)
    ]

    expected.update(
        r_sha256=[None if t is None else arrays_sha(t) for t in (r, rr)],
        segment_arrays_sha256=rec.segment_arrays_sha256,
    )

    assert enc(expected) == enc({k: e[k] for k in expected}), (
        f"selected event identity: {key}"
    )
    reference = reference_function()(x, left, right, rec, label)

    assert enc(reference) == enc(e["reference"]), f"physical reference mismatch: {key}"

    return reference


def ce_norm2_range(tensors, name):
    """Bound a squared Frobenius norm exactly from binary64 interval endpoints.

    Use rational sums of squared nearest/farthest distances to zero in each signed
    box. These exported outer boxes can be wider than the original CE certificate.
    """
    lo, hi = tensors["ce_lo." + name], tensors["ce_hi." + name]
    assert (torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all()

    def sum_squares(t):
        """Sum squared binary64 entries as exact rational values."""
        return sum((Fraction(x) ** 2 for x in t.flatten().tolist() if x), Fraction(0))

    return sum_squares(torch.maximum(lo, -hi).clamp_min(0)), sum_squares(
        torch.maximum(hi, -lo)
    )


def verify_eta(v, tensors):
    """Verify CE ratio status, interval consistency and the displayed midpoint.

    Eta is ||E||_F / ||M||_F, even for direct rows. An undefined ratio requires both
    norm upper bounds to vanish; a reported interval must intersect the ratio range
    allowed by signed exported boxes.
    """
    status, interval = v["ce_eta_status"], v["ce_eta_interval"]
    assert status in ("resolved", "undefined", "unresolved")
    mid = None

    if interval is not None:
        lo, hi = interval
        assert 0 <= lo <= hi and math.isfinite(hi) and status != "undefined"

    if status == "resolved":
        assert interval is not None
        mid = lo + (hi - lo) * 0.5

    if status == "undefined" or interval is not None:
        num = ce_norm2_range(tensors, "residual")
        den = ce_norm2_range(tensors, "delta_h")

        if status == "undefined":
            assert num[1] == den[1] == 0, "undefined CE eta without two zero jump norms"
        else:
            # The tighter CE ratio certificate is computed before binary64 export.

            assert (
                den[1] > 0
                and num[0] <= Fraction(hi) ** 2 * den[1]
                and Fraction(lo) ** 2 * den[0] <= num[1]
            ), "CE eta contradicts signed bounds"

    eta = meter._eta(
        dict(
            eta_status=status, eta_interval=interval, eta_f=mid, reason=v["eta_reason"]
        )
    )

    assert enc(eta) == enc({k: v[k] for k in eta}), "CE eta accounting mismatch"

    return eta


def verify_compact(v, tensors, shape):
    """Check the recorded choice of blocks and the cross-entropy ratio.

    Direct results require agreement with the intervals for all seven blocks and
    the ratio. Otherwise the calculation uses a complete set of interval centers
    or marks the matrices unresolved. The ratio has its own accuracy check.
    """

    if v["stage"] == "prepare":
        assert not tensors and v["compact"] is None and not v["block_checks"]
        assert v["matrix_status"] == v["eta_status"] == "unresolved"
        assert v["denominator_status"] == "unresolved"
        assert v["eta_source"] is v["eta_interval"] is v["eta_f"] is None

        return

    assert v["stage"] == "meter" and set(v["block_checks"]) == set(BLOCKS)
    eta = verify_eta(v, tensors)
    raw = {k: tensors["raw_ad." + k] for k in BLOCKS if "raw_ad." + k in tensors}

    assert not raw or (
        set(raw) == set(BLOCKS) and all(torch.isfinite(t).all() for t in raw.values())
    )
    ad_status, ad_eta = meter._ad_eta(raw or None, eta)

    assert enc([ad_status, ad_eta]) == enc([v["ad_eta_status"], v["ad_eta_f"]]), (
        "AD eta mismatch"
    )

    centers, statuses = {}, []

    for k in BLOCKS:
        check = v["block_checks"][k]

        assert ("ce_lo." + k in tensors) == ("ce_hi." + k in tensors)

        if "ce_lo." + k not in tensors:
            state = "no_certificate"
        else:
            pair = tensors["ce_lo." + k], tensors["ce_hi." + k]

            try:
                center, budget, norms = meter._bounds(pair, shape)
            except NumericalUnresolved:
                state = "unresolved_interval"

            else:
                centers[k] = center

                if raw:
                    compared = meter._compare(raw[k], center, pair, budget, norms)

                    assert enc(compared) == enc({n: check[n] for n in compared}), (
                        f"compact signed check: {k}"
                    )

                    state = compared["status"]
                else:
                    state = "no_ad"

        assert check["status"] == state, f"compact block status: {k}"
        statuses.append(state)

    direct = all(s == "agree" for s in statuses) and ad_status in (
        "agree",
        "both_undefined",
    )

    status = "checked_fp64" if direct else "ce_interval_fallback"
    if not direct and len(centers) != len(BLOCKS):
        status = "unresolved"

    assert v["matrix_status"] == status, "compact matrix disposition"
    assert v["t1_validation"] == (
        "not_tested" if direct else "not_established_ce_dependent"
    )

    for k in BLOCKS:
        assert (k in tensors) == (status != "unresolved")

        if k in tensors:
            selected = raw[k] if direct else centers[k]

            assert arrays_sha(tensors[k]) == arrays_sha(selected), (
                f"compact chosen signed matrix: {k}"
            )


def compact_tensors(d, files, seals, e, shape):
    """Cross-check compact seals, tensor axes, dtypes and semantic array hashes.

    Shape is (m, p * (m + 1)): compact U rows follow (x,1)/||(x,1)||, while
    columns enumerate p affine V rows of m weights and a final bias. The inventory
    digest authenticates bytes before loading; per-array hashes bind their values.
    """
    desc = e["compact"]["compact"]

    if desc is None:
        return {}

    path = f"compact/{e['event_key']}.pt"
    assert path == desc["path"] and seals[path] == files["measurement/" + path]
    tensors = load_pt(d, files, "measurement/" + path)

    assert (
        isinstance(tensors, dict)
        and tensors
        and tensors.keys() == desc["arrays"].keys()
    )

    for name, t in tensors.items():
        assert (
            t.shape == shape and t.dtype == torch.float64 and t.layout == torch.strided
        )

        assert desc["arrays"][name] == dict(
            dtype="<f8", shape=list(shape), sha256=arrays_sha(t)
        )

    assert tensors.keys() <= {
        p + k for k in BLOCKS for p in ("", "raw_ad.", "ce_lo.", "ce_hi.")
    }

    return tensors


def _t1_law(residual, active, cols, ref):
    """Verify signed compact E and its complete singular-value target.

    Alpha is the loss derivative with respect to the switching output; k counts
    active first-layer neurons. Place alpha ||(x,1)|| on disjoint active supports.
    Expect k singular values at its absolute level, zeros elsewhere and Frobenius
    norm sqrt(k) |alpha| ||(x,1)||. Test both signed Frobenius error and singular
    values with absolute-plus-relative tolerances.
    """

    level = abs(ref["signed_level"])
    target = torch.zeros_like(residual)
    target[active, cols] = ref["signed_level"]
    scale = math.sqrt(len(active)) * level
    signed = math.hypot(*(residual - target).flatten().tolist())

    singular = torch.linalg.svdvals(residual).tolist()
    targets = [level] * len(active) + [0.0] * (residual.shape[0] - len(active))
    errors = [abs(a - b) for a, b in zip(singular, targets, strict=True)]
    tol = ATOL + RTOL * level
    result = dict(level=level, level_at_or_below_atol=level <= ATOL)

    result.update(singular_values=singular, singular_targets=targets)
    result.update(singular_abs_errors=errors, sv_max_error=max(errors), sv_tol=tol)

    result.update(
        signed_error_f=signed, target_norm_f=scale, signed_tol=ATOL + RTOL * scale
    )

    result["status"] = (
        "pass" if signed <= result["signed_tol"] and max(errors) <= tol else "fail"
    )

    return result


def _t2_law(jump, active, cols, ref):
    """Check the singular values of the active bias–weight submatrix of M.

    Select the active U rows and corresponding weights of the switching unit.
    Divide by ||(x,1)|| to recover the bias rows. The Gram matrix changes by rank
    at most two, so for k > 2 the k - 2 singular values closest to |alpha| must
    fall within tolerance.
    """
    physical = jump[active, :][:, cols] / ref["radius"]
    singular = torch.linalg.svdvals(physical).tolist() if active else []
    level = abs(ref["alpha"])
    errors = [abs(s - level) for s in singular]

    tol = ATOL + RTOL * level
    required = max(len(active) - 2, 0)
    matching = sum(err <= tol for err in errors)
    result = dict(level=level, level_at_or_below_atol=level <= ATOL)
    result.update(singular_values=singular, singular_abs_errors=errors)

    result.update(required=required, matching=matching, sv_tol=tol)
    result["required_error"] = sorted(errors)[required - 1] if required else None

    result["status"] = (
        "vacuous" if not required else "pass" if matching >= required else "fail"
    )

    return result


def spectral_laws(rec, ref, tensors):
    """Compare the residual and bias–weight spectra with endpoint predictions.

    Both checks require finite values. Either matrix can fail its own tolerance.
    The multiplicity constraint applies for k > 2.
    """
    active = [i for i, on in enumerate(rec.branches.u_mask) if on]

    assert active == ref["active_indices"]
    j = rec.event_id.neuron
    residual, jump = tensors["raw_ad.residual"], tensors["raw_ad.delta_h"]
    cols = [j * (residual.shape[0] + 1) + i for i in active]

    t1 = _t1_law(residual, active, cols, ref)
    t2 = _t2_law(jump, active, cols, ref)
    norms = t1["target_norm_f"], t1["signed_error_f"]
    values = (*norms, *t1["singular_values"], *t2["singular_values"])

    if not all(math.isfinite(val) for val in values):
        raise OverflowError("unrepresentable spectral observation")

    status = "fail" if "fail" in (t1["status"], t2["status"]) else "pass"
    return dict(status=status, reason=None, t1=t1, t2=t2)


def verify_spectrum(e, rec, ref, tensors):
    """Verify the recorded spectral result for one event.

    Only checked FP64 matrices enter the comparison. A missing reference, failed
    SVD or overflow leaves the result unresolved. A finite discrepancy above
    tolerance counts as a failed comparison.
    """
    v, reported = e["compact"], e["spectrum"]

    if v["matrix_status"] != "checked_fp64":
        reason = f"{v['matrix_status']}; eta={v['eta_status']}"
        expected = dict(status="not_tested", reason=reason, t1=None, t2=None)

    elif ref["status"] == "unresolved":
        expected = dict(status="unresolved", reason=ref["reason"], t1=None, t2=None)
    else:
        assert ref["status"] == "resolved"

        try:
            expected = spectral_laws(rec, ref, tensors)
        except (torch.linalg.LinAlgError, OverflowError):
            assert isinstance(reported["reason"], str) and reported["reason"]

            expected = dict(
                status="unresolved", reason=reported["reason"], t1=None, t2=None
            )

    assert enc(expected) == enc(reported), (
        f"spectral accounting mismatch: {e['event_key']}"
    )

    return expected


def _measurement_identity(summ, identity, spec):
    """Bind calibration namespace, precision, tolerances and selection to slot
    identity.
    """
    namespace = "/".join(
        str(identity[k]) for k in ("binding_id", "architecture", "dataset", "seed")
    )
    prov = summ["provenance"]

    assert (
        namespace == summ["namespace"] == prov["namespace"]
        and summ["phase"] == "calibration"
    )

    for name in ("binding_id", "architecture", "dataset", "seed", "widths", "has_skip"):
        assert summ[name] == identity[name]

    assert summ["loss"] == "cross_entropy" and summ["reference_precision"] == 100
    assert (summ["spectrum_atol"], summ["spectrum_rtol"]) == (ATOL, RTOL)
    assert summ["salt"] == spec["selection_salt"] and summ["cap"] == spec["cap"]

    return namespace, prov


def _measurement_panel(d, files, identity, grid_rows, summ):
    """Authenticate probe bytes and bind their order, labels and values to the panel."""
    n = identity["widths"][0]
    probes = load_pt(d, files, "probe.pt")

    assert probes["probe_ids"] == tuple(row["row"] for row in grid_rows)
    assert probes["probe_y"].shape == (len(grid_rows),)
    assert torch.isfinite(probes["probe_x"]).all()

    panel, examples = [], {}

    for row, x, y in zip(grid_rows, probes["probe_x"], probes["probe_y"], strict=True):
        assert x.shape == (n,) and x.dtype == torch.float64 and y.dtype == torch.long
        assert y.item() == row["label"]
        digest = hashlib.sha256(struct.pack(f"<{n}d", *x.tolist())).hexdigest()

        assert digest == row["x_sha256"]

        panel.append(
            dict(example=row["row"], label=row["label"], x_sha256=arrays_sha(x))
        )
        examples[row["row"]] = x, y.item()

    panel_sha = hashlib.sha256(enc(panel)).hexdigest()
    prov = summ["provenance"]

    assert (
        panel == summ["panel"]
        and panel_sha == summ["panel_sha256"] == prov["dataset_sha256"]
    )
    assert len(examples) == len(panel)

    return probes, panel, panel_sha, examples


def _measurement_endpoint(d, files, identity, summ, step):
    """Authenticate an endpoint and validate affine shapes, optional skip and
    digests.
    """
    n, m, p, q = identity["widths"]
    name = f"endpoints/{step}.pt"
    state = load_pt(d, files, name)

    assert state["step"] == state["replay"]["step"] == step
    u, v, a, r = (state[k] for k in ("U", "V", "A", "R"))
    assert [t.shape for t in (u, v, a)] == [(m, n + 1), (p, m + 1), (q, p + 1)]
    assert (r is not None) == identity["has_skip"] and (r is None or r.shape == (q, n))

    native = (u, v, a) if r is None else (u, v, a, r)
    for t in native:
        assert t.dtype == torch.float64 and t.layout == torch.strided
        assert torch.isfinite(t).all()

    assert summ["endpoints"][str(step)] == dict(
        file_sha256=files[name],
        arrays_sha256=arrays_sha(*native),
        r_sha256=None if r is None else arrays_sha(r),
    )

    return u, v, a, r, files[name]


def _measurement_scope(identity, summ, panel, prov):
    """Reconstruct scan scope using the prescribed search and measurement tolerances."""
    search, measurement = asdict(SearchTolerances()), asdict(MeasurementTolerances())

    assert enc(summ["search"]) == enc(search), "search tolerance mismatch"
    assert enc(summ["measurement"]) == enc(measurement), (
        "measurement tolerance mismatch"
    )

    scope = dict(dataset=identity["dataset"], split="test", seed=identity["seed"])
    scope.update(phase="pilot", probe=panel, provenance=prov)
    scope.update(search=search, measurement=measurement)

    return scope


def _archive_seals(d, files, ev):
    """Require archive seals to cover exactly the selected compact tensor files."""
    frame = verified_bytes(d, files, "measurement/archive-sha256.json")
    seals = json.loads(frame)["files"]

    selected = (e for e in ev if e["compact"]["compact"] is not None)
    expected = {f"compact/{e['event_key']}.pt" for e in selected}

    compact_files = (k for k in files if k.startswith("measurement/compact/"))
    actual = {k.removeprefix("measurement/") for k in compact_files}
    assert set(seals) == expected == actual

    return seals


def _measurement_events(d, files, ev, selected, context):
    """Verify selected physical records, signed compact evidence and spectral
    outcomes.
    """
    namespace, panel_sha, examples, states, shape = context
    seals = _archive_seals(d, files, ev)

    for rank, (e, rec) in enumerate(zip(ev, selected, strict=True), 1):
        seg = rec.event_id.segment
        x, label = examples[seg.example]

        left, right = states[seg.step_before], states[seg.step_after]
        ref = physical_event(e, rec, rank, namespace, x, label, panel_sha, left, right)
        tensors = compact_tensors(d, files, seals, e, shape)

        verify_compact(e["compact"], tensors, shape)
        e["spectrum"] = verify_spectrum(e, rec, ref, tensors)


def _measurement_summary(summ, ev):
    """Recompute status histograms, direct coverage and descriptive resolved-ratio
    median.
    """
    spectra = [e["spectrum"] for e in ev]
    histograms = {"matrix_status": [e["compact"]["matrix_status"] for e in ev]}
    histograms["eta_status"] = [e["compact"]["eta_status"] for e in ev]
    histograms["spectrum_status"] = [s["status"] for s in spectra]

    for law in ("t1", "t2"):
        histograms[law + "_status"] = [(s[law] or s)["status"] for s in spectra]

    for field, values in histograms.items():
        assert Counter(values) == Counter(summ[field]), f"summary mismatch: {field}"

    assert summ["direct_count"] == sum(
        e["compact"]["matrix_status"] == "checked_fp64" for e in ev
    )

    confirmations = (
        e["compact"]["eta_status"] == "resolved" and e["spectrum"]["status"] == "pass"
        for e in ev
    )

    assert summ["direct_confirmation_count"] == sum(confirmations)
    assert summ["nonvacuous_t2"] == sum(
        s["t2"] is not None and s["t2"]["status"] != "vacuous" for s in spectra
    )

    etas = [
        Fraction(e["compact"]["eta_f"])
        for e in ev
        if e["compact"]["eta_status"] == "resolved"
    ]

    assert enc(summ["descriptive_eta_median"]) == enc(
        float(st.median(etas)) if etas else None
    )

    assert enc(summ["coverage_gate"]) == enc(
        len(ev) == 12 and len(etas) >= 11 and summ["direct_count"] >= 11
    )


def audit_measurement(d, files, identity, grid_rows, steps, spec):
    """Reconstruct a run from a trusted inventory and verify its summaries.

    Verify file contents before loading tensors. Rebuild the test panel, training
    window and selected events, then check block accuracy, spectra and counts.
    """

    assert torch.get_num_threads() == 1
    assert (spec["matrix_svd_atol"], spec["matrix_svd_rtol"]) == (ATOL, RTOL)

    def frame(name):
        """Authenticate a measurement frame before its JSON contents are interpreted."""
        return verified_bytes(d, files, "measurement/" + name)

    cands = [json.loads(line) for line in frame("candidates.jsonl").splitlines()]
    ev = [json.loads(line) for line in frame("events.jsonl").splitlines()]

    summ = json.loads(frame("summary.json"))
    namespace, prov = _measurement_identity(summ, identity, spec)
    probes, panel, panel_sha, examples = _measurement_panel(
        d, files, identity, grid_rows, summ
    )

    n, m, p, _ = identity["widths"]

    steps = tuple(steps)

    assert len(steps) >= 2 and steps == tuple(range(steps[0], steps[0] + len(steps)))
    states = {
        step: _measurement_endpoint(d, files, identity, summ, step) for step in steps
    }

    assert set(summ["endpoints"]) == {str(i) for i in states}
    scope = _measurement_scope(identity, summ, panel, prov)

    coords = Coordinates.row_major((m, n + 1), (p, m + 1))
    counts, selected = ranked_candidates(
        cands, ev, summ, scope, coords, probes["probe_x"], states, examples, spec
    )

    context = namespace, panel_sha, examples, states, (m, p * (m + 1))
    _measurement_events(d, files, ev, selected, context)
    _measurement_summary(summ, ev)

    return counts, ev, summ


def _verified_run(slot, c, d, ident, grid, spec):
    """Bind a completed slot to its full inventory, training window and measurements."""
    cell, seed = slot["cell_id"], slot["seed"]
    arch, ds = cell.split("/")
    done = read(c / "complete.json")

    m = read(d / "manifest.json")
    i = m["identity"]
    manifest = sha(d / "manifest.json")

    assert manifest == done["manifest_sha256"]
    assert done["binding_id"] == i["binding_id"] == ident
    assert i == read(c / "claim.json") and not (c / "failed.json").exists()
    assert i["slot"] == slot and i["has_skip"] == (arch == "C")
    assert i["architecture"] == arch and i["dataset"] == ds and i["seed"] == seed

    assert {
        p.relative_to(d).as_posix(): sha(p)
        for p in d.rglob("*")
        if p.is_file() and p != d / "manifest.json"
    } == m["files"]

    panel = grid["panels"][ds + "/test"]
    assert i["panel_sha256"] == panel["panel_sha256"]
    labels = {a["row"]: a["label"] for a in panel["rows"]}
    first = 300 if ds == "digits" else 12500

    assert {int(p.stem) for p in (d / "endpoints").iterdir()} == set(
        range(first, first + 65)
    )
    t = read(d / "training.json")

    fields = ("epochs_completed", "first_step", "last_step", "states_emitted")
    training = tuple(t[k] for k in fields)
    assert training == (30, first, first + 64, 65)

    assert i["widths"] == next(c["widths"] for c in grid["cells"] if c["id"] == cell)
    counts, ev, summ = audit_measurement(
        d, m["files"], i, panel["rows"], range(first, first + 65), spec
    )

    return manifest, m, labels, counts, ev, summ


def _event_identity(e, cell, seed, manifest, labels):
    """Verify event seed, dataset, panel label and adjacent endpoint identities."""
    arch, ds = cell.split("/")
    seg = e["event_id"]["segment"]

    assert seg["seed"] == seed and seg["dataset"] == ds
    assert e["label"] == labels[seg["example"]] and seg["split"] == "test"
    before = seg["step_before"]

    assert e["endpoint_sha256"] == [
        manifest["files"][f"endpoints/{step}.pt"] for step in (before, before + 1)
    ]
    assert all((v is not None) == (arch == "C") for v in e["r_sha256"])

    return seg


def _law_statistics(e, totals):
    """Accumulate direct spectral outcomes, preserving failures and vacuous
    reductions.
    """
    s = e["spectrum"]

    if e["compact"]["matrix_status"] != "checked_fp64":
        assert s["status"] == "not_tested"

        return

    totals["spectrum"][s["status"]] += 1

    if s["status"] != "pass":
        totals["violations"].append({"event": e["event_key"], "status": s["status"]})

    if s["status"] not in ("pass", "fail"):
        return

    a, h = s["t1"], s["t2"]
    k = e["k"]
    totals["ks"].append(k)
    totals["t2"][h["status"]] += 1

    assert len(e["reference"]["active_indices"]) == k and len(h["singular_values"]) == k
    assert h["required"] == max(0, k - 2)
    expected = "vacuous" if k <= 2 else "pass" if h["matching"] >= k - 2 else "fail"

    assert h["status"] == expected
    signed, per, err = a["signed_error_f"], a["sv_max_error"], h["required_error"]
    totals["errors"][0].append(signed)
    totals["errors"][1].append(per)

    if err is not None:
        totals["errors"][2].append(err)

    assert (a["status"] == "pass") == (
        signed <= 1e-9 + 1e-7 * a["target_norm_f"]
        and per <= 1e-9 + 1e-7 * abs(a["level"])
    )

    assert (s["status"] == "pass") == (
        a["status"] == "pass" and h["status"] in ("pass", "vacuous")
    )
    totals["low"] += int(a["level"] <= 1e-9)


def _summary_event_row(e, cell, seed, seg):
    """Flatten one verified event's identity, ratio and spectral dispositions."""

    v = e["compact"]
    row = dict(cell=cell, seed=seed, rank=e["selection_rank"])
    row.update(event_key=e["event_key"], example=seg["example"], label=e["label"])
    row.update(k=e["k"], matrix=v["matrix_status"], eta_status=v["eta_status"])
    row.update(eta=v["eta_f"], spectrum=e["spectrum"]["status"])

    return row


def _seed_statistics(cell, seed, counts, ev, summ, totals):
    """Derive one seed's coverage, direct-law counts and observed error extrema."""
    mm, ee, tt, t2 = (totals[k] for k in ("matrix", "eta", "spectrum", "t2"))
    coverage = len(ev) == 12 and ee["resolved"] >= 11 and mm["checked_fp64"] >= 11

    assert coverage == summ["coverage_gate"]
    row = dict(
        cell=cell, seed=seed, scanned=counts["scanned"], eligible=counts["eligible"]
    )
    row.update(selected=len(ev), resolved=ee["resolved"], direct=mm["checked_fp64"])

    row.update(fallback=mm["ce_interval_fallback"], unresolved=mm["unresolved"])
    row.update(unknown_eta=len(ev) - ee["resolved"], direct_pass=tt["pass"])
    row.update(
        t2_nonvacuous=t2["pass"] + t2["fail"], violations=len(totals["violations"])
    )

    row.update(distinct_objects=len(totals["examples"]), coverage_pass=coverage)
    row.update(median_eta=summ["descriptive_eta_median"])

    row.update(
        k_min=min(totals["ks"], default=None), k_max=max(totals["ks"], default=None)
    )

    row.update(signed_error_max=max(totals["errors"][0], default=None))
    row.update(sv_error_max=max(totals["errors"][1], default=None))

    row.update(
        t2_error_max=max(totals["errors"][2], default=None),
        t1_levels_below_atol=totals["low"],
    )

    return row


def _run_summary(cell, seed, m, labels, counts, ev, summ, eventrows, law_fails):
    """Collect verified event rows and spectral violations into a seed summary."""
    totals: dict = {k: Counter() for k in ("matrix", "eta", "spectrum", "t2")}
    totals.update(low=0, examples=set(), ks=[], errors=[[], [], []], violations=[])

    for e in ev:
        seg = _event_identity(e, cell, seed, m, labels)
        totals["examples"].add(seg["example"])

        totals["matrix"][e["compact"]["matrix_status"]] += 1
        totals["eta"][e["compact"]["eta_status"]] += 1
        _law_statistics(e, totals)
        eventrows.append(_summary_event_row(e, cell, seed, seg))

    row = _seed_statistics(cell, seed, counts, ev, summ, totals)
    law_fails.extend(totals["violations"])

    return row


def _replay_seeds(cell, slots, rows):
    """Select the first registered replay seed and a nonempty substitute if needed."""
    first = min(s["seed"] for s in slots if s["cell_id"] == cell)
    expected = [first]
    firstrow = next((s for s in rows if s["seed"] == first), None)

    if firstrow and firstrow["selected"] == 0:
        nonempty = next((s for s in rows if s["selected"]), None)

        if nonempty:
            expected.append(nonempty["seed"])

    return expected


def _cell_replays(r, cell, seeds, ident, manifests, replays, missing):
    """Verify required replay receipts against the exact completed seed manifests."""
    arch, ds = cell.split("/")
    complete = True

    for seed in seeds:
        tag = f"{arch}-{ds}-{seed}"
        p = r / "replay" / tag / "verification.json"

        if not p.is_file():
            missing.append(tag)
            complete = False
            continue

        rr = read(p)

        assert rr["verified"] and rr["fit"] is False
        assert rr["manifest_sha256"] == manifests[tag]
        assert rr["identity"]["binding_id"] == ident
        assert rr["identity"] == read(r / "claims" / tag / "claim.json")
        replays[tag] = sha(p)

    return complete


def _cell_decision(total, rows, replay_ok, eventrows, cell):
    """Combine coverage, direct laws, nonvacuous reduction and replay into cell
    status.
    """

    med = [a["median_eta"] for a in rows if a["median_eta"] is not None]
    passed = len(rows) == 3 and all(a["coverage_pass"] for a in rows)
    passed = passed and total["direct"] == total["direct_pass"]
    passed = passed and total["t2_nonvacuous"] > 0 and replay_ok
    result = dict(total, n_seeds=len(rows), calibration_pass=passed)

    result["median_of_seed_medians"] = st.median(med) if len(med) == 3 else None
    result["range_seed_medians"] = [min(med), max(med)] if med else None
    result["distinct_examples"] = len(
        {e["example"] for e in eventrows if e["cell"] == cell}
    )

    return result


def _verify_replays(r, ident, slots, groups, manifests, eventrows):
    """Aggregate cell outcomes and retain absent required replay receipts."""
    cells = {}
    replays: dict[str, str] = {}
    replay_missing: list[str] = []

    fields: tuple[str, ...] = ("scanned", "eligible", "selected", "resolved", "direct")
    fields += ("fallback", "unresolved", "direct_pass", "violations")
    fields += ("t2_nonvacuous", "t1_levels_below_atol")

    for cell in dict.fromkeys(s["cell_id"] for s in slots):
        group = groups[cell]
        total = {k: sum(a[k] for a in group) for k in fields}
        rows = sorted(group, key=lambda s: s["seed"])
        expected = _replay_seeds(cell, slots, rows)

        replay_ok = _cell_replays(
            r, cell, expected, ident, manifests, replays, replay_missing
        )
        cells[cell] = _cell_decision(total, rows, replay_ok, eventrows, cell)

    return cells, replays, replay_missing


def _study_binding(r):
    """Verify the self-bound study design, grid identities and registered fit slots."""
    b = read(r / "binding.json")
    ident = b["binding_id"]

    assert hashlib.sha256(enc(b["body"])).hexdigest() == ident
    assert b["body"]["run_directory"] == str(r)

    spec = read(r / "source/design/design.json")
    grid = read(r / "source/design/grid.json")

    assert sha(r / "source/design/design.json") == b["body"]["design_sha256"]
    assert sha(r / "source/design/grid.json") == b["body"]["grid_sha256"]

    slots = spec["fit_slots"]

    assert (
        slots == b["body"]["slots"]
        and len(slots) == 15
        and not spec["confirmation_fits"]
    )

    return ident, spec, grid, slots


def _study_runs(r, ident, spec, grid, slots, eventrows):
    """Audit each completed registered slot and retain uncompleted attempt metadata."""

    seedrows, missing = [], []
    law_fails: list[dict] = []
    manifests = {}
    groups = defaultdict(list)
    planned = {s["cell_id"].replace("/", "-") + "-" + str(s["seed"]) for s in slots}

    assert {p.name for p in (r / "claims").iterdir()} <= planned
    assert {p.name for p in (r / "results").iterdir()} <= planned

    for slot in slots:
        cell, seed = slot["cell_id"], slot["seed"]
        arch, ds = cell.split("/")
        tag = f"{arch}-{ds}-{seed}"
        d, c = r / "results" / tag, r / "claims" / tag

        if not (c / "complete.json").is_file():
            row = dict(tag=tag, claimed=(c / "claim.json").exists())
            row["failed"] = (c / "failed.json").exists()
            missing.append(row)
            continue

        manifests[tag], m, labels, counts, ev, summ = _verified_run(
            slot, c, d, ident, grid, spec
        )

        row = _run_summary(
            cell, seed, m, labels, counts, ev, summ, eventrows, law_fails
        )

        seedrows.append(row)
        groups[cell].append(row)

    return seedrows, manifests, missing, law_fails, groups


def _write_decision(out, result, seedrows, eventrows):
    """Write the decision and available seed/event tables to a new directory."""
    out.mkdir()
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    (out / "decision.json").write_text(text)

    if seedrows:
        table(out / "seeds.csv", seedrows)

    if eventrows:
        table(out / "events.csv", eventrows)

    payload = dict(completed=len(seedrows), all_five_pass=result["all_five_pass"])
    payload.update(cells=result["cells"], replay_missing=result["replay_missing"])
    print(json.dumps(payload, sort_keys=True))


def main(r, out):
    """Recompute the spectral study summaries from complete measurement records."""

    assert not out.exists()
    torch.set_num_threads(1)
    ident, spec, grid, slots = _study_binding(r)
    eventrows: list[dict] = []

    seedrows, manifests, missing, law_fails, groups = _study_runs(
        r, ident, spec, grid, slots, eventrows
    )

    cells, replays, replay_missing = _verify_replays(
        r, ident, slots, groups, manifests, eventrows
    )

    result = dict(mode=spec["mode"], binding=ident, registered_slots=len(slots))
    result.update(completed=len(seedrows), missing=missing, manifest_sha256=manifests)

    result.update(cells=cells, replay_sha256=replays, replay_missing=replay_missing)
    result.update(
        direct_violations=law_fails,
        all_five_pass=all(v["calibration_pass"] for v in cells.values()),
    )

    result["confirmation_fits"] = 0
    _write_decision(out, result, seedrows, eventrows)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
