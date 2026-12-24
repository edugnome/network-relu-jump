"""Validate measurements generated from synthetic inputs."""

import hashlib
import math
import struct
from dataclasses import replace

# isort: split
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from measurement_cases import SALT, active_case
from measurement_cases import spectral_inputs as build

from relu_jump.archive import audit, spectrum
from relu_jump.diagnostics.cases import smoke_cases
from relu_jump.events.schema import SegmentID, arrays_sha
from relu_jump.experiments import spectral as cal
from relu_jump.hessian.numeric import NumericalUnresolved


def seal(d, identity):
    """Bind every synthetic slot file except the manifest to its physical digest."""

    files = {
        p.relative_to(d).as_posix(): audit.sha(p)
        for p in d.rglob("*")
        if p.is_file() and p != d / "manifest.json"
    }

    (d / "manifest.json").write_bytes(audit.enc(dict(identity=identity, files=files)))


def make_slot(d, args):
    """Produce probe, endpoint and measurement files with a matching synthetic panel."""
    d.mkdir()
    (d / "endpoints").mkdir()
    data = args["data"]

    torch.save(
        dict(probe_x=data.probe_x, probe_y=data.probe_y, probe_ids=data.probe_ids),
        d / "probe.pt",
    )

    grid = []
    for i, x, y in zip(data.probe_ids, data.probe_x, data.probe_y, strict=True):
        digest = hashlib.sha256(struct.pack(f"<{len(x)}d", *x)).hexdigest()
        grid.append(dict(row=i, label=y.item(), x_sha256=digest))

    states = {}

    for step, (u, v, a, r, _) in args["states"].items():
        path = d / f"endpoints/{step}.pt"
        torch.save(dict(step=step, replay=dict(step=step), U=u, V=v, A=a, R=r), path)
        states[step] = u, v, a, r, audit.sha(path)

    summ = cal.measure_slot(**{**args, "states": states}, out=d / "measurement")
    fields = ("binding_id", "architecture", "dataset", "seed", "widths", "has_skip")
    identity = {k: summ[k] for k in fields}
    seal(d, identity)

    return grid, sorted(states)


def account(d, inputs: tuple[list, list]):
    """Run the physical auditor against a synthetic slot's sealed file inventory."""
    manifest = audit.read(d / "manifest.json")

    spec = dict(selection_salt=SALT, cap=12, matrix_svd_atol=1e-9, matrix_svd_rtol=1e-7)
    return audit.audit_measurement(
        d, manifest["files"], manifest["identity"], *inputs, spec
    )


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    """Produce a shared unaltered slot with both crossing orientations and four
    events.
    """
    d = tmp_path_factory.mktemp("producer") / "slot"
    inputs = make_slot(d, build(active_case(), labels=[0, 1], copies=2))

    return d, inputs


def test_complete_ranked_event_accounting(original):
    """Replayed physical events retain full rank accounting and both spectral
    outcomes.
    """
    d, inputs = original
    counts, events, _ = account(d, inputs)

    assert counts == dict(scanned=4, eligible=4, selected=4)
    assert [r["selection_rank"] for r in events] == [1, 2, 3, 4]

    assert {r["direction"] for r in events} == {
        "inactive-to-active",
        "active-to-inactive",
    }

    for r in events:
        s = r["spectrum"]
        assert s["status"] == "pass" and r["k"] == 3
        assert (s["t2"]["matching"], s["t2"]["required"]) == (3, 1)


@pytest.mark.parametrize(
    "case", ["zero_eta", "zero_active", "fallback", "irrational_skip", "no_selection"]
)
def test_legitimate_producer_outcomes(tmp_path, case):
    """Legitimate zero, fallback, irrational and empty outcomes retain distinct
    statuses.
    """
    cases = smoke_cases()

    if case == "zero_eta":
        args = build(active_case(0))

    elif case == "irrational_skip":
        c = cases["irrational_changing_head"]
        skips = tuple(c.x.new_tensor(t) for t in ([[2], [0]], [[-1], [1]]))
        args = build(c, arch="C", skips=skips)

    else:
        names = dict(fallback="ce_predictor_refusal", no_selection="two_internal_roots")
        names["zero_active"] = "admissible_zero_residual"
        args = build(cases[names[case]])

    d = tmp_path / "slot"
    _, ev, _ = account(d, make_slot(d, args))

    if case == "no_selection":
        assert not ev

        return

    (e,) = ev
    v, s = e["compact"], e["spectrum"]

    if case == "zero_eta":
        assert v["eta_status"] == "undefined" and v["eta_f"] is None
        assert s["status"] == "pass"

    elif case == "fallback":
        assert v["eta_source"] == "ce_interval" and v["eta_f"] == 0 < v["ad_eta_f"]

        assert (
            v["matrix_status"] == "ce_interval_fallback" and s["status"] == "not_tested"
        )
    else:
        assert s["t1"]["status"] == "pass" and s["t2"]["status"] == "vacuous"

        if case == "irrational_skip":
            assert e["exact_time"]["radical"] == "1/2" and len(set(e["r_sha256"])) == 2


def test_compact_manifest_authenticates_the_bytes_decoded(original, tmp_path):
    """A tensor trailer invalidates the manifest before compact evidence is decoded."""
    src, inputs = original
    d = tmp_path / "unsealed"
    shutil.copytree(src, d)
    account(d, inputs)

    (event, *_) = audit.rows(d / "measurement/events.jsonl")
    path = d / "measurement" / event["compact"]["compact"]["path"]

    with path.open("ab") as f:
        f.write(b"unsealed trailer")

    with pytest.raises(AssertionError, match="manifest mismatch"):
        account(d, inputs)


def replace_blocks(d, event, which):
    """Reseal signed block mutations that challenge sign checks or physical axis
    choice.
    """
    desc = event["compact"]["compact"]
    path = d / "measurement" / desc["path"]
    tensors = torch.load(path, weights_only=True)

    if which == "decoy_slice":
        h = torch.zeros_like(tensors["delta_h"])
        m = h.size(0)
        offset = (m + 1) * event["event_id"]["neuron"]

        h[1, offset] = event["reference"]["signed_level"]
        h[0, offset + 1] = event["reference"]["signed_level"]
        changed = {"raw_ad.delta_h": h, "delta_h": h}

    else:
        wrong = -tensors["raw_ad.residual"]
        changed = {"raw_ad.residual": wrong}

        if which == "signed_tensor":
            changed["residual"] = wrong

    tensors.update(changed)

    for k, t in changed.items():
        desc["arrays"][k]["sha256"] = arrays_sha(t)

    torch.save(tensors, path)
    seal_path = d / "measurement/archive-sha256.json"
    side = audit.read(seal_path)
    side["files"][desc["path"]] = audit.sha(path)
    seal_path.write_bytes(audit.enc(side))


def altered_slot(original, tmp_path):
    """Copy a verified four-event slot for isolated, internally resealed mutations."""
    src, inputs = original
    d = tmp_path / "altered"
    shutil.copytree(src, d)
    counts, events, _ = account(d, inputs)

    assert counts == dict(scanned=4, eligible=4, selected=4)
    assert len(events) == 4
    z = d / "measurement"
    candidates = audit.rows(z / "candidates.jsonl")

    return d, inputs, events, candidates


def write_alteration(d, events, candidates):
    """Rewrite mutated candidate/event records and refresh the outer file inventory."""
    z = d / "measurement"

    for name, records in [("events", events), ("candidates", candidates)]:
        (z / (name + ".jsonl")).write_bytes(b"".join(map(audit.enc, records)))

    seal(d, audit.read(d / "manifest.json")["identity"])


@pytest.mark.parametrize(
    "defect",
    ["t2_count", "t2_singulars", "t1_signed_error", "t1_singulars", "t1_scale"],
)
def test_spectral_claim_alteration(original, tmp_path, defect):
    """Resealed changes to spectral counts, values, scales or errors fail
    recomputation.
    """

    d, inputs, events, candidates = altered_slot(original, tmp_path)
    e = events[-1]
    a, b = e["spectrum"]["t1"], e["spectrum"]["t2"]

    if defect == "t2_count":
        b["matching"] = b["required"]

    elif defect == "t2_singulars":
        b["singular_values"] = [b["level"] + 1] * e["k"]
        b["singular_abs_errors"] = [1.0] * e["k"]
        b["required_error"] = 1.0

    elif defect == "t1_signed_error":
        a["signed_error_f"] = a["signed_tol"] / 2

    elif defect == "t1_singulars":
        a["singular_values"][0] += a["sv_tol"] / 2
        a["singular_abs_errors"][0] = abs(
            a["singular_values"][0] - a["singular_targets"][0]
        )

        a["sv_max_error"] = max(a["singular_abs_errors"])

    else:
        a["target_norm_f"] *= 2
        a["signed_tol"] = 1e-9 + 1e-7 * a["target_norm_f"]

    write_alteration(d, events, candidates)

    with pytest.raises(AssertionError, match="spectral accounting mismatch"):
        account(d, inputs)


@pytest.mark.parametrize("defect", ["signed_tensor", "raw_only", "decoy_slice"])
def test_signed_block_alteration(original, tmp_path, defect):
    """Replay detects a changed sign or slice after the file hashes are updated."""
    d, inputs, events, candidates = altered_slot(original, tmp_path)
    replace_blocks(d, events[-1], defect)
    write_alteration(d, events, candidates)

    reason = (
        "AD eta mismatch"
        if defect == "decoy_slice"
        else "compact signed check: residual"
    )

    with pytest.raises(AssertionError, match=reason):
        account(d, inputs)


@pytest.mark.parametrize(
    "defect",
    ["event_neuron", "adjacency", "fraction", "direction", "namespace", "snapshot"],
)
def test_selected_identity_alteration(original, tmp_path, defect):
    """Replay detects any change to the event identity derived from the endpoints."""

    d, inputs, events, candidates = altered_slot(original, tmp_path)
    e = events[-1]

    if defect == "event_neuron":
        e["event_id"]["neuron"] -= 1

    elif defect == "adjacency":
        e["event_id"]["segment"]["step_after"] += 1

    elif defect == "fraction":
        e["event_id"]["fraction"] += 2**-53

    elif defect == "direction":
        directions = ("active-to-inactive", "inactive-to-active")
        e["direction"] = next(d for d in directions if d != e["direction"])

    elif defect == "namespace":
        e["full_event_id"] = "other/" + e["event_key"]
    else:
        e["endpoint_sha256"].reverse()

    write_alteration(d, events, candidates)

    with pytest.raises(AssertionError, match="selected event identity"):
        account(d, inputs)


def test_physical_reference_alteration(original, tmp_path):
    """The endpoint calculation detects a changed sign in the stored sensitivity."""
    d, inputs, events, candidates = altered_slot(original, tmp_path)
    events[-1]["reference"]["alpha"] *= -1
    write_alteration(d, events, candidates)

    with pytest.raises(AssertionError, match="physical reference mismatch"):
        account(d, inputs)


@pytest.mark.parametrize(
    "defect", ["exact_time", "u_mask", "candidate_root", "candidate_segment"]
)
def test_candidate_geometry_alteration(original, tmp_path, defect):
    """Replay reconstructs the root and masks from the original segment."""

    d, inputs, events, candidates = altered_slot(original, tmp_path)
    e = events[-1]
    c = next(c for c in candidates if c["selection_rank"] == e["selection_rank"])

    if defect == "exact_time":
        e["exact_time"] = c["geometry"]["roots"][0]["exact_time"] = {
            "rational": f"{2**99 + 1}/{2**100}"
        }

    elif defect == "u_mask":
        mask = c["geometry"]["branches"]["u_mask"]
        mask[0], mask[1] = mask[1], mask[0]

    elif defect == "candidate_root":
        c["geometry"]["roots"][0]["neuron"] -= 1
    else:
        c["segment"]["seed"] += 1

    write_alteration(d, events, candidates)

    with pytest.raises(AssertionError, match="physical candidate mismatch"):
        account(d, inputs)


def test_selection_rank_alteration(original, tmp_path):
    """A selected rank must match physical salted selection even after resealing."""
    d, inputs, events, candidates = altered_slot(original, tmp_path)
    events[-1]["selection_rank"] -= 1
    write_alteration(d, events, candidates)

    with pytest.raises(AssertionError, match="selected event identity"):
        account(d, inputs)


_COMPACT_DEFECTS = [("ad_eta", "AD eta mismatch")]
_COMPACT_DEFECTS += [
    (name, "CE eta accounting mismatch") for name in ("eta_source", "eta_interval")
]

_COMPACT_DEFECTS += [("ce_eta", "CE eta contradicts signed bounds")]
_COMPACT_DEFECTS += [("block_status", "compact signed check: residual")]


@pytest.mark.parametrize("defect,reason", _COMPACT_DEFECTS)
def test_compact_accounting_alteration(original, tmp_path, defect, reason):
    """Altered ratio sources, intervals and compact checks fail numerical accounting."""
    d, inputs, events, candidates = altered_slot(original, tmp_path)
    v = events[-1]["compact"]

    if defect == "ad_eta":
        v["ad_eta_f"] *= 0.5

    elif defect == "eta_source":
        v["eta_source"] = "raw_ad"

    elif defect == "eta_interval":
        v["eta_f"] *= 0.5
        v["eta_interval"] = [v["eta_f"], v["eta_f"]]

    elif defect == "ce_eta":
        val = v["eta_f"] * 0.5
        eta = dict(eta_status="resolved", eta_f=val, eta_interval=(val, val))
        v.update(cal.meter._eta(eta))

    else:
        v["block_checks"]["residual"]["ad_norm"] *= 2

    write_alteration(d, events, candidates)

    with pytest.raises(AssertionError, match=reason):
        account(d, inputs)


def test_summary_alteration(original, tmp_path):
    """Summary histograms must equal the verified per-event spectral dispositions."""

    d, inputs, events, candidates = altered_slot(original, tmp_path)
    path = d / "measurement/summary.json"
    summary = audit.read(path)
    summary["t2_status"]["pass"] -= 1
    path.write_bytes(audit.enc(summary))

    write_alteration(d, events, candidates)

    with pytest.raises(AssertionError, match="summary mismatch: t2_status"):
        account(d, inputs)


def test_prepare_refusal_keeps_rank_and_does_not_refill(tmp_path, monkeypatch):
    """Preparation failures retain their positions among the twelve events."""

    def refuse(*args, **kwargs):
        """Refuse every selected preparation with an explicit numerical-unresolved
        outcome.
        """
        raise NumericalUnresolved("synthetic preparation refusal")

    monkeypatch.setattr(cal.compact, "prepare", refuse)
    d = tmp_path / "refusal"
    counts, ev, _ = account(
        d, make_slot(d, build(active_case(), labels=[0, 1] * 4, copies=2))
    )

    assert counts == dict(scanned=16, eligible=16, selected=12)
    assert all(
        e["compact"]["compact"] is None and e["spectrum"]["status"] == "not_tested"
        for e in ev
    )


def inject_observation(monkeypatch, change):
    """Inject mutually consistent direct blocks and certificates for independent law
    tests.
    """
    direct = cal.compact.direct
    observation = {}

    def observe(point):
        """Apply the controlled matrix mutation and retain the resulting direct
        observation.
        """
        raw = direct(point)
        change(raw)
        observation.update(raw)

        return raw

    def certify(_):
        """Enclose the controlled ratio and export singleton boxes for the injected
        blocks.
        """
        ratio = math.hypot(*observation["residual"].flatten().tolist()) / math.hypot(
            *observation["delta_h"].flatten().tolist()
        )
        lo, hi = math.nextafter(ratio, 0), math.nextafter(ratio, math.inf)

        certificate: dict = dict(sides={k: (v, v) for k, v in observation.items()})
        certificate.update(eta_status="resolved", eta_interval=(lo, hi))
        certificate.update(eta_f=lo + (hi - lo) * 0.5, reason=None)
        return certificate

    monkeypatch.setattr(cal.compact, "direct", observe)
    monkeypatch.setattr(cal.meter.precision, "enclose_ce", certify)


@pytest.mark.parametrize("factor,expected", [(0.99, "pass"), (1.01, "fail")])
def test_true_t2_cutoff_with_two_outliers(tmp_path, monkeypatch, factor, expected):
    """The active-axis reduction requires k-2 matches at the prescribed tolerance
    cutoff.
    """

    def cutoff_control(tensors):
        """Place one singular value just inside or outside tolerance with two
        outliers.
        """

        h = torch.zeros_like(tensors["delta_h"])
        h[0, 6] = 5**0.5 * (0.5 + factor * (1e-9 + 1e-7 * 0.5))
        tensors["delta_h"] = h

    inject_observation(monkeypatch, cutoff_control)
    d = tmp_path / "cutoff"
    _, (e,), summary = account(d, make_slot(d, build(active_case())))
    s = e["spectrum"]

    assert s["t1"]["status"] == "pass" and s["t2"]["status"] == s["status"] == expected
    assert s["t2"]["matching"] == int(factor < 1) and s["t2"]["required"] == 1
    assert summary["t2_status"][expected] == 1


def test_genuine_direct_law_failure_is_counted_not_malformed(tmp_path, monkeypatch):
    """A consistent direct residual with reversed sign counts as a law failure."""

    def sign_control(tensors):
        """Reverse the observed residual while leaving the Hessian jump unchanged."""
        tensors["residual"] = -tensors["residual"]

    inject_observation(monkeypatch, sign_control)
    d = tmp_path / "failed-law"
    _, (event,), summary = account(d, make_slot(d, build(active_case())))
    s = event["spectrum"]

    assert s["status"] == s["t1"]["status"] == "fail" and s["t2"]["status"] == "pass"
    assert summary["direct_count"] == 1 and summary["direct_confirmation_count"] == 0


@pytest.mark.parametrize("defect", [None, "omit_rank_12", "phantom_unselected"])
def test_physical_population_before_selection(tmp_path, monkeypatch, defect):
    """The auditor rescans every pair before ranking, including unselected
    candidates.
    """

    args = build(active_case(), labels=[0, 1] * 8, copies=2)
    states = args["states"]
    states[72] = (*states[71][:4], states[72][-1])
    scan = cal.measurement._scan
    correct: list[str] = []

    def ordering(eid):
        """Order synthetic events by the same salted digest and key tie-breaker."""
        return hashlib.sha256(
            SALT.encode() + b"\0" + bytes.fromhex(eid.key)
        ).digest(), eid.key

    def disposition(c, geom, key):
        """Change candidate disposition while retaining its physical segment-array
        digest.
        """
        sha = c["geometry"]["segment_arrays_sha256"]
        c.update(event_key=key, geometry={**geom, "segment_arrays_sha256": sha})

    def injected_scan(*a, **kw):
        """Hide a ranked event or add an unselected phantom to challenge physical
        replay.
        """
        cs, rs = scan(*a, **kw)
        ids = sorted(rs, key=ordering)
        correct.extend(i.key for i in ids)

        assert len(rs) == 16

        if defect == "omit_rank_12":
            hidden = ids[11]
            c = next(row for row in cs if row["event_key"] == hidden.key)

            empty = (
                row["geometry"] for row in cs if row["geometry"]["status"] == "no_event"
            )
            geom = next(empty)

            disposition(c, geom, None)
            del rs[hidden]

        if defect == "phantom_unselected":
            for c in cs:
                if c["geometry"]["status"] != "no_event":
                    continue

                phantom = replace(ids[0], segment=SegmentID(**c["segment"]))

                if ordering(phantom) > ordering(ids[11]):
                    geom = next(
                        row["geometry"] for row in cs if row["event_key"] == ids[0].key
                    )
                    disposition(c, geom, phantom.key)

                    checksum = c["geometry"]["segment_arrays_sha256"]
                    rs[phantom] = replace(
                        rs[ids[0]], event_id=phantom, segment_arrays_sha256=checksum
                    )
                    break

            else:
                pytest.fail("expected an unselected phantom in this fixed inventory")

        return cs, rs

    baseline = tmp_path / "baseline"
    baseline_inputs = make_slot(baseline, args)
    counts, _, _ = account(baseline, baseline_inputs)
    assert counts == dict(scanned=32, eligible=16, selected=12)

    d = tmp_path / "slot"

    with monkeypatch.context() as prod:
        prod.setattr(cal.measurement, "_scan", injected_scan)
        inputs = make_slot(d, args)

    output = audit.rows(d / "measurement/events.jsonl")

    assert [e["event_key"] for e in output] == (
        correct[:11] + [correct[12]] if defect == "omit_rank_12" else correct[:12]
    )

    if defect:
        with pytest.raises(AssertionError, match="physical candidate mismatch"):
            account(d, inputs)

    else:
        calls = 0
        real = cal.events.scan_segment

        def counted_scan(*args, **kwargs):
            """Count every physical segment scan performed by the auditor."""
            nonlocal calls
            calls += 1

            return real(*args, **kwargs)

        monkeypatch.setattr(cal.events, "scan_segment", counted_scan)
        counts, _, s = account(d, inputs)

        assert counts == dict(scanned=32, eligible=16, selected=12) and calls == 32
        assert s["scan_status"] == {"eligible": 16, "no_event": 16}


@pytest.mark.parametrize(
    "defect", ["root", "reasons", "issues", "scan_status", "scan_reasons", "search"]
)
def test_rejected_pair_evidence_and_scan_summary(tmp_path, defect):
    """Rejected pairs retain roots, reasons, issues and prescribed search tolerances."""

    d = tmp_path / "slot"
    inputs = make_slot(d, build(smoke_cases()["two_internal_roots"]))
    counts, events, _ = account(d, inputs)

    assert counts == dict(scanned=1, eligible=0, selected=0) and events == []
    path, summary = d / "measurement/candidates.jsonl", d / "measurement/summary.json"
    (c,), s = audit.rows(path), audit.read(summary)
    g = c["geometry"]

    assert g["status"] == "multiple_roots" and c["event_key"] is None

    if defect == "root":
        g["roots"].pop()

    elif defect == "reasons":
        g["reasons"] = ["no_event"]
        s["scan_reasons"] = {"no_event": 1}

    elif defect == "issues":
        g["issues"].append(
            dict(layer="V", neuron=0, interval=[0, 1], detail="identically_zero")
        )

    elif defect == "search":
        s["search"]["time_atol"] *= 2
    else:
        s[defect] = {"no_event": 1}

    path.write_bytes(audit.enc(c))
    summary.write_bytes(audit.enc(s))
    seal(d, audit.read(d / "manifest.json")["identity"])

    if defect in ("root", "reasons", "issues"):
        reason = "physical candidate mismatch"

    elif defect in ("scan_status", "scan_reasons"):
        reason = "physical geometry histogram mismatch"
    else:
        reason = "search tolerance mismatch"

    with pytest.raises(AssertionError, match=reason):
        account(d, inputs)


@pytest.mark.parametrize("refusal", ["wide_block", "no_ce"])
def test_unresolved_matrix_retains_ce_eta_semantics(tmp_path, monkeypatch, refusal):
    """An unresolved matrix can have a resolved cross-entropy ratio."""
    enclose = cal.meter.precision.enclose_ce

    def limited(point):
        """Remove the CE certificate or widen one block while retaining ratio
        evidence.
        """
        if refusal == "no_ce":
            raise NumericalUnresolved("synthetic CE refusal")

        cert = enclose(point)
        cert["sides"]["g_inactive"][0][0, 0] -= 1.0

        return cert

    monkeypatch.setattr(cal.meter.precision, "enclose_ce", limited)
    d = tmp_path / "unresolved"
    _, (e,), s = account(d, make_slot(d, build(active_case())))
    v = e["compact"]

    assert (
        v["matrix_status"] == "unresolved" and e["spectrum"]["status"] == "not_tested"
    )

    if refusal == "no_ce":
        assert v["eta_status"] == "unresolved" and v["eta_f"] is v["eta_source"] is None
    else:
        assert v["eta_status"] == "resolved" and v["eta_source"] == "ce_interval"
        assert s["descriptive_eta_median"] == v["eta_f"]


@pytest.mark.parametrize("defect", ["ad_point_in_interval", "false_ce_without_ad"])
def test_table_eta_is_the_ce_midpoint_not_an_arbitrary_in_range_point(
    tmp_path, monkeypatch, defect
):
    """Displayed ratios must use the CE midpoint and agree with signed norm bounds."""
    case = smoke_cases()["irrational_changing_head"]

    if defect == "false_ce_without_ad":

        def no_ad(_):
            """Refuse direct differentiation so only the CE certificate remains
            available.
            """
            raise NumericalUnresolved("synthetic AD refusal")

        monkeypatch.setattr(cal.compact, "direct", no_ad)

    d = tmp_path / "slot"
    skips = tuple(case.x.new_tensor(t) for t in ([[2], [0]], [[-1], [1]]))
    inputs = make_slot(d, build(case, arch="C", skips=skips))

    _, (e,), _ = account(d, inputs)
    v = e["compact"]

    if defect == "ad_point_in_interval":
        assert v["eta_interval"][0] <= v["ad_eta_f"] <= v["eta_interval"][1]
        assert v["ad_eta_f"] != v["eta_f"]

        v["eta_f"] = v["ad_eta_f"]
        reason = "CE eta accounting mismatch"
    else:
        assert v["matrix_status"] == "ce_interval_fallback" and v["ad_eta_f"] is None

        certificate = dict(eta_status="resolved", eta_f=1.0, eta_interval=(1.0, 1.0))
        v.update(cal.meter._eta(certificate))
        reason = "CE eta contradicts signed bounds"

    z = d / "measurement"
    (z / "events.jsonl").write_bytes(audit.enc(e))

    summary = audit.read(z / "summary.json")
    summary["descriptive_eta_median"] = v["eta_f"]
    (z / "summary.json").write_bytes(audit.enc(summary))
    seal(d, audit.read(d / "manifest.json")["identity"])

    with pytest.raises(AssertionError, match=reason):
        account(d, inputs)


def run_standalone(module, root, out, *, optimized=False):
    """Execute one standalone auditor in isolation, optionally disabling assertions."""
    path = Path(audit.__file__).with_name(module + ".py")
    options = ["-I", "-O"] if optimized else ["-I"]

    if module == "paired_audit":
        options.append("-S")

    command = [sys.executable, *options, str(path), str(root), str(out)]
    return subprocess.run(command, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("module", ["audit", "paired_audit", "spectrum"])
def test_optimized_execution_refused(tmp_path, module):
    """Every assertion-dependent auditor refuses optimized execution before output."""
    out = tmp_path / "out"

    if module == "audit":
        env = {**os.environ, "PYTHONPATH": str(Path(audit.__file__).parents[2])}
        command = [sys.executable, "-O", "-m", "relu_jump.archive.audit"]
        command.extend((str(tmp_path), str(out)))

        process = subprocess.run(
            command, env=env, capture_output=True, text=True, check=False
        )
    else:
        process = run_standalone(module, tmp_path, out, optimized=True)

    assert process.returncode != 0
    assert "RuntimeError" in process.stderr and "-O" in process.stderr
    assert not out.exists()


def make_paired_archive(root):
    """Build a complete twelve-slot paired calibration archive with shared fixed
    panels.
    """
    source = root / "source"
    source.mkdir(parents=True)
    cells = [{"id": f"{a}/{d}"} for a in ("A", "C") for d in ("digits", "fashion")]

    slots = [
        dict(cell_id=c["id"], seed=n, phase="calibration")
        for c in cells
        for n in range(3)
    ]

    panel = [dict(row=i, label=i % 2) for i in range(40)]

    panels = {
        d + "/test": dict(rows=panel, panel_sha256="panel")
        for d in ("digits", "fashion")
    }

    grid = dict(slots=slots, cells=cells, panels=panels)
    cfg = dict(event_cap=12, coverage_min=11, selection_salt=SALT)
    (source / "grid-2x2.json").write_bytes(audit.enc(grid))
    (source / "calibration.json").write_bytes(audit.enc(cfg))

    body = dict(study="synthetic paired archive")
    ident = hashlib.sha256(audit.enc(body)).hexdigest()
    (root / "binding.json").write_bytes(audit.enc(dict(binding_id=ident, body=body)))

    for slot in slots:
        make_paired_slot(root, slot, ident, panel)


def make_paired_slot(root, slot, ident, panel):
    """Populate one paired slot with sealed candidates, shared ranks and completion
    claim.
    """
    arch, dataset = slot["cell_id"].split("/")
    tag = f"{arch}-{dataset}-{slot['seed']}"
    d, claim = root / "results" / tag, root / "claims" / tag

    stage = d / "measurement"
    stage.mkdir(parents=True)
    claim.mkdir(parents=True)

    first = 300 if dataset == "digits" else 12500
    candidates: list[dict] = []

    for step in range(first, first + 64):
        for row in panel:
            segment = dict(step_before=step, example=row["row"])
            candidates.append(dict(segment=segment, geometry=dict(status="ineligible")))

    for n, candidate in enumerate(candidates[:12]):
        candidate.update(event_key=f"{n:064x}", geometry=dict(status="eligible"))

    eligible = candidates[:12]

    def key(c):
        """Rank candidate keys by the fixed salted digest with an event-key
        tie-breaker.
        """
        digest = hashlib.sha256(
            SALT.encode() + b"\0" + bytes.fromhex(c["event_key"])
        ).digest()
        return digest, c["event_key"]

    selected = sorted(eligible, key=key)
    events = []

    for rank, candidate in enumerate(selected, 1):
        candidate["selection_rank"] = rank
        event = dict(event_key=candidate["event_key"], selection_rank=rank)
        event.update(label=panel[candidate["segment"]["example"]]["label"])
        event.update(full=dict(eta_status="resolved"))

        compact: dict = dict(eta_status="resolved", matrix_status="checked_fp64")
        compact.update(eta_f=0.5, eta_interval=[0.4, 0.6])
        event["compact"] = compact
        events.append(event)

    (stage / "candidates.jsonl").write_bytes(b"".join(map(audit.enc, candidates)))
    (stage / "events.jsonl").write_bytes(b"".join(map(audit.enc, events)))
    summary = dict(coverage_gate=True, contingency=dict(both=12))
    summary.update(overlap_disagreements=[], guard_terms={})
    (stage / "summary.json").write_bytes(audit.enc(summary))

    (d / "endpoints").mkdir()

    for step in range(first, first + 65):
        (d / "endpoints" / f"{step}.pt").touch()

    identity = dict(binding_id=ident, slot=slot, panel_sha256="panel")
    seal(d, identity)

    (claim / "claim.json").write_bytes(audit.enc(identity))
    complete = dict(binding_id=ident, manifest_sha256=audit.sha(d / "manifest.json"))
    (claim / "complete.json").write_bytes(audit.enc(complete))


def test_paired_standalone_format_and_coverage(tmp_path):
    """The standalone paired auditor emits complete cell coverage and event CSV rows."""
    root, out = tmp_path / "paired", tmp_path / "out"
    make_paired_archive(root)
    process = run_standalone("paired_audit", root, out)

    assert process.returncode == 0, process.stderr
    result = audit.read(out / "verified.json")

    assert result["complete"] and result["all_cells_pass_coverage"]
    assert len(result["seeds"]) == 12
    assert len((out / "event-outcomes.csv").read_text().splitlines()) == 145


@pytest.mark.parametrize("schema", ["compact", "v2"])
@pytest.mark.parametrize("fallback", [False, True])
def test_spectrum_standalone_format_and_independent_reference(
    original, tmp_path, schema, fallback
):
    """Both accepted event schemas use the independent reference and exclude
    fallback.
    """

    src, inputs = original
    if fallback:
        src = tmp_path / "fallback-source"
        inputs = make_slot(src, build(smoke_cases()["ce_predictor_refusal"]))

    account(src, inputs)
    root, out = tmp_path / "spectra", tmp_path / "out.json"

    for arch in ("A", "C"):
        for dataset in ("digits", "fashion"):
            d = root / "results" / f"{arch}-{dataset}-0"
            shutil.copytree(src, d)

            identity = {**audit.read(d / "manifest.json")["identity"]}
            identity.update(architecture=arch, dataset=dataset)

            if schema == "v2":
                events = audit.rows(d / "measurement/events.jsonl")

                for event in events:
                    event["v2"] = event.pop("compact")

                raw = b"".join(map(audit.enc, events))
                (d / "measurement/events.jsonl").write_bytes(raw)

            seal(d, identity)

    process = run_standalone("spectrum", root, out)
    assert process.returncode == 0, process.stderr
    result = audit.read(out)

    assert set(result) == {
        f"{a}/{d}" for a in ("A", "C") for d in ("digits", "fashion")
    }

    for stat in result.values():
        assert stat["direct_count"] == stat["nonvacuous_T2"] == (0 if fallback else 4)
        assert stat["skipped_not_direct"] == (1 if fallback else 0)
        assert stat["smallest_k"] == stat["largest_k"] == (None if fallback else 3)
        assert stat["largest_signed_residual_F"] < 1e-12


def test_decimal_reference_at_the_common_root(original):
    """Decimal reconstruction matches the physical coefficient at the common root."""
    d, inputs = original
    _, events, _ = account(d, inputs)
    probes = torch.load(d / "probe.pt", weights_only=True, map_location="cpu")

    for e in events:
        segment = e["event_id"]["segment"]

        def load(step):
            """Read a fixture endpoint onto CPU for the independent Decimal
            reference.
            """
            return torch.load(
                d / f"endpoints/{step}.pt", weights_only=True, map_location="cpu"
            )

        x = probes["probe_x"][probes["probe_ids"].index(segment["example"])]
        value = spectrum.ref(
            x, load(segment["step_before"]), load(segment["step_after"]), e, e["label"]
        )
        alpha, radius, mask, neuron = value

        assert math.isclose(alpha, e["reference"]["alpha"], abs_tol=1e-15)
        assert radius == math.sqrt(5)
        assert mask == [True, False, True, True, False]
        assert neuron == 1


def test_two_active_neurons_make_t2_vacuous(tmp_path):
    """With only two active first-layer neurons, the k-2 requirement is vacuous."""
    case = active_case()
    u = case.u0.clone()
    u[3, -1] = -4
    case = replace(case, u0=u, u1=u)

    d = tmp_path / "two-active"
    _, (event,), _ = account(d, make_slot(d, build(case)))
    assert event["k"] == 2
    assert event["spectrum"]["t1"]["status"] == "pass"
    assert event["spectrum"]["t2"]["status"] == "vacuous"


def test_inactive_axis_decoy_does_not_confirm_t2(tmp_path, monkeypatch):
    """Only singular values on active axes count towards the required matches."""

    def inactive_axes(tensors):
        """Place a matching-level decoy on inactive rows or columns of the jump."""
        jump = torch.zeros_like(tensors["delta_h"])

        jump[1, 6] = 0.5 * math.sqrt(5)
        jump[0, 7] = 0.5 * math.sqrt(5)
        tensors["delta_h"] = jump

    inject_observation(monkeypatch, inactive_axes)
    d = tmp_path / "inactive-decoy"
    _, (event,), summary = account(d, make_slot(d, build(active_case())))
    assert event["compact"]["matrix_status"] == "checked_fp64"

    t1, t2 = event["spectrum"]["t1"], event["spectrum"]["t2"]
    assert t1["status"] == "pass" and t2["status"] == "fail"
    assert t2["matching"] == 0 and t2["required"] == 1
    assert summary["direct_count"] == 1 and summary["direct_confirmation_count"] == 0


def test_seed_summary_aggregates_verified_observations(original):
    """Seed summaries report the coverage of the available measurements."""
    d, inputs = original
    counts, events, summary = account(d, inputs)
    manifest = audit.read(d / "manifest.json")
    labels = {row["row"]: row["label"] for row in inputs[0]}

    rows: list[dict] = []
    failures: list[dict] = []

    result = audit._run_summary(
        "A/synthetic", 8989, manifest, labels, counts, events, summary, rows, failures
    )

    assert result["scanned"] == result["eligible"] == result["selected"] == 4
    assert result["resolved"] == result["direct"] == result["direct_pass"] == 4
    assert result["t2_nonvacuous"] == 4 and result["distinct_objects"] == 2

    assert result["violations"] == 0 and failures == []
    assert result["coverage_pass"] is False
    assert len(rows) == 4 and {row["k"] for row in rows} == {3}
    assert result["median_eta"] == summary["descriptive_eta_median"]


def test_secondary_authenticates_before_decode(original, tmp_path, monkeypatch):
    """The secondary spectral auditor hashes the exact tensor bytes before decoding."""
    src, inputs = original
    d = tmp_path / "unsealed-spectrum"
    shutil.copytree(src, d)

    _, events, _ = account(d, inputs)
    name = "measurement/" + events[0]["compact"]["compact"]["path"]

    files = audit.read(d / "manifest.json")["files"]
    tensors = spectrum._load_tensor(d, files, name)
    assert tensors["residual"].dtype == torch.float64
    with (d / name).open("ab") as stream:
        stream.write(b"unapproved trailer")

    def forbidden(*args, **kwargs):
        """Fail if unverified tensor bytes reach deserialization."""
        pytest.fail("unverified tensor bytes reached the decoder")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(AssertionError, match="tensor digest mismatch"):
        spectrum._load_tensor(d, files, name)
