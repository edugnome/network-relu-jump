"""Compare both meters on fixed events against exact CE branch derivatives."""

import hashlib
import json
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from measurement_cases import SALT
from measurement_cases import paired_inputs as inputs

from relu_jump.diagnostics.cases import smoke_cases
from relu_jump.events import detection as events
from relu_jump.events.schema import EventID, SegmentID, arrays_sha
from relu_jump.experiments import paired as cal
from relu_jump.hessian.numeric import NumericalUnresolved


def rows(path):
    """Read the paired measurements in their recorded order."""
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def run(out, args):
    """Run both meters and require the returned summary to match its saved form."""
    s = cal.measure_slot(out=out, **args)
    assert s == json.loads((out / "summary.json").read_bytes())
    return s, rows(out / "events.jsonl")


@pytest.mark.parametrize(
    "case_name",
    ["nonzero_residual", "ce_predictor_refusal", "irrational_changing_head"],
)
def test_positive_partial_zero_and_bad_geometry(tmp_path, case_name):
    """Both meters retain signed agreement, including predictor-refusal fallback."""

    out = tmp_path / case_name
    summary, (row,) = run(out, inputs(smoke_cases()[case_name]))
    assert summary["counts"]["scanned"] == 1 and not summary["coverage_gate"]
    (candidate,) = rows(out / "candidates.jsonl")

    old, new = row["full"], row["compact"]
    assert row["direction"] == "inactive-to-active" and row["k"] == 1
    assert row["exact_time"] == candidate["geometry"]["roots"][0]["exact_time"]
    assert new["eta_status"] == old["eta_status"] == "resolved"

    want = (
        "ce_interval_fallback"
        if case_name == "ce_predictor_refusal"
        else "checked_fp64"
    )

    assert new["matrix_status"] == want and new["eta_source"] == "ce_interval"
    assert new["eta_interval"][0] <= new["eta_f"] <= new["eta_interval"][1]
    assert new["threshold_relation"] in ("below", "above", "contains_threshold")

    assert summary["contingency"] == dict(
        full_only=0, compact_only=0, both=1, neither=0
    )
    assert row["agreement"]["eta"]["status"] == "agree"
    assert set(row["agreement"]["signed"]) == set(cal.meter.BLOCKS)

    payload = torch.load(
        out / new["compact"]["path"], map_location="cpu", weights_only=True
    )
    for block in cal.meter.BLOCKS:
        assert arrays_sha(payload[block]) == new["compact"]["arrays"][block]["sha256"]

    if case_name == "ce_predictor_refusal":
        assert old["stage"] == "prediction" and old["reason"]
        assert old["reference_admitted"] and old["eta_f"] is not None
        assert old["t1_status"] == old["t2_status"] == "unresolved"
        assert row["alpha"] is None

    else:
        assert row["alpha"] is not None and old["stage"] == "complete"


def test_multiple_roots_excluded_before_measurement(tmp_path):
    """Segments with several roots count only towards the search totals."""
    summary, events = run(
        tmp_path / "multiple", inputs(smoke_cases()["two_internal_roots"])
    )
    (candidate,) = rows(tmp_path / "multiple/candidates.jsonl")

    assert summary["counts"]["scanned"] == 1 and not summary["coverage_gate"]
    assert not events and summary["scan_status"] == {"multiple_roots": 1}
    assert candidate["event_key"] is None and sum(summary["contingency"].values()) == 0


def test_zero_denominator_is_undefined(tmp_path):
    """A zero readout gives an undefined ratio without invalidating signed blocks."""

    case = smoke_cases()["nonzero_residual"]
    zero = replace(
        case, head0=torch.zeros_like(case.head0), head1=torch.zeros_like(case.head1)
    )
    summary, (row,) = run(tmp_path / "zero", inputs(zero))

    assert row["full"]["eta_status"] == row["compact"]["eta_status"] == "undefined"
    assert row["compact"]["denominator_status"] == "zero"
    assert row["compact"]["eta_f"] is None
    assert summary["contingency"]["neither"] == 1
    assert summary["matrix_status"]["checked_fp64"] == 1


@pytest.mark.parametrize("order", [[0, 1, 2], [1, 2, 0]])
def test_2pow58_true_signed_controls(tmp_path, order):
    """Reordered cancellation controls match exact signed jumps despite refusal."""

    c = smoke_cases()["backward_cancellation"]
    v0, v1 = c.v0[order], c.v1[order]
    head0, head1 = c.head0[:, [*order, 3]], c.head1[:, [*order, 3]]
    c = replace(c, v0=v0, v1=v1, head0=head0, head1=head1)

    out = tmp_path / "exceptional"
    s, (r,) = run(out, inputs(c))
    m = r["compact"]

    assert r["full"]["eta_f"] is None and r["full"]["reason"]
    assert s["contingency"]["compact_only"] == 1
    assert sum(s["matrix_status"].values()) == 1

    assert (m["matrix_status"] == "checked_fp64") == all(
        x["status"] == "agree" for x in m["block_checks"].values()
    )

    if order == [0, 1, 2]:
        assert s["matrix_status"]["ce_interval_fallback"] == 1
        assert m["t1_validation"] == "not_established_ce_dependent"

    saved = torch.load(
        out / m["compact"]["path"], map_location="cpu", weights_only=True
    )
    cols = [2 * order.index(k) + i for k in (0, 1, 2) for i in (0, 1)]

    dh, dg = cancellation_jumps(c, order)
    torch.testing.assert_close(saved["delta_h"][:, cols], dh)
    torch.testing.assert_close(saved["delta_g"][:, cols], dg)

    expected_eta = float((dh - dg).norm() / dh.norm())
    assert m["eta_f"] == pytest.approx(expected_eta)


def test_actual_guard_cause_vs_unknown(tmp_path, monkeypatch):
    """Each reported cause comes from the measured contraction budget."""

    c = smoke_cases()["nonzero_residual"]
    a = c.x.new_tensor([[4, 128], [0, 0]])
    u = c.x.new_tensor([[0, 1]])
    v0, v1 = c.x.new_tensor([[8, -9]]), c.x.new_tensor([[8, -7]])
    c = replace(c, u0=u, u1=u, v0=v0, v1=v1, head0=a, head1=a)

    s, (r,) = run(tmp_path / "physical-guard", inputs(c))
    assert (
        "ZUV" in r["full"]["guard"]["dominant_terms"] and s["guard_terms"]["ZUV"] == 1
    )

    def fail(*args):
        """Raise the same exception message with an empty budget."""
        raise NumericalUnresolved(
            "backward contraction spacing exceeds absolute path budget"
        )

    monkeypatch.setattr(cal.bridge, "measure_event", fail)
    s, (r,) = run(tmp_path / "not-observed", inputs(c))
    assert r["full"]["guard"] is None and not s["guard_terms"]


def test_no_refills_or_label_caps_and_architecture_not_in_rank(tmp_path, monkeypatch):
    """Selection ranks depend on event IDs and the shared salt."""
    c = smoke_cases()["nonzero_residual"]
    args = inputs(c, labels=[0, 1] * 4, copies=2)

    def fail(*args, **kwargs):
        """Refuse every compact preparation after event selection."""
        raise NumericalUnresolved("synthetic prepare numerical refusal")

    real = cal.compact.prepare
    monkeypatch.setattr(cal.compact, "prepare", fail)
    s, evs = run(tmp_path / "A", args)

    assert s["counts"] == {"scanned": 16, "eligible": 16, "selected": 12}
    assert not s["coverage_gate"] and s["contingency"]["full_only"] == 12

    assert s["diversity"]["eligible"]["unique_examples"] == 8
    assert s["diversity"]["eligible"]["unique_classes"] == 2
    assert s["diversity"]["eligible"]["events_per_class"] == {"0": 8, "1": 8}
    assert s["diversity"]["eligible"]["examples_per_class"] == {"0": 4, "1": 4}

    candidates = rows(tmp_path / "A/candidates.jsonl")
    eids = []

    for candidate in candidates:
        segment = SegmentID(**candidate["segment"])
        fraction = candidate["geometry"]["roots"][0]["fraction"]
        eids.append(EventID(segment, fraction, "V", 0))

    expected = [e.key for e in events.rank_for_seed(eids, salt=SALT, limit=12)]
    assert [r["event_key"] for r in evs] == expected

    ranks = sorted(c["selection_rank"] for c in candidates if c["selection_rank"])
    assert ranks == list(range(1, 13))

    monkeypatch.setattr(cal.compact, "prepare", real)
    s, good = run(tmp_path / "B", {**args, "architecture": "B"})
    assert s["coverage_gate"] and [r["event_key"] for r in good] == expected

    assert all(
        a["full_event_id"] != b["full_event_id"] for a, b in zip(evs, good, strict=True)
    )

    assert s["diversity"]["selected"]["events_per_class"] == {
        str(label): sum(r["label"] == label for r in good) for label in (0, 1)
    }


def test_gate_edges(tmp_path, monkeypatch):
    """Coverage requires twelve selected events and at least eleven resolved ratios."""
    c = smoke_cases()["nonzero_residual"]
    args = inputs(c, labels=[c.label] * 12)

    real = cal.compact.prepare
    misses = 0

    def prepare(*args, **kwargs):
        """Refuse a countdown of preparations before resuming the real meter."""

        nonlocal misses
        if misses:
            misses -= 1
            raise NumericalUnresolved("one arithmetic miss")
        return real(*args, **kwargs)

    monkeypatch.setattr(cal.compact, "prepare", prepare)

    for n, gate in ((1, True), (2, False)):
        misses = n
        s, evs = run(tmp_path / str(n), args)
        assert s["coverage_gate"] is gate and s["eta_status"]["resolved"] == 12 - n
        assert len(evs) == 12 and s["matrix_status"]["unresolved"] == n

    s, _ = run(tmp_path / "short", inputs(c, labels=[c.label] * 11))
    assert not s["coverage_gate"] and s["eta_status"]["resolved"] == 11


def test_value_mismatch_is_not_numerical_missingness(tmp_path, monkeypatch):
    """Mismatched input arrays raise ValueError before the summary is written."""
    args = inputs(smoke_cases()["nonzero_residual"])

    real = cal.compact.prepare

    def substitute(x, *args, **kwargs):
        """Prepare a shifted input to trigger a physical-array identity mismatch."""
        return real(x + 1, *args, **kwargs)

    monkeypatch.setattr(cal.compact, "prepare", substitute)
    with pytest.raises(ValueError, match="arrays differ"):
        run(tmp_path / "mismatch", args)
    assert not (tmp_path / "mismatch/summary.json").exists()


def test_replay_canonical_hashes_and_tampering(tmp_path):
    """Replay detects altered signed blocks after their digests are updated."""
    args = inputs(smoke_cases()["nonzero_residual"])
    orig, fresh = tmp_path / "original", tmp_path / "replay"
    _s, (r,) = run(orig, args)
    run(fresh, args)

    for part in ("candidates.jsonl", "events.jsonl", "summary.json"):
        assert (orig / part).read_bytes() == (fresh / part).read_bytes()

    cal.verify_measurement(orig, fresh)

    with pytest.raises(FileExistsError):
        run(orig, args)

    archive = orig / r["compact"]["compact"]["path"]
    val = torch.load(archive, map_location="cpu", weights_only=True)
    val["delta_h"] = -val["delta_h"]
    torch.save(val, archive)

    side = orig / "archive-sha256.json"
    manifest = json.loads(side.read_bytes())
    manifest["files"][r["compact"]["compact"]["path"]] = hashlib.sha256(
        archive.read_bytes()
    ).hexdigest()

    side.write_bytes(cal.encode(manifest))
    with pytest.raises(ValueError, match="semantic"):
        cal.verify_measurement(orig, fresh)


def test_whole_window_rank_precedes_either_meter(tmp_path, monkeypatch):
    """One whole-window ranking precedes both meters without replacing refusals."""
    c = smoke_cases()["nonzero_residual"]
    args = inputs(c, labels=[0, 1] * 20, copies=64)

    states = args["states"]
    for step in range(74, 137):
        states[step] = (*states[73][:3], states[step][3])

    calls: list[str] = []
    rank, old, new = events.rank_for_seed, cal.bridge.measure_event, cal.compact.prepare

    def rank_once(ids, **kwargs):
        """Require all eligible IDs to be ranked before any meter runs."""
        assert not calls and len(ids) == 40
        calls.append("rank")
        return rank(ids, **kwargs)

    def old_refusal(*args, **kwargs):
        """Refuse alternating full-coordinate measurements after ranking."""

        assert calls[0] == "rank"
        calls.append("old")
        if calls.count("old") % 2:
            raise NumericalUnresolved("synthetic full-coordinate refusal after ranking")
        return old(*args, **kwargs)

    def new_meter(*args, **kwargs):
        """Record compact-meter calls and require ranking to have happened first."""
        assert calls[0] == "rank"
        calls.append("new")
        return new(*args, **kwargs)

    monkeypatch.setattr(events, "rank_for_seed", rank_once)
    monkeypatch.setattr(cal.bridge, "measure_event", old_refusal)
    monkeypatch.setattr(cal.compact, "prepare", new_meter)

    s, evs = run(tmp_path / "window", args)
    assert s["counts"] == {"scanned": 2560, "eligible": 40, "selected": 12}
    assert s["scan_status"] == {"eligible": 40, "no_event": 2520}

    assert calls.count("new") == calls.count("old") == len(evs) == 12
    assert s["contingency"] == dict(both=6, neither=0, full_only=0, compact_only=6)

    assert len(rows(tmp_path / "window/candidates.jsonl")) == 2560


def test_signed_disagreement_retained_even_if_eta_agrees(tmp_path, monkeypatch):
    """A sign reversal changes the Hessian jump and preserves its norm ratio."""
    c = smoke_cases()["nonzero_residual"]
    real = cal.meter.measure

    def inverted(point):
        """Reverse only the measured Hessian jump, leaving its norm unchanged."""
        observed = real(point)
        observed["matrices"]["delta_h"] = -observed["matrices"]["delta_h"]
        return observed

    monkeypatch.setattr(cal.meter, "measure", inverted)
    s, (r,) = run(tmp_path / "changed", inputs(c))
    assert r["agreement"]["eta"]["status"] == "agree"
    assert r["agreement"]["signed"]["delta_h"]["status"] == "mismatch"
    assert s["overlap_disagreements"] == [r["full_event_id"]]


def cancellation_probability(case, switch):
    """Derive the exact uniform class probability at the cancellation switch."""
    assert case.x.tolist() == [0] and torch.equal(case.u0, case.u1)
    assert case.u0.shape == (1, 2) and torch.equal(case.head0, case.head1)
    hidden = Fraction(float(case.u0[0, -1]))
    preactivation = []

    pairs = zip(case.v0.tolist(), case.v1.tolist(), strict=True)
    for before, after in pairs:
        left, right = list(map(Fraction, before)), list(map(Fraction, after))
        value = (left[0] + right[0]) / 2 * hidden + (left[-1] + right[-1]) / 2
        preactivation.append(value)

    assert preactivation[switch] == 0
    features = [max(Fraction(0), value) for value in preactivation]
    logits = []

    for row in case.head0.tolist():
        exact = list(map(Fraction, row))
        terms = (w * h for w, h in zip(exact[:-1], features, strict=True))
        logits.append(sum(terms, exact[-1]))

    assert len(set(logits)) == 1
    return Fraction(1, len(logits))


def cancellation_jumps(case, order):
    """Derive exact active-minus-inactive jumps in canonical parameter order."""
    j = order.index(0)
    weights = [Fraction(float(v)) for v in case.v0[:, 0]]
    probability = cancellation_probability(case, j)
    curvature = probability * (1 - probability)

    branches = []

    for on in (True, False):
        mask = [int(on or i != j) for i in range(len(order))]
        derivative = sum(w * active for w, active in zip(weights, mask, strict=True))
        g = [derivative * curvature * active for active in mask for _ in range(2)]

        h = [v + probability * mask[i // 2] * (i % 2 == 0) for i, v in enumerate(g)]
        branches.append((h, g))

    jumps = []

    for component in (0, 1):
        plus, minus = branches[0][component], branches[1][component]
        jump = [float(a - b) for a, b in zip(plus, minus, strict=True)]

        columns = [2 * order.index(k) + i for k in range(3) for i in (0, 1)]
        jumps.append(case.x.new_tensor([[jump[i] for i in columns]]))
    return jumps


def test_paired_input_shapes_empty_labels_and_endpoint_identity():
    """Empty paired labels retain empty probe axes and alternating endpoint objects."""
    case = smoke_cases()["nonzero_residual"]
    args = inputs(case, labels=[], copies=2)

    data, states = args["data"], args["states"]
    assert data.probe_x.shape == (0, case.x.numel())
    assert data.probe_y.shape == (0,) and data.probe_ids == ()

    assert list(states) == [72, 73, 74]
    assert states[72][0] is states[74][0] is case.u0
    assert states[73][1] is case.v1
    assert states[72][3] != states[74][3]


def test_one_switch_with_two_active_neurons(tmp_path):
    """Two active first-layer units preserve signed agreement across both meters."""
    case = smoke_cases()["nonzero_residual"]
    u0 = torch.cat((case.u0, case.u0), dim=0)
    u1 = torch.cat((case.u1, case.u1), dim=0)

    v0 = torch.cat((case.v0[:, :1], case.v0[:, :1] * 0, case.v0[:, -1:]), dim=1)
    v1 = torch.cat((case.v1[:, :1], case.v1[:, :1] * 0, case.v1[:, -1:]), dim=1)
    case = replace(case, u0=u0, u1=u1, v0=v0, v1=v1)

    _, (row,) = run(tmp_path / "two-active", inputs(case))
    assert row["k"] == 2
    assert row["full"]["t1_status"] == row["full"]["t2_status"] == "pass"
    assert row["agreement"]["eta"]["status"] == "agree"
    assert all(v["status"] == "agree" for v in row["agreement"]["signed"].values())
