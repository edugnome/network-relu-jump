"""Synthetic controls for signed measurements and label-zero cancellation."""

import hashlib
import json
import struct
import tomllib
from pathlib import Path

import pytest
import torch

from relu_jump.archive.identity import encode
from relu_jump.diagnostics.cases import smoke_cases
from relu_jump.events import detection as events
from relu_jump.events.schema import EventID, SegmentID
from relu_jump.experiments import measurement

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    """Decode a JSON-lines journal while retaining its stored row order."""
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sample():
    """Build a two-example window containing an eligible and a boundary segment."""
    cfg = tomllib.loads((ROOT / "tests/fixtures/confirm.toml").read_text())
    cfg["selection"].update(consecutive_updates=2, first_test_examples=2)
    cohort = dict(event_dataset="synthetic", event_split="test", widths=[1, 1, 1, 10])
    cfg["cohorts"]["synthetic"] = cohort

    c = smoke_cases()["ce_predictor_refusal"]
    end = c.v1.clone()
    end[0, -1] = -1  # root at the segment endpoint

    states = {
        step: (c.u0.clone(), v.clone(), c.head0.clone(), f"{step:064x}")
        for step, v in enumerate((c.v0, c.v1, end), start=37)
    }

    fields = ("source", "protocol", "config", "dataset", "lock")
    provenance = {k + "_sha256": "e" * 64 for k in fields}

    provenance.update(
        python_version="synthetic-test", torch_version=str(torch.__version__)
    )
    provenance["namespace"] = "synthetic-measurement-control"

    args = dict(name="synthetic", seed=781, config=cfg, states=states)
    panel = dict(probe_x=torch.stack([c.x, -c.x]), probe_y=torch.tensor([0, 1]))
    return dict(**args, **panel, probe_ids=(17, 9), provenance=provenance)


def test_legitimate_partial_reference_signed_coordinates_and_replay(tmp_path):
    """Predictor refusal retains signed reference blocks and supports exact replay."""
    kw = sample()
    out = tmp_path / "measurement"
    summary = measurement.measure_seed(**kw, out=out)
    assert summary == json.loads((out / "summary.json").read_text())

    assert summary["counts"]["scanned"] == 4
    assert summary["counts"]["eligible"] == summary["counts"]["selected"] == 2

    cand = rows(out / "candidates.jsonl")
    assert [r["segment"]["example"] for r in cand] == [17, 9, 17, 9]
    assert all("coordinates" not in r["geometry"] for r in cand)

    excluded = cand[-1]["geometry"]
    assert excluded["status"] == "boundary" and excluded["branches"] is None
    assert excluded["roots"][0]["exact_time"] == {"rational": "1"}

    selected = rows(out / "events.jsonl")
    assert [r["selection_rank"] for r in selected] == [1, 2]
    ref = next(r for r in selected if r["label"] == 0)
    assert ref["stage"] == "prediction" and "alpha" in ref["reason"]

    m = ref["metrics"]
    assert m["t1_status"] == m["t2_status"] == "unresolved"
    assert m["eta_status"] == "resolved" and m["eta_f"] > 0
    assert m["eta"]["radius"] > 0 and m["alpha"] is None

    block = ref["blocks"]
    path = out / block["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == block["file_sha256"]
    b = torch.load(path, weights_only=True)

    sides = {"h_active", "h_inactive", "g_active", "g_inactive"}
    predictions = {"predicted_alpha", "predicted_residual"}
    predictions.update({"predicted_h_bw", "predicted_g_bw"})
    assert set(b) == sides | predictions | {"delta_h", "delta_g", "residual"}
    assert all(v is None for k, v in b.items() if k.startswith("predicted_"))

    assert torch.equal(b["delta_h"], b["h_active"] - b["h_inactive"])
    assert torch.equal(b["delta_g"], b["g_active"] - b["g_inactive"])
    assert torch.equal(b["residual"], b["delta_h"] - b["delta_g"])

    ratio = (b["residual"].norm() / b["delta_h"].norm()).item()
    assert m["eta_f"] == pytest.approx(ratio, abs=0, rel=1e-14)
    assert not any(
        '"eta' in line for line in (out / "law.jsonl").read_text().splitlines()
    )

    dst = tmp_path / "replay"
    attestation = measurement.replay_seed(original=out, out=dst, **kw)
    assert attestation["verified"] and attestation["counts"] == summary["counts"]
    assert attestation == json.loads((dst / "verification.json").read_text())

    with pytest.raises(FileExistsError):
        measurement.measure_seed(out=out, **kw)


def test_complete_window_scan_before_ranking_before_measurement(tmp_path, monkeypatch):
    """Every segment is scanned before one ranking pass and selected measurements."""
    kw = sample()
    kw["config"]["selection"].update(consecutive_updates=64, first_test_examples=32)
    kw["states"] = {i: kw["states"][37 if i == 37 else 38] for i in range(37, 102)}

    kw["probe_ids"] = tuple(range(2000, 2032))
    kw["probe_x"] = kw["probe_x"][:1].repeat(32, 1)
    kw["probe_y"] = torch.arange(32) % 2

    calls = []

    observed = [(events, "scan_segment", "scan"), (events, "rank_for_seed", "rank")]
    observed += [
        (measurement.bridge, "measure_event", "measure"),
        (measurement.metrics, "event_metrics", "metrics"),
    ]

    for mod, func, tag in observed:
        old = getattr(mod, func)

        def wrapped(*args, _f=old, _tag=tag, **kwargs):
            """Record the stage before invoking its original implementation."""
            calls.append(_tag)
            return _f(*args, **kwargs)

        monkeypatch.setattr(mod, func, wrapped)

    out = tmp_path / "all"
    measurement.measure_seed(out=out, **kw)
    assert calls == ["scan"] * 2048 + ["rank"] + ["measure", "metrics"] * 12
    can = rows(out / "candidates.jsonl")
    assert len(can) == 2048

    ids = [
        EventID(SegmentID("synthetic", "test", 781, i, 37, 38), 0.5, "V", 0)
        for i in kw["probe_ids"]
    ]

    selected = events.rank_for_seed(
        ids, salt=kw["config"]["selection"]["hash_salt"], limit=12
    )

    assert [r["event_key"] for r in rows(out / "events.jsonl")] == [
        e.key for e in selected
    ]


_INPUTS = ("unselected_label", "head", "permutation", "scope")
_FILES = ("candidate", "missing_event", "metrics", "signed", "signed_reindexed")


def _change_input(kw, event, changed):
    """Alter one bound input, including data outside the selected event."""
    if changed == "unselected_label":
        sample_id = event["record"]["event_id"]["segment"]["example"]
        other = 1 - kw["probe_ids"].index(sample_id)
        kw["probe_y"][other] += 1

    elif changed == "head":
        kw["states"][39][2][:, -1] += 1
    elif changed == "scope":
        kw["provenance"]["namespace"] += "/changed"

    elif changed == "permutation":
        kw["probe_ids"] = kw["probe_ids"][::-1]
        kw["probe_x"] = kw["probe_x"].flip(0)
        kw["probe_y"] = kw["probe_y"].flip(0)


def _change_tensor(out, event, reindex):
    """Change an inactive Hessian entry and optionally reissue tensor digests."""
    block = event["blocks"]
    path = out / block["path"]
    blocks = torch.load(path, weights_only=True)
    blocks["h_inactive"][0, 0] += 1

    if reindex:
        values = blocks["h_inactive"].flatten().tolist()
        raw = struct.pack(f"<{len(values)}d", *values)
        fields = block["fields"]
        fields["h_inactive"]["sha256"] = hashlib.sha256(raw).hexdigest()

        description = encode([[k, fields[k]] for k in blocks])
        block["content_sha256"] = hashlib.sha256(description).hexdigest()

    torch.save(blocks, path)
    block["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "events.jsonl").write_bytes(encode(event))


def _change_file(out, event, changed):
    """Corrupt a candidate journal, selected event, metric or signed block."""
    if changed == "candidate":
        path = out / "candidates.jsonl"
        path.write_bytes(b"".join(path.read_bytes().splitlines(True)[:-1]))

    elif changed == "missing_event":
        (out / "events.jsonl").write_bytes(b"")
    elif changed == "metrics":
        event["metrics"]["t1_status"] = "fail"
        (out / "events.jsonl").write_bytes(encode(event))

    else:
        _change_tensor(out, event, changed == "signed_reindexed")


@pytest.mark.parametrize("changed", _INPUTS + _FILES)
def test_replay_rejects_changed_primary_values_even_if_rehashed(tmp_path, changed):
    """Replay rejects altered inputs and outputs even after digests are reissued."""
    kw = sample()
    kw["config"]["selection"]["max_per_seed"] = 1
    out = tmp_path / "original"

    measurement.measure_seed(**kw, out=out)
    event = rows(out / "events.jsonl")[0]

    if changed in _INPUTS:
        _change_input(kw, event, changed)
    else:
        _change_file(out, event, changed)

    dst = tmp_path / "trial"
    with pytest.raises(ValueError, match="(?i)replay|digest|mismatch"):
        measurement.replay_seed(original=out, out=dst, **kw)
    assert not (dst / "verification.json").exists()


def test_archive_container_encoding_is_not_the_physical_identity(tmp_path):
    """Re-encoding preserves the identity of the signed tensor values."""
    kw = sample()
    out = tmp_path / "original"
    measurement.measure_seed(out=out, **kw)
    events_path = out / "events.jsonl"

    records = rows(events_path)
    block = records[0]["blocks"]
    path = out / block["path"]
    fields = torch.load(path, weights_only=True)

    torch.save(dict(reversed(fields.items())), path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha != block["file_sha256"]
    block["file_sha256"] = sha
    events_path.write_bytes(b"".join(map(encode, records)))

    receipt = measurement.replay_seed(original=out, out=tmp_path / "replay", **kw)
    assert receipt["verified"]
    assert receipt["original"]["events.jsonl"] != receipt["recomputed"]["events.jsonl"]


BOUNDARIES = [
    ("admissible_zero_residual", "undefined", "complete"),
    ("backward_cancellation", "unresolved", "measure_event"),
]

ROOTS = [
    ("irrational_changing_head", "resolved", "complete"),
    ("two_internal_roots", None, None),
]


@pytest.mark.parametrize("case,eta,stage", [*BOUNDARIES, *ROOTS])
def test_boundaries_zero_and_unmeasurable_are_not_censored(tmp_path, case, eta, stage):
    """Zero and unresolved effects remain selected; multiple roots stay excluded."""
    kw = sample()
    c = smoke_cases()[case]
    widths = [c.x.numel(), c.u0.shape[0], c.v0.shape[0], c.head0.shape[0]]

    kw["config"]["selection"].update(consecutive_updates=1, first_test_examples=1)
    kw["config"]["cohorts"]["synthetic"]["widths"] = widths
    kw.update(probe_ids=(17,), probe_x=c.x[None, :], probe_y=torch.tensor([c.label]))

    kw["states"] = {
        37: (c.u0, c.v0, c.head0, "a" * 64),
        38: (c.u1, c.v1, c.head1, "b" * 64),
    }

    out = tmp_path / "original"
    summary = measurement.measure_seed(out=out, **kw)

    selected = rows(out / "events.jsonl")
    assert summary["counts"]["scanned"] == 1

    if eta is None:
        assert not selected and not list((out / "blocks").iterdir())
        assert summary["counts"]["eligible"] == summary["counts"]["selected"] == 0

        geometry = rows(out / "candidates.jsonl")[0]["geometry"]
        assert geometry["status"] == "multiple_roots" and len(geometry["roots"]) == 2

    else:
        (r,) = selected
        assert r["metrics"]["eta_status"] == eta and r["stage"] == stage

        if stage == "measure_event":
            assert r["blocks"] is None and r["metrics"]["eta_f"] is None
            assert summary["counts"]["measured"] == 0 and r["reason"]

        else:
            assert summary["counts"]["measured"] == 1
            b = torch.load(out / r["blocks"]["path"], weights_only=True)
            assert all(isinstance(v, torch.Tensor) for v in b.values())

            if eta == "undefined":
                assert r["metrics"]["eta_f"] is None and not torch.count_nonzero(
                    b["delta_h"]
                )

            else:
                assert "radical" in r["record"]["exact_time"]
                assert r["metrics"]["t1_status"] == r["metrics"]["t2_status"] == "pass"

    attestation = measurement.replay_seed(original=out, out=tmp_path / "replay", **kw)
    assert (
        attestation["verified"]
        and attestation["signed_archives_checked"] == summary["counts"]["measured"]
    )
