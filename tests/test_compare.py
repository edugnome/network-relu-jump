"""Check the fixed article sample across changes of floating-point arithmetic."""

import json
import math
import os
import subprocess
import sys

# isort: split
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from relu_jump.archive import windows
from relu_jump.events.schema import EventID, SegmentID
from relu_jump.experiments import compare, matching
from relu_jump.experiments import reproduce as rep

ROOT = Path(__file__).resolve().parents[1]
RUN = "A-digits-11001"


def test_discrete_identity_and_exact_fingerprint():
    """One ULP changes the recorded fingerprint and preserves the event location."""
    seg = SegmentID("digits", "test", 11001, 915, 325, 326)
    event = EventID(seg, 0.5, "V", 1)
    shifted = replace(event, fraction=math.nextafter(0.5, 1))

    assert event.key != shifted.key
    assert event.location("A") == shifted.location("A")
    assert event.location("B") != event.location("A")
    assert event.location("A") != replace(event, neuron=0).location("A")


@pytest.mark.parametrize(
    "name", ["A-digits-11001", "B-fashion_mnist-12001", "C-kmnist-13001"]
)
def test_recorded_trajectory(name):
    """All 65 augmented parameter states match S1, including the shortcut for C."""

    run = next(r for r in rep.csv_rows(rep.DATA, "runs.csv") if rep.run_name(r) == name)
    states, x, labels = windows.load(run, rep.PANELS)

    assert list(map(rep.state_hash, states)) == rep.WINDOWS[name]["states"]

    assert len(x) == len(labels) == 40
    assert list(labels.values()) == [i for i in range(10) for _ in range(4)]
    assert all(t.shape == (64,) and t.dtype == torch.float64 for t in x.values())
    assert all((state[3] is not None) == name.startswith("C-") for state in states)


def test_archive_checked_before_decoding(tmp_path):
    """A different zip file is rejected at the byte check."""
    path = tmp_path / "trajectories.zip"
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="trajectory archive"):
        windows.read(path, RUN, "digits")


def test_strict_training_rejects_one_bit_of_weight_drift():
    """The strict training route still compares every state bit for bit."""
    r = next(r for r in rep.csv_rows(rep.DATA, "runs.csv") if rep.run_name(r) == RUN)
    states, _, _ = windows.load(r, rep.PANELS)
    rep._check_window_state(r, states[0], 0, 300)

    u = states[0][0]
    u[0, 0] = math.nextafter(u[0, 0].item(), math.inf)
    with pytest.raises(ValueError, match="weights differ at step 300"):
        rep._check_window_state(r, states[0], 0, 300)


def command(out, *args):
    """Run the numerical comparison from the source checkout."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    cmd = [sys.executable, "-B", "-m", "relu_jump", "compare", "--output", str(out)]
    return subprocess.run([*cmd, *args], env=env, capture_output=True, text=True)


def test_offline_comparison(tmp_path):
    """Saved states reproduce the article sample without access to input images."""
    out = tmp_path / "new results"
    proc = command(out, "--weights", "--run", RUN)
    assert proc.returncode == 0, proc.stderr

    row = json.loads((out / f"{RUN}.json").read_text())
    assert row["matched"] == 76 and row["max_root_error"] == 0
    assert len(row["events"]) == len({e["id"] for e in row["events"]}) == 12
    assert row["ok"] and row["source"] == "weights"

    ranks = [e["selection_rank"] for e in row["events"]]
    assert ranks == list(range(1, 13))
    assert not (out / "tables.txt").exists()
    assert command(out, "--weights", "--run", RUN).returncode != 0


@pytest.mark.parametrize(
    "args", [("--run", "A-digits-101"), ("--run", RUN, "--run", RUN), ("--jobs", "0")]
)
def test_bad_request_creates_no_output(tmp_path, args):
    """The comparison covers distinct main-series runs and requires a worker."""
    out = tmp_path / "comparison"

    assert command(out, "--weights", *args).returncode != 0
    assert not out.exists()


def crossing(t, reverse=False, extra_active=False):
    """Construct an isolated V switch at t with a second, fixed gate."""
    x = torch.zeros(1, dtype=torch.float64)
    u = x.new_tensor([[0, 1]])
    v = x.new_tensor([[0, -t], [0, 1 if extra_active else -1]])

    w = v.clone()
    w[0, 1] = 1 - t

    left, right = (w, v) if reverse else (v, w)
    scan = rep.events.scan_segment(x, u, left, u, right)
    run = dict(seed=11001)

    h = "0" * 64
    prov = rep.Provenance(h, h, h, h, h, h, h, "3.12", "2.12")
    return rep._event_record(scan, "digits", run, 915, 325, prov)


def test_match_uses_fresh_root_at_the_original_location():
    """A nearby root is measured at its fresh coordinate and keeps its old rank."""
    a = crossing(0.5)
    b = crossing(math.nextafter(0.5, 1))
    report: dict = {}
    result = matching.match("A", [a], [b], report)

    assert result[a.event_id.location("A")] is b
    assert report["exact_roots"] == 0 and not report["shifted"]
    assert report["max_root_error"] == math.ulp(0.5)
    with pytest.raises(ValueError, match="ambiguous crossing"):
        matching.match("A", [a], [a, b], {})


@pytest.mark.parametrize("issue", ["missing", "extra", "shifted", "mask", "direction"])
def test_geometry_changes_stop_measurement(tmp_path, monkeypatch, issue):
    """A discrepant candidate prevents substitution or partial tabulation."""
    r = next(r for r in rep.csv_rows(rep.DATA, "runs.csv") if rep.run_name(r) == RUN)
    original = crossing(0.5)
    observed = crossing(0.5, issue == "direction", issue == "mask")

    if issue == "shifted":
        observed = crossing(0.5 + 2 * matching.ROOT_ATOL)

    reference = {} if issue == "extra" else {original.event_id: original}
    fresh = {} if issue == "missing" else {observed.event_id: observed}
    states, _, _ = windows.load(r, rep.PANELS)
    counts = rep.WINDOWS[RUN]["scan"]

    monkeypatch.setattr(matching, "_trained", lambda *a: states)
    monkeypatch.setattr(matching, "_reference", lambda *a: (reference, [original], []))
    monkeypatch.setattr(rep, "scan_window", lambda *a: (fresh, counts))
    report = compare._run((r, tmp_path, tmp_path))

    assert not report["ok"] and report["events"] == []
    field = "changed_masks" if issue in {"direction", "mask"} else issue
    assert report[field] and field in report["error"]
    with pytest.raises(ValueError, match="Numerical comparison failed"):
        compare._finish([report], tmp_path, "")

    assert json.loads((tmp_path / "summary.json").read_bytes())["failed"] == [RUN]
    assert not (tmp_path / "tables.txt").exists()


def test_numerical_comparison_detects_scalar_drift():
    """The response check detects a scalar error at a matched crossing."""
    row = next(r for r in rep.SELECTED if rep.run_name(r) == RUN)
    event = dict(rep.CONTROLS[row["event_key"]], f=float(row["f"]))
    compare._check_values(event, row)

    event["R"] += 2 * compare.VALUE_ATOL
    with pytest.raises(ValueError, match="R: absolute error"):
        compare._check_values(event, row)


@pytest.mark.skipif(
    not os.getenv("RELU_TRAIN_INPUTS"), reason="original digits required"
)
def test_retraining_with_different_cpu_kernels(tmp_path):
    """The rebuilt digits trajectory matches the same twelve discrete crossings."""

    env = dict(os.environ, ATEN_CPU_CAPABILITY="avx2")
    args = ["make", "compare", f"PYTHON={sys.executable}", f"RUN={RUN}"]
    out = tmp_path / "retrained"
    args.extend([f"OUT={out}", f"INPUTS={env['RELU_TRAIN_INPUTS']}"])

    subprocess.run(args, cwd=ROOT, env=env, check=True)
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["ok"] and summary["source"] == "training"
    assert summary["matched"] == 76 and summary["selected"] == 12
    assert summary["max_root_error"] <= matching.ROOT_ATOL
