"""Reject unauthenticated observations and incomplete numerical checks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from relu_jump.archive import bundles
from relu_jump.archive.files import file_sha
from relu_jump.diagnostics import block_geometry


def _digits(root):
    """Stage an authenticated digits recording and its completion receipt."""
    _, manifests = bundles.records()
    run = root / "results/official/digits-101"
    run.parent.mkdir(parents=True)
    bundles.unpack("digits-101", manifests["digits-101"], run)

    binding = root / "binding/accepted-v1"
    slot = binding / "attempts/digits/101"
    slot.mkdir(parents=True)
    study = {"slots": {"digits": [101]}}
    (binding / "binding.json").write_text(json.dumps({"study": study}))

    receipt = {"manifest_sha256": file_sha(run / "manifest.json")}
    (slot / "completed.json").write_text(json.dumps(receipt))
    return run / "measurement"


def test_changed_label_rejected_before_loading_blocks(tmp_path, monkeypatch):
    """A changed journal label is rejected before any tensor is deserialized."""
    folder = _digits(tmp_path)
    out = tmp_path / "original"
    block_geometry.main(tmp_path, out)

    rows = json.loads((out / "events.json").read_bytes())
    assert rows and rows[0]["p_true"] == pytest.approx(0.983691744270175)

    journal = folder / "events.jsonl"
    raw = journal.read_bytes()
    event = next(e for e in map(json.loads, raw.splitlines()) if e["blocks"])
    label = event["label"]
    assert event["event_key"] == rows[0]["key"]

    token = f'"label":{label}'.encode()
    changed = f'"label":{(label + 1) % 10}'.encode()
    edited = raw.replace(token, changed, 1)
    assert sum(a != b for a, b in zip(raw, edited, strict=True)) == 1

    updated = next(e for e in map(json.loads, edited.splitlines()) if e["blocks"])
    assert updated == dict(event, label=(label + 1) % 10)
    journal.write_bytes(edited)

    def unexpected(*args, **kwargs):
        """Fail if a matrix is loaded before journal authentication."""
        pytest.fail("loaded a matrix before checking the journal")

    monkeypatch.setattr(torch, "load", unexpected)
    target = tmp_path / "altered"
    with pytest.raises(ValueError, match="events.jsonl"):
        block_geometry.main(tmp_path, target)
    assert not (target / "summary.json").exists()


PROGRAMS = {"archive.paired_audit": 2, "archive.spectrum": 2}
DIAGNOSTICS = {"accuracy": 4, "active_slice": 2, "compare_diagnostics": 3}
DIAGNOSTICS.update(coverage_bound=2, dense_blocks=2, inputs_and_precision=2)
DIAGNOSTICS.update(shift_sensitivity=2, skip_identity=1, small_error=1, zero_skip=2)

DIAGNOSTICS.update(multiprecision=3, projected_ad=2, summarize_precision=1)
DIAGNOSTICS.update(summarize_budget=2)
PROGRAMS.update({"diagnostics." + name: n for name, n in DIAGNOSTICS.items()})


@pytest.mark.parametrize("module,arity", PROGRAMS.items())
@pytest.mark.parametrize("option", [True, False])
def test_optimized_checks_stop_before_file_access(tmp_path, module, arity, option):
    """Optimized interpreters are rejected before input access or output creation."""
    output = tmp_path / "new"
    inputs = [str(tmp_path / "absent")] * (arity - 1)

    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)

    cmd = [sys.executable, "-B"]
    if option:
        cmd.append("-O")
    else:
        env["PYTHONOPTIMIZE"] = "1"

    cmd.extend(["-m", "relu_jump." + module])
    if module == "diagnostics.projected_ad":
        cmd.extend(["--run", *inputs, "--out", str(output)])
    else:
        cmd.extend([*inputs, str(output)])

    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=True)

    assert result.returncode != 0
    assert "-O" in result.stderr and "FileNotFoundError" not in result.stderr
    assert not output.exists()
