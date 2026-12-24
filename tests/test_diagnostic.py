"""Repeat measurements from saved weights or train from the input images."""

import json
import os
import shutil
import subprocess
import sys

# isort: split
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from relu_jump.archive import bundles


def test_original_serialization_keeps_forward_audit_value():
    """Serialization renames audit fields without mutating the recorded diagnostics."""
    diagnostics = dict(
        method="exact-root/physical-offset-AD", forward_audited=False, x=3
    )

    row = {"diagnostics": diagnostics}
    expected: dict[str, Any] = dict(method="exact-root/physical-offset-AD/R3-v1")
    expected.update(strict_b1_forward_audited=False, x=3)

    assert bundles.recorded_event(row)["diagnostics"] == expected
    assert row["diagnostics"]["forward_audited"] is False
    row["diagnostics"]["method"] = "different"
    with pytest.raises(ValueError):
        bundles.recorded_event(row)


def test_verify_every_recording_without_torch():
    """All recorded archives verify in an interpreter without site packages."""
    command = [sys.executable, "-B", "-S", "-m", "relu_jump", "diagnostic", "verify"]
    result = subprocess.run(command, cwd=bundles.ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    summary = json.loads(result.stdout)
    assert summary == {"runs": 20, "files": 1525, "checkpoints": 1300, "blocks": 45}


def test_corruption_rejected_before_unpack(tmp_path, monkeypatch):
    """Invalid archive bytes or a missing index prevent output directory creation."""
    _, manifests = bundles.records()
    run = "digits-101"
    target = tmp_path / "runs"
    target.mkdir()

    archive = run + ".tar.xz"

    for name in ("SHA256SUMS", archive):
        shutil.copyfile(bundles.EVIDENCE / "runs" / name, target / name)
    monkeypatch.setattr(bundles, "EVIDENCE", tmp_path)
    with (target / archive).open("ab") as file:
        file.write(b"tamper")

    out = tmp_path / "unpacked"
    with pytest.raises(ValueError, match="archive SHA-256"):
        bundles.unpack(run, manifests[run], out)
    assert not out.exists()
    (target / "SHA256SUMS").write_bytes(b"")

    with pytest.raises(ValueError, match="archive index"):
        bundles.unpack(run, manifests[run], out)
    assert not out.exists()


def test_manifest_pins_the_tensor_bytes_not_only_the_container():
    """Endpoint byte hashes are enforced independently of the archive checksum."""
    _, manifests = bundles.records()
    doc = manifests["digits-101"]
    doc["files"]["endpoints/300.pt"] = "0" * 64

    with pytest.raises(ValueError, match="endpoints/300.pt"):
        bundles.unpack("digits-101", doc)


def test_replay_does_not_train_or_read_datasets(tmp_path, monkeypatch):
    """Saved checkpoints replay without dataset access or training callbacks."""
    from relu_jump.experiments import diagnostic, training

    def no_training(*args, **kwargs):
        """Fail immediately if replay attempts training or dataset loading."""
        pytest.fail("replay must not use a trainer or the training data")

    monkeypatch.setattr(training, "train_window", no_training)
    monkeypatch.setattr(training, "load_dataset", no_training)
    config, runs = bundles.records()
    tag = "digits-101"
    result = diagnostic._run((tag, runs[tag], config, None, tmp_path))

    counts = dict(scanned=2048, eligible=52, selected=12, measured=9)
    assert result["counts"] == counts
    assert result["files"] == 15 and result["checkpoints"] == 65
    assert len(list((tmp_path / tag / "blocks").glob("*.pt"))) == 9


def _command(*args, cwd=bundles.ROOT):
    """Capture a command's text output from the selected source checkout."""
    return subprocess.run(list(map(str, args)), cwd=cwd, text=True, capture_output=True)


def test_make_recording_selection_and_new_directory(tmp_path):
    """Recording targets honor run selection and reject invalid output options."""
    result = _command(
        "make", "-s", "verify-recordings", "RUN=digits-101", f"PYTHON={sys.executable}"
    )
    assert result.returncode == 0, result.stderr

    expected = dict(runs=1, files=83, checkpoints=65, blocks=9)
    assert json.loads(result.stdout) == expected

    command = ("make", "-s", "replay-recordings", f"OUT={tmp_path / 'unused'}")
    for extra in ("RUN=../digits-101", "JOBS=0", "OUT=", f"OUT={tmp_path}"):
        result = _command(*command, f"PYTHON={sys.executable}", extra)
        assert result.returncode != 0 and not list(tmp_path.iterdir())


def _retrain_source(tmp_path):
    """Stage training sources and configuration without recorded tensor archives."""
    src = bundles.ROOT
    ignored = shutil.ignore_patterns("__pycache__")
    shutil.copytree(src / "src", tmp_path / "src", ignore=ignored)

    names: tuple[str, ...] = ("pyproject.toml", "Makefile", "data/digits-split.json")
    names += ("data/protocol-inputs.json", "data/evidence/diagnostic/confirm.toml")
    names += ("data/evidence/diagnostic/manifests.json",)

    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, tmp_path / name)


@pytest.mark.skipif(
    not os.getenv("RELU_TRAIN_INPUTS"), reason="opt in with RELU_TRAIN_INPUTS"
)
def test_retrain_without_any_recorded_measurements(tmp_path):
    """Dataset-only retraining produces a selected-event archive with a valid hash."""

    _retrain_source(tmp_path)
    inputs = Path(os.environ["RELU_TRAIN_INPUTS"]).resolve()
    command = ("make", "-s", "retrain-recordings", "RUN=digits-101")

    options = (f"PYTHON={sys.executable}", f"INPUTS={inputs}", "OUT=output with spaces")
    result = _command(*command, *options, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    output = tmp_path / "output with spaces"
    summary = json.loads((output / "summary.json").read_bytes())
    (run,) = summary["runs"]
    assert summary["action"] == "retrain" and run["files"] == 83

    assert run["counts"]["selected"] == 12
    assert run["archive_sha256"] == bundles.sha(
        (output / "digits-101.tar.xz").read_bytes()
    )


def test_training_recording_uses_only_dataset_and_callback(tmp_path, monkeypatch):
    """Dataset loading and state callbacks suffice to save a training recording."""
    import torch

    from relu_jump.archive import checkpoints
    from relu_jump.experiments import diagnostic

    def no_archive(*args, **kwargs):
        """Fail if fresh training attempts to unpack a recorded archive."""
        pytest.fail("training must not read recorded artifacts")

    monkeypatch.setattr(bundles, "unpack", no_archive)
    x = torch.zeros((1, 1), dtype=torch.float64)
    data = SimpleNamespace(
        train_x=x, probe_x=x, probe_y=torch.tensor([0]), probe_ids=(7,)
    )

    cfg: dict[str, Any] = {"training": {"batch_size": 1, "epochs": 1}}
    cfg["selection"] = {"after_complete_epochs": 0, "consecutive_updates": 1}

    cfg["cohorts"] = {"tiny": {"widths": [1, 1, 1, 1]}}
    ident = dict(binding_id="test", cohort="tiny", seed=7)
    weights = tuple(torch.zeros((1, 2), dtype=torch.float64) for _ in range(3))
    calls = []

    def load_dataset(*args):
        """Record dataset-loader arguments and return the synthetic probe data."""
        calls.append(args)
        return data

    def train_window(actual, **kwargs):
        """Emit two checkpoint callbacks and a matching one-update training report."""
        assert actual is data and kwargs["seed"] == 7
        for step in (0, 1):
            kwargs["on_state"](step, *weights, {"step": step})

        report = dict(epochs_completed=1, first_step=0, last_step=1)
        report.update(states_emitted=2, final_step=1, steps_per_epoch=1)
        return report

    trainer = SimpleNamespace(load_dataset=load_dataset, train_window=train_window)
    folder = tmp_path / "recording"
    result = diagnostic._training_recording(
        folder, "tiny", tmp_path, cfg, ident, trainer
    )

    actual, layout, saved = result
    assert actual is data and saved == 2

    assert calls == [("tiny", tmp_path, bundles.ROOT)]
    assert list(layout["endpoints"]) == ["0", "1"]
    probe = checkpoints.load(folder / "probe.pt")
    assert list(probe) == ["identity", "ids", "x", "y"]
    assert probe["identity"] == ident and torch.equal(probe["x"], x)

    endpoint = checkpoints.load(folder / "endpoints/1.pt")
    assert list(endpoint) == ["identity", "step", "U", "V", "A", "replay_state"]
    assert endpoint["step"] == 1 and endpoint["replay_state"] == {"step": 1}


def test_diagnostic_reports_first_sorted_difference():
    """Reproduction errors count differences and name the first sorted path."""
    from relu_jump.experiments import diagnostic

    diagnostic._compare_files("tiny", {"a": "same"}, {"a": "same"})
    with pytest.raises(
        ValueError, match="tiny: reproduction differs in 2 files, starting with a"
    ):
        diagnostic._compare_files("tiny", {"z": "changed"}, {"a": "missing"})


def test_changed_checkpoint_index_is_rejected_before_use(tmp_path, monkeypatch):
    """A missing run in the manifest index is rejected before checkpoint use."""
    name = "manifests.json"
    index = json.loads((bundles.EVIDENCE / name).read_bytes())
    del index["digits-105"]
    (tmp_path / name).write_bytes(bundles.encode(index))

    monkeypatch.setattr(bundles, "EVIDENCE", tmp_path)
    with pytest.raises(ValueError, match="seed manifest index"):
        bundles.records()
