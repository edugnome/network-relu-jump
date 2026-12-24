"""CPU settings and isolated inputs for measurement tests."""

import json
import os
import shutil
from pathlib import Path

import pytest
import torch


@pytest.fixture(autouse=True)
def source_checkout(monkeypatch):
    """Use this checkout for subprocesses spawned by the tests."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session", autouse=True)
def measurement_threads():
    """Limit measurements to one CPU thread and restore the prior setting."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)

    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="session")
def study_root(tmp_path_factory):
    """Use a prepared study or stage only input files required by the panels."""
    if existing := os.environ.get("RELU_STUDY_ROOT"):
        return Path(existing).resolve()

    if not (inputs := os.environ.get("RELU_INPUTS")):
        pytest.skip("set RELU_INPUTS for the original datasets")

    repo = Path(__file__).resolve().parents[1]
    root = tmp_path_factory.mktemp("study")
    configs = root / "baseline/configs"
    configs.mkdir(parents=True)

    for name in ("digits-split.json", "protocol-inputs.json"):
        shutil.copyfile(repo / "data" / name, configs / name)

    shutil.copyfile(repo / "src/relu_jump/config/cells.toml", configs / "cells.toml")
    panels = json.loads((repo / "tests/fixtures/grid.json").read_bytes())["panels"]

    for panel in panels.values():
        folder = panel["input_directory"]
        target = root / "inputs" / folder
        target.mkdir(parents=True)

        for name in panel["source_sha256"]:
            if name.endswith(".gz"):
                shutil.copyfile(Path(inputs) / folder / name, target / name)
    return root


@pytest.fixture
def signed_blocks():
    """Supply transposed signed blocks with negative zero and absent predictions."""
    from relu_jump.archive.storage import FIELDS

    values = torch.tensor([[0.0, 2.0], [-0.0, -3.0]], dtype=torch.float64).t()
    return {
        name: None if name.startswith("predicted_") else values.clone()
        for name in FIELDS
    }
