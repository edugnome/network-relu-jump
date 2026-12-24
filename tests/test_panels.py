"""Match the selected examples against the original images and labels."""

import json
from pathlib import Path

import pytest
import torch

from relu_jump.experiments import panels

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture
def grid():
    """Load the fixed two-architecture calibration-panel registry."""
    return json.loads((HERE / "tests/fixtures/grid-2x2.json").read_bytes())


@pytest.mark.parametrize("dataset", ["digits", "fashion_mnist"])
def test_real_input_panel_only_without_fit(dataset, grid, study_root):
    """Fixed panel IDs, class balance, and features are verified without fitting."""
    root = study_root
    data = panels.load_panel(root, grid, dataset, with_train=True)

    rows = grid["panels"][f"{dataset}/test"]["rows"]
    assert tuple(r["row"] for r in rows) == data.probe_ids

    assert (
        data.probe_y.tolist()
        == [r["label"] for r in rows]
        == [c for c in range(10) for _ in range(4)]
    )

    assert data.probe_x.dtype == torch.float64 and data.probe_x.shape == (40, 64)
    assert data.train_x.shape == ({"digits": 1347, "fashion_mnist": 60000}[dataset], 64)

    rows[1]["x_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        panels.load_panel(root, grid, dataset, with_train=False)


def test_rebuild_registered_preflight_and_reject_linked_inputs(
    tmp_path, grid, study_root
):
    """Rebuilt preflight matches the registry and rejects linked input copies."""
    root = study_root
    panels.grid_preflight(root, grid)

    (tmp_path / "inputs").symlink_to(root / "inputs")
    (tmp_path / "baseline").symlink_to(root / "baseline")

    with pytest.raises(ValueError, match="private, regular input"):
        panels.grid_preflight(tmp_path, grid)
