"""Validate emitted checkpoints from a small Adam trajectory."""

import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relu_jump.archive import checkpoints
from relu_jump.experiments import training

ROOT = Path(__file__).resolve().parents[1]
NAME = "driver-synthetic"
SEED = 743


def _config():
    """Configure a short full trajectory with an eleven-state observation window."""
    cfg = tomllib.loads((ROOT / "tests/fixtures/confirm.toml").read_text())
    cfg["training"].update(epochs=5, batch_size=2, learning_rate=0.08)

    cfg["selection"].update(
        after_complete_epochs=1, consecutive_updates=10, first_test_examples=3
    )

    cohort = dict(widths=[2, 3, 3, 2], event_dataset=NAME)
    cohort.update(event_split="test", seeds=[SEED])
    cfg["cohorts"] = {NAME: cohort}
    return cfg


def _dataset():
    """Supply CPU FP64 training data and a fixed ordered three-example probe."""
    values: tuple[tuple[float, float], ...] = ((0.4, -0.1), (0.12, 1.7), (-0.8, 0.5))
    values += ((0.5, 0.5), (0.8, -0.9), (-1.0, 0.2))
    x = torch.tensor(values, dtype=torch.float64)
    y = torch.tensor([0, 1, 1, 0, 0, 1])

    return training.DatasetBatch(x, y, x[:3], y[:3], (21, 88, 5))


@pytest.mark.parametrize("mode", ["order", "missing", "incomplete"])
def test_recording_refuses_invalid_training_callbacks(tmp_path, mode):
    """Invalid callback order, absent states or incomplete states leave no completion
    record.
    """

    data, cfg = _dataset(), _config()
    ident = dict(binding_id="test", cohort=NAME, seed=SEED)
    first, last, _ = checkpoints.window(data, cfg)
    layout = checkpoints.layout(first, last)

    def train_window(data, **kwargs):
        """Emit an out-of-order or incomplete callback, or omit all callbacks
        entirely.
        """
        if mode == "order":
            kwargs["on_state"](first + 1, None, None, None, {"step": first + 1})

        if mode == "incomplete":
            kwargs["on_state"](first, None, None, None, {})
        return {}

    trainer = SimpleNamespace(train_window=train_window)
    message = "incomplete endpoint" if mode == "missing" else "training callback"
    with pytest.raises(ValueError, match=message):
        checkpoints.train_window(tmp_path, layout, ident, data, cfg, trainer)

    assert not (tmp_path / "training.json").exists()
    assert not (tmp_path / "endpoints").exists()


def test_saved_adam_moments_and_epoch(tmp_path):
    """Recorded endpoints retain the completed epoch and all six Adam moment entries."""
    data, cfg = _dataset(), _config()
    first, last, _ = checkpoints.window(data, cfg)
    layout = checkpoints.layout(first, last)
    ident = dict(binding_id="test", cohort=NAME, seed=SEED)

    saved = checkpoints.train_window(tmp_path, layout, ident, data, cfg, training)
    assert saved == 11
    state = checkpoints.load(tmp_path / "endpoints/3.pt")
    assert state["step"] == 3 and state["replay_state"]["epoch"] == 1
    assert len(state["replay_state"]["optimizer"]["state"]) == 6
