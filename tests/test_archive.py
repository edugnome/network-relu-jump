"""Check archive admission, checkpoint bytes, and replayed diagnostic events."""

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relu_jump.archive import checkpoints
from relu_jump.archive import recordings as archive
from relu_jump.archive.identity import encode


def test_output_cannot_modify_archive(tmp_path):
    """Replay refuses existing or archive-contained outputs without altering input
    bytes.
    """
    root = tmp_path / "run"
    root.mkdir()
    sentinel = root / "original"
    sentinel.write_bytes(b"unchanged")

    with pytest.raises((ValueError, FileExistsError)):
        archive.run(root, root / "new")
    assert list(root.iterdir()) == [sentinel]

    out = tmp_path / "existing"
    out.mkdir()
    with pytest.raises(FileExistsError):
        archive.run(root, out)
    assert sentinel.read_bytes() == b"unchanged"


def test_summary_distinguishes_missing_and_threshold():
    """A run has a median exactly when at least one ratio is resolved."""
    resolved: archive.Row = dict(
        eta_status="resolved", eta_f=0.09, eta_interval=[0.089, 0.091]
    )

    resolved.update(
        original_eta_status="unresolved", matrix_status="ce_interval_fallback"
    )

    missing: archive.Row = dict(eta_status="unresolved", eta_f=None, eta_interval=None)
    missing.update(original_eta_status="resolved", matrix_status="unresolved")
    rows = [resolved, missing]

    summary = archive._seed_summary(rows)
    assert summary["selected"] == 2 and summary["resolved"] == 1
    assert summary["eta_median"] == 0.09
    assert summary["eta_median_interval"] == [0.089, 0.091]

    summary = archive._seed_summary(rows[1:])
    assert summary["eta_median"] is None and summary["eta_median_interval"] is None


def test_noncanonical_or_untrusted_seed_index_rejected():
    """Verification rejects an unexpected seed-to-manifest index."""
    with pytest.raises(ValueError, match="seed manifest"):
        archive._validate_index({"digits-101": "0" * 64})


@pytest.mark.skipif(
    not os.getenv("RELU_RAW_ARCHIVE"), reason="optional raw archive replay"
)
def test_one_authenticated_event(tmp_path):
    """A pinned raw event replays signed blocks and rejects altered physical support."""

    root = Path(os.environ["RELU_RAW_ARCHIVE"])
    root, study, manifests = archive._open(root)
    name, seed = "digits", 101
    probe = archive._probe(root, study, name)
    bundle = archive._seed_input(root, study, manifests, name, seed, probe)

    row = archive._event(bundle, 0, tmp_path)
    assert row["seed"] == seed and row["selection_rank"] == 1
    assert row["original_eta_status"] == "resolved"
    assert row["eta_status"] == "resolved" and row["eta_source"] == "ce_interval"
    assert row["matrix_status"] == "checked_fp64"

    assert set(row["archive_signed_errors"]) == set(archive.BLOCKS)
    assert (
        max(error["max_abs"] for error in row["archive_signed_errors"].values()) < 1e-10
    )

    path = tmp_path / row["compact"]["path"]
    stored = torch.load(path, weights_only=True)
    assert set(stored["matrices"]) == set(archive.BLOCKS)

    assert json.loads(encode(row))["compact"]["sha256"] == archive.b.file_sha(path)
    with pytest.raises(FileExistsError):
        archive._event(bundle, 0, tmp_path)

    for field in ("direction", "orientation", "exact_time", "coordinates", "branches"):
        record = bundle.rows[0]["record"]
        saved = record.pop(field)
        with pytest.raises(ValueError, match="record fields"):
            archive._point(bundle, 0)

        record[field] = saved

    rejected = next(i for i, row in enumerate(bundle.rows) if row["blocks"] is None)
    step = bundle.rows[rejected]["record"]["event_id"]["segment"]["step_before"]
    u, v, a, sha = bundle.states[step]
    other = a.clone()
    other[0, -1] += 1.0

    bundle.states[step] = (u, v, other, sha)
    with pytest.raises(ValueError, match="endpoint support"):
        archive._point(bundle, rejected)


def _checkpoint_state(step=0):
    """Build minimal epoch/RNG metadata and six Adam entries at the requested step."""
    optimizer: archive.Row = {"param_groups": [{"params": list(range(6))}], "state": {}}

    if step:
        optimizer["state"] = {
            i: dict(step=torch.tensor(step), exp_avg=0, exp_avg_sq=0) for i in range(6)
        }

    state = dict(step=step, epoch=0, next_offset=0, permutation=torch.arange(2))
    state["torch_rng_state"] = torch.tensor([1], dtype=torch.uint8)
    state["shuffle_rng_state"] = torch.tensor([2], dtype=torch.uint8)
    state["optimizer"] = optimizer
    return state


def test_checkpoint_serialization_and_safe_loading(tmp_path, monkeypatch):
    """Checkpoint storage is exclusive and CPU weights-only loading preserves tensor
    bits.
    """
    value: dict = dict(identity={"seed": 7}, step=1, U=torch.tensor([[0.0, -0.0]]))
    expected = io.BytesIO()
    torch.save(value, expected)

    path = tmp_path / "state.pt"
    checkpoints.archive(path, value)

    assert path.read_bytes() == expected.getvalue()
    with pytest.raises(FileExistsError):
        checkpoints.archive(path, value)

    calls = []
    original = torch.load

    def load(*args, **kwargs):
        """Record deserialization options while delegating to the original tensor
        loader.
        """
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    assert list(checkpoints.load(path)) == list(value)
    assert calls == [dict(map_location="cpu", weights_only=True)]

    restored = checkpoints.load(path)
    assert torch.equal(restored["U"].view(torch.uint8), value["U"].view(torch.uint8))
    assert restored["identity"] == value["identity"]


def test_checkpoint_layout_and_inventory(tmp_path):
    """Endpoint windows are inclusive and inventory hashing is sorted and
    symlink-free.
    """
    config = {"training": {"batch_size": 2, "epochs": 5}}
    config["selection"] = {"after_complete_epochs": 1, "consecutive_updates": 3}
    assert checkpoints.window(SimpleNamespace(train_x=range(5)), config) == (3, 6, 15)

    outputs = checkpoints.layout(3, 6)
    keys = ["probe", "training", "endpoints", "candidates", "events"]
    keys += ["summary", "scope", "law", "law_summary"]
    assert list(outputs) == keys
    assert list(outputs["endpoints"]) == ["3", "4", "5", "6"]

    (tmp_path / "z").write_bytes(b"last")
    (tmp_path / "a").write_bytes(b"first")
    assert list(checkpoints.index(tmp_path)) == ["a", "z"]
    assert list(checkpoints.index(tmp_path, "a")) == ["z"]

    (tmp_path / "link").symlink_to(tmp_path / "a")
    with pytest.raises(ValueError, match="unexpected bundle entry: link"):
        checkpoints.index(tmp_path)


@pytest.mark.parametrize("step", [0, 3])
def test_checkpoint_replay_state_validation(step):
    """Replay state rejects Boolean epochs and duplicate Adam parameter identities."""
    state = _checkpoint_state(step)
    checkpoints.validate_replay_state(state, step)
    state["epoch"] = True

    with pytest.raises(ValueError, match="incomplete epoch/shuffle/RNG checkpoint"):
        checkpoints.validate_replay_state(state, step)
    state["epoch"] = 0
    state["optimizer"]["param_groups"][0]["params"][-1] = 0

    with pytest.raises(ValueError, match="incomplete Adam checkpoint"):
        checkpoints.validate_replay_state(state, step)


@pytest.mark.parametrize("fault", ["shape", "dtype", "grad", "nan"])
def test_checkpoint_weight_validation(fault):
    """Endpoint weights reject wrong shape, dtype, gradients and nonfinite entries."""
    tensor = torch.zeros((2, 3), dtype=torch.float64)

    if fault == "shape":
        tensor = tensor[:, :2]
    elif fault == "dtype":
        tensor = tensor.float()

    elif fault == "grad":
        tensor.requires_grad_(True)
    else:
        tensor[0, 0] = float("nan")

    with pytest.raises(ValueError, match="bad endpoint tensor"):
        checkpoints.validate_weights((tensor,), (2, 2))


@pytest.fixture
def checkpoint_bundle(tmp_path):
    """Persist two minimal endpoints and an exact probe for materialization tests."""
    data = SimpleNamespace(probe_x=torch.tensor([[0.0]], dtype=torch.float64))
    data.probe_y, data.probe_ids = torch.tensor([0]), (7,)

    ident = dict(binding_id="test", cohort="tiny", seed=7)
    outputs = checkpoints.layout(0, 1)
    checkpoints.save_probe(tmp_path, outputs, ident, data)

    weights = tuple(torch.zeros((1, 2), dtype=torch.float64) for _ in range(3))

    for step in (0, 1):
        state = dict(
            identity=ident, step=step, U=weights[0], V=weights[1], A=weights[2]
        )

        state["replay_state"] = _checkpoint_state(step)
        checkpoints.archive(tmp_path / outputs["endpoints"][str(step)], state)

    return data, ident, outputs, weights


def test_checkpoint_materialization_uses_disk_bits_and_order(
    tmp_path, checkpoint_bundle
):
    """Materialization uses disk order and bytes, including probe signed-zero
    identity.
    """

    data, ident, outputs, weights = checkpoint_bundle
    args = (tmp_path, outputs, ident, data, (1, 1, 1, 1))
    states = checkpoints.materialize(*args)
    assert list(states) == [0, 1]

    for step, (*stored, sha) in states.items():
        assert all(torch.equal(a, b) for a, b in zip(stored, weights, strict=True))
        assert sha == archive.b.file_sha(tmp_path / outputs["endpoints"][str(step)])

    data.probe_x[0, 0] = -0.0
    with pytest.raises(ValueError, match="probe no longer matches"):
        checkpoints.materialize(*args)
    data.probe_x[0, 0] = 0.0

    with pytest.raises(ValueError, match="probe no longer matches"):
        checkpoints.materialize(
            tmp_path, outputs, {**ident, "seed": 8}, data, (1, 1, 1, 1)
        )


@pytest.mark.parametrize("fault", ["identity", "step", "missing", "optimizer", "rng"])
def test_checkpoint_materialization_rejects_bad_endpoint(
    tmp_path, checkpoint_bundle, fault
):
    """Endpoint identity, step and complete optimizer/RNG metadata are mandatory."""

    data, ident, outputs, _ = checkpoint_bundle
    path = tmp_path / outputs["endpoints"]["0"]
    state = checkpoints.load(path)
    error = "checkpoint identity mismatch"

    if fault == "identity":
        state["identity"] = {**ident, "seed": 8}
    elif fault == "step":
        state["step"] = 1

    elif fault == "missing":
        state["replay_state"] = {}

    elif fault == "optimizer":
        state["replay_state"]["optimizer"]["param_groups"][0]["params"] = [0]
        error = "incomplete Adam"

    else:
        state["replay_state"]["torch_rng_state"] = torch.empty(0, dtype=torch.uint8)
        error = "incomplete epoch/shuffle/RNG"

    path.unlink()
    checkpoints.archive(path, state)
    with pytest.raises(ValueError, match=error):
        checkpoints.materialize(tmp_path, outputs, ident, data, (1, 1, 1, 1))


def test_median_bounds_enclose_the_exact_binary_mean():
    """Outward median rounding encloses the exact mean of two binary64 values."""
    import math
    from fractions import Fraction

    values = [0.1, 0.2]
    exact = (Fraction(values[0]) + Fraction(values[1])) / 2
    lower = archive._median_bound(values, -math.inf)
    upper = archive._median_bound(values, math.inf)
    assert Fraction(lower) <= exact <= Fraction(upper)

    assert lower < upper
