"""Only generated tensors reach a trainer; real inputs are read-only."""

import gzip
import hashlib
import json

# isort: split
import shutil
import struct
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from relu_jump.experiments import grid as registered
from relu_jump.experiments import networks as architectures
from relu_jump.experiments import training
from relu_jump.experiments.datasets import DatasetBatch, one_cpu_thread

HERE = Path(__file__).resolve().parents[1]

SEED = 89237  # Seed for the small training fixture.
WIDTHS = {"A": (64, 12, 8, 10), "B": (64, 24, 16, 10), "C": (64, 24, 16, 10)}


def synthetic(n=7):
    """Generate repeatable FP64 rows for training without scientific input files."""
    gen = torch.Generator().manual_seed(5582)
    x = torch.randn(n, 64, generator=gen, dtype=torch.float64)
    y = torch.arange(n) % 10
    return DatasetBatch(x, y, x[:3].clone(), y[:3].clone(), (0, 1, 2))


def config():
    """Use short epochs and a window spanning full and partial synthetic batches."""
    training = dict(threads=1, loss="cross_entropy", optimizer="Adam")
    training.update(batch_size=4, epochs=2, betas=[0.9, 0.999], epsilon=1e-8)
    training.update(learning_rate=0.01, weight_decay=0.0, normalization="none")

    training.update(amsgrad=False, foreach=False, fused=False, last_partial_batch=True)
    selection = dict(after_complete_epochs=0, consecutive_updates=3)
    return dict(device="cpu", dtype="float64", training=training, selection=selection)


def capture(data, architecture, cfg):
    """Collect architecture checkpoints together with terminal training metadata."""
    seen = {}

    def observe(step, *state):
        """Require unique observed steps and retain each supplied checkpoint."""
        assert step not in seen
        seen[step] = state

    kwargs = dict(architecture=architecture, widths=WIDTHS[architecture])
    meta = architectures.run_train(
        data, **kwargs, seed=SEED, config=cfg, on_state=observe
    )
    return meta, seen


def leaves(state):
    """Split augmented main layers into parameter order, followed by C's R."""
    u, v, a, r, _ = state
    return [p for w in (u, v, a) for p in (w[:, :-1], w[:, -1])] + [r]


def same(got, expected):
    """Require recursive equality of checkpoint values, tensor types, and structure."""
    if isinstance(expected, torch.Tensor):
        assert torch.equal(got, expected) and got.dtype == expected.dtype
    elif isinstance(expected, dict):
        assert got.keys() == expected.keys()

        for key in expected:
            same(got[key], expected[key])

    elif isinstance(expected, (tuple, list)):
        for a, b in zip(got, expected, strict=True):
            same(a, b)

    else:
        assert got == expected


@pytest.mark.parametrize("architecture", ["A", "B"])
def test_ab_matches_sealed_training_states_and_terminal(architecture):
    """A and B adapters preserve every direct-trainer endpoint and terminal field."""
    data, cfg = synthetic(), config()
    states = {}

    def record(step, u, v, head, replay):
        """Give direct-trainer checkpoints the adapter's explicit absent-R field."""
        states[step] = (u, v, head, None, replay)

    kwargs = dict(widths=WIDTHS[architecture], seed=SEED, config=cfg)
    direct = training.train_window(data, **kwargs, on_state=record)
    adapted, observed = capture(data, architecture, cfg)
    same(adapted, direct)
    same(observed, states)


@torch.no_grad()
def test_c_forward_first_two_updates_and_adam_moments_independently():
    """C's logits, explicit cross-entropy gradients, and Adam moments agree."""
    data, cfg = synthetic(), config()

    t = cfg["training"]
    t.update(learning_rate=0.007, epsilon=1e-5, betas=[0.8, 0.97], weight_decay=0.002)
    beta1, beta2 = t["betas"]

    with one_cpu_thread():
        _, seen = capture(data, "C", cfg)
        model = registered.make_model("C", seed=SEED)
        assert model.skip is not None and model.skip.bias is None

        params = [p.detach().clone() for p in model.parameters()]
        same(leaves(seen[0]), params)

        m = [torch.zeros_like(p) for p in params]
        v = [torch.zeros_like(p) for p in params]

        order = torch.randperm(
            len(data.train_x), generator=torch.Generator().manual_seed(SEED)
        )

        for step, idx in enumerate(order.split(t["batch_size"]), 1):
            x, y = data.train_x[idx], data.train_y[idx]
            U, ub, V, vb, A, ab, R = params

            h = (x @ U.T + ub).relu()
            z = (h @ V.T + vb).relu()
            logits = z @ A.T + ab + x @ R.T

            if step == 1:
                torch.testing.assert_close(model(x), logits, atol=2e-15, rtol=2e-14)
                assert (logits - (z @ A.T + ab)).abs().max() > 0.01

            dz = (logits.softmax(dim=1) - F.one_hot(y, 10)) / len(y)
            dv = (dz @ A) * (z > 0)
            du = (dv @ V) * (h > 0)

            grads = [du.T @ x, du.sum(0), dv.T @ h, dv.sum(0)]
            grads.extend((dz.T @ z, dz.sum(0), dz.T @ x))

            replay = seen[step][-1]
            assert replay["optimizer"]["param_groups"][0]["params"] == list(range(7))
            assert set(replay["optimizer"]["state"]) == set(range(7))

            for i, (p, grad) in enumerate(zip(params, grads, strict=True)):
                g = grad + t["weight_decay"] * p
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g.square()

                corrected = m[i] / (1 - beta1**step)
                denominator = (v[i] / (1 - beta2**step)).sqrt() + t["epsilon"]
                p -= t["learning_rate"] * corrected / denominator

                got = replay["optimizer"]["state"][i]
                assert got["step"].item() == step

                comparisons = [(got["exp_avg"], m[i]), (got["exp_avg_sq"], v[i])]
                comparisons.append((leaves(seen[step])[i], p))

                for a, b in comparisons:
                    torch.testing.assert_close(a, b, atol=3e-14, rtol=3e-13)

            assert not torch.equal(seen[step][3], seen[step - 1][3])


def test_c_pairs_main_init_and_batch_stream_with_b_across_epochs():
    """Paired B and C runs diverge after identical main-layer draws and batches."""
    data, cfg = synthetic(), config()
    mb, b = capture(data, "B", cfg)
    mc, c = capture(data, "C", cfg)

    assert b[0][3] is None and c[0][3].shape == (10, 64)
    same(b[0][:3], c[0][:3])

    assert mb.keys() == mc.keys()

    for step in (0, 1, 2, 3):
        fields = ("epoch", "next_offset", "permutation", "shuffle_rng_state", "step")
        for field in fields:
            same(b[step][-1][field], c[step][-1][field])

        for param in c[step][:4]:
            assert not param.requires_grad and param.dtype == torch.float64

    assert not torch.equal(c[1][0], b[1][0])
    assert mc["final_state"]["r"].shape == (10, 64)


def test_c_window_is_midrun_and_terminal_is_after_30_real_synthetic_epochs():
    """C records 65 intermediate states during a complete 30-epoch run."""
    cfg = config()
    cfg["training"].update(epochs=30)
    cfg["selection"].update(after_complete_epochs=20, consecutive_updates=64)

    meta, states = capture(synthetic(25), "C", cfg)
    terminal = meta.pop("final_state")

    expected = dict(steps_per_epoch=7, epochs_completed=30, first_step=140)
    expected.update(last_step=204, final_step=210, states_emitted=65)
    assert meta == expected

    assert list(states) == list(range(140, 205))
    position = (terminal["step"], terminal["epoch"], terminal["next_offset"])
    assert position == (210, 30, 0)

    assert terminal["permutation"].numel() == 0
    assert not torch.equal(terminal["r"], states[204][3])
    assert all(s["step"].item() == 210 for s in terminal["optimizer"]["state"].values())


def test_c_owned_checkpoints_and_restored_torch_state_on_success_and_error():
    """C isolates training and caller state from a failing or mutating observer."""
    data, cfg = synthetic(), config()
    kwargs = dict(architecture="C", widths=WIDTHS["C"], seed=SEED, config=cfg)
    before = torch.get_rng_state()

    def settings():
        """Capture caller thread and determinism settings for restoration."""

        return (
            torch.get_num_threads(),
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )

    original = settings()
    clean, _ = capture(data, "C", cfg)

    def corrupt(step, u, v, a, r, replay):
        """Destroy observer-owned tensors and moments while consuming random numbers."""
        assert torch.get_num_threads() == 1
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.equal(torch.get_rng_state(), replay["torch_rng_state"])

        torch.rand(17)

        owned = (u, v, a, r)
        fields = ("permutation", "torch_rng_state", "shuffle_rng_state")
        owned += tuple(replay[key] for key in fields)

        for tensor in owned:
            tensor.zero_()

        replay["optimizer"]["param_groups"][0]["params"].clear()

        for moments in replay["optimizer"]["state"].values():
            for value in moments.values():
                value.zero_()

    got = architectures.run_train(data, **kwargs, on_state=corrupt)
    same(got, clean)
    assert settings() == original and torch.equal(torch.get_rng_state(), before)

    def fail(*state):
        """Consume randomness, then raise to exercise state restoration."""
        torch.rand(11)
        raise RuntimeError("observer failed")

    with pytest.raises(RuntimeError, match="observer failed"):
        architectures.run_train(data, **kwargs, on_state=fail)

    assert settings() == original and torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize(
    "architecture,widths", [("D", WIDTHS["B"]), ("C", WIDTHS["A"])]
)
def test_rejects_wrong_architecture_or_widths(architecture, widths):
    """Unknown architectures and mismatched registered widths are rejected."""

    with pytest.raises(ValueError, match="architecture/widths"):
        kwargs = dict(architecture=architecture, widths=widths, seed=SEED)
        architectures.run_train(
            synthetic(), **kwargs, config=config(), on_state=lambda *s: pytest.fail()
        )


@pytest.fixture
def grid():
    """Load the fixed three-architecture panel registry for input-only tests."""
    return json.loads((HERE / "tests/fixtures/grid.json").read_bytes())


@pytest.fixture
def root(study_root):
    """Expose the private study fixture used to authenticate actual input bytes."""
    return study_root


def test_rejects_wrong_dataset_and_even_self_consistent_panel_tampering(tmp_path, grid):
    """Dataset aliases and self-consistent changes to the fixed grid are rejected."""
    with pytest.raises(ValueError, match="unknown spectral dataset"):
        architectures.load_panel(tmp_path, grid, "k_mnist", with_train=False)

    panel = grid["panels"]["kmnist/test"]
    panel["rows"][0]["label"] = 9
    del panel["panel_sha256"]
    panel["panel_sha256"] = registered._sha(registered._json(panel))

    with pytest.raises(ValueError, match="preflight grid SHA"):
        architectures.load_panel(tmp_path, grid, "kmnist", with_train=False)


@pytest.mark.parametrize("wrong", ["packed", "raw", "header", "short_payload"])
def test_kmnist_rejects_wrong_packed_raw_header_or_length(tmp_path, wrong):
    """KMNIST rejects altered compressed/raw hashes, IDX headers, and truncation."""

    name = "train-labels-idx1-ubyte.gz"
    raw = struct.pack(">II", 2049, 10_000 if wrong == "header" else 60_000) + bytes(
        60_000
    )

    if wrong == "short_payload":
        raw = raw[:-1]

    (tmp_path / "kmnist").mkdir()
    packed = gzip.compress(raw, mtime=0)
    (tmp_path / "kmnist" / name).write_bytes(packed)
    hashes = [hashlib.sha256(x).hexdigest() for x in (packed, raw)]

    if wrong in ("packed", "raw"):
        hashes[0 if wrong == "packed" else 1] = "0" * 64

    messages = {"packed": "SHA-256", "raw": "raw SHA-256"}
    messages.update(header="IDX header", short_payload="short IDX")
    with pytest.raises(ValueError, match=messages[wrong]):
        architectures._kmnist_train_file(tmp_path, {name: hashes}, images=False)


@pytest.mark.parametrize(
    "dataset,n", [("digits", 1347), ("fashion_mnist", 60000), ("kmnist", 60000)]
)
def test_read_only_actual_3x3_panels_and_training_splits(root, grid, dataset, n):
    """Actual panels and training splits match authenticated bytes without fitting."""

    data = architectures.load_panel(root, grid, dataset, with_train=True)
    probe = architectures.load_panel(root, grid, dataset, with_train=False)
    rows = grid["panels"][f"{dataset}/test"]["rows"]

    assert data.probe_ids == tuple(row["row"] for row in rows)
    assert data.probe_y.tolist() == [row["label"] for row in rows]
    assert data.probe_y.tolist() == [i // 4 for i in range(40)]

    fingerprints = [
        hashlib.sha256(struct.pack("<64d", *x)).hexdigest()
        for x in data.probe_x.tolist()
    ]
    assert fingerprints == [row["x_sha256"] for row in rows]

    assert data.train_x.shape == (n, 64) and data.train_x.dtype == torch.float64
    assert data.train_y.shape == (n,) and data.train_y.dtype == torch.long
    assert probe.train_x.shape == (0, 64) and probe.train_y.shape == (0,)

    same(
        (data.probe_x, data.probe_y, data.probe_ids),
        (probe.probe_x, probe.probe_y, probe.probe_ids),
    )

    if dataset == "kmnist":
        idx_folder = root / "inputs/kmnist"
        train_x, train_y = data.train_x[[0, 512, -1]], data.train_y[[0, 512, -1]]
        _verify_idx_examples(idx_folder, "train", (0, 512, n - 1), train_x, train_y)

        _verify_idx_examples(
            idx_folder, "t10k", data.probe_ids, data.probe_x, data.probe_y
        )


def _verify_idx_examples(folder, split, indices, features, targets):
    """Compare selected IDX rows with labels and explicitly computed pooling bins."""

    def lookup(name, offset, width):
        """Extract the requested original IDX records without the feature loader."""
        with gzip.open(folder / f"{split}-{name}-ubyte.gz", "rb") as f:
            table = f.read()

        return [table[offset + i * width : offset + (i + 1) * width] for i in indices]

    images = lookup("images-idx3", 16, 784)
    labels = lookup("labels-idx1", 8, 1)
    assert targets.tolist() == [item[0] for item in labels]

    # Compute pooling boxes explicitly, including non-disjoint bins for 28→8.
    regions = [range(j * 28 // 8, ((j + 1) * 28 + 7) // 8) for j in range(8)]
    coordinates = [(rs, cs) for rs in regions for cs in regions]
    expected = []

    for img in images:
        pooled = [
            sum(img[i * 28 + j] / 255 for i in rs for j in cs) / (len(rs) * len(cs))
            for rs, cs in coordinates
        ]

        expected.append(pooled)

    torch.testing.assert_close(
        features, torch.tensor(expected, dtype=torch.float64), atol=4e-16, rtol=2e-15
    )


def test_panel_rejects_wrong_actual_kmnist_train_source_even_on_replay(
    tmp_path, root, grid
):
    """Loading a KMNIST test panel also checks the training files."""

    src = root / "inputs/kmnist"
    dest = tmp_path / "inputs/kmnist"
    dest.mkdir(parents=True)

    for name in grid["panels"]["kmnist/test"]["source_sha256"]:
        shutil.copyfile(src / "train-labels-idx1-ubyte.gz", dest / name)

    with pytest.raises(ValueError, match="SHA-256 mismatch: train-images"):
        architectures.load_panel(tmp_path, grid, "kmnist", with_train=False)


@pytest.mark.parametrize("step", [1, 2])
def test_c_replay_next_step_before_short_batch_or_epoch_boundary(step):
    """C checkpoints resume the exact next short batch or next epoch update."""
    data, cfg = synthetic(), config()
    _, states = capture(data, "C", cfg)

    with one_cpu_thread():
        params = [nn.Parameter(p.clone().contiguous()) for p in leaves(states[step])]

        opt = torch.optim.Adam(params)
        replay = states[step][-1]
        opt.load_state_dict(replay["optimizer"])

        gen = torch.Generator().set_state(replay["shuffle_rng_state"])
        offset = replay["next_offset"]

        order = (
            replay["permutation"]
            if offset
            else torch.randperm(len(data.train_y), generator=gen)
        )

        idx = order[offset : offset + cfg["training"]["batch_size"]]
        x = data.train_x[idx]
        h = F.linear(x, *params[:2]).relu()
        z = F.linear(h, *params[2:4]).relu()
        logits = F.linear(z, *params[4:6]) + F.linear(x, params[6])

        F.cross_entropy(logits, data.train_y[idx]).backward()
        opt.step()

        same(params, leaves(states[step + 1]))
        same(opt.state_dict(), states[step + 1][-1]["optimizer"])


def test_rejects_live_feature_drift_with_an_unmodified_grid(grid, root, monkeypatch):
    """The fixed grid detects changes in the reconstructed feature values."""
    real = registered._idx_panel

    def drift(*args):
        """Perturb one transformed coordinate while preserving source-row metadata."""
        rows, x = real(*args)
        x[3, 5] += 1e-12
        return rows, x

    monkeypatch.setattr(registered, "_idx_panel", drift)

    with pytest.raises(ValueError, match="row ID/order/label/feature SHA"):
        architectures.load_panel(root, grid, "kmnist", with_train=False)
