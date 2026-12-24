"""Synthetic-only: compare every endpoint to an independent epoch/Adam calculation."""

import copy
import io
import time
import tomllib

# isort: split
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from relu_jump.experiments.training import DatasetBatch, train_window

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (64, 5, 4, 10)


def config(epochs=6, after=1, updates=6):
    """Adapt the registered protocol to a small synthetic observation window."""
    cfg = tomllib.loads((ROOT / "tests/fixtures/confirm.toml").read_text())
    cfg["training"].update(epochs=epochs, batch_size=4)
    cfg["selection"].update(after_complete_epochs=after, consecutive_updates=updates)
    return cfg


def data(n=13):
    """Generate separate repeatable FP64 training rows and 32 diagnostic probes."""
    gen = torch.Generator().manual_seed(4407)
    x = torch.randn(n, 64, generator=gen, dtype=torch.float64)
    y = torch.arange(n) % 10

    probe = torch.randn(32, 64, generator=gen, dtype=torch.float64)
    return DatasetBatch(x, y, probe, torch.arange(32) % 10, tuple(range(32)))


def independent(batch, cfg, seed):
    """Reconstruct the trajectory with explicit affine maps and Adam equations."""

    # Clone the default Linear initialization in the prescribed creation order.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)

        pairs = zip(WIDTHS[:-1], WIDTHS[1:], strict=True)
        layers = [nn.Linear(a, b, dtype=torch.float64) for a, b in pairs]

        initialized_rng = torch.get_rng_state()

    params = [p.detach().requires_grad_() for m in layers for p in m.parameters()]
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]

    gen = torch.Generator().manual_seed(seed)
    step, train, n = 0, cfg["training"], len(batch.train_y)
    beta1, beta2 = train["betas"]

    def state(epoch, offset, order):
        """Capture reference weights, moments, batch position, and generator states."""
        weights = [
            torch.cat([w.detach(), b.detach()[:, None]], dim=1)
            for w, b in zip(params[::2], params[1::2], strict=True)
        ]

        moments = ([t.clone() for t in m], [t.clone() for t in v])
        position = (epoch, offset, order)
        rng = (gen.get_state(), initialized_rng)
        return (weights, *moments, *position, *rng)

    empty = torch.empty(0, dtype=torch.long)
    result = {0: state(0, 0, empty)}

    for epoch in range(train["epochs"]):
        order = torch.randperm(n, generator=gen)

        for start in range(0, n, train["batch_size"]):
            stop = min(start + train["batch_size"], n)
            indices = order[start:stop]

            h = F.linear(batch.train_x[indices], params[0], params[1]).relu()
            z = F.linear(h, params[2], params[3]).relu()
            logits = F.linear(z, params[4], params[5])

            loss = F.cross_entropy(logits, batch.train_y[indices], reduction="sum")
            grads = torch.autograd.grad(loss / len(indices), params)
            step += 1

            with torch.no_grad():
                for i, (p, g) in enumerate(zip(params, grads, strict=True)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * g.square()

                    mhat = m[i] / (1 - beta1**step)
                    vhat = v[i] / (1 - beta2**step)
                    p.sub_(train["learning_rate"] * mhat / (vhat.sqrt() + 1e-8))

            result[step] = (
                state(epoch + 1, 0, empty) if stop == n else state(epoch, stop, order)
            )

    return result


@pytest.mark.parametrize("seed", [7701, 8803])
@pytest.mark.parametrize("after", [0, 1])
def test_reference_init_steps_rng_epoch_and_final(seed, after):
    """Endpoints and terminal weights match independent Adam and RNG calculations."""

    batch, cfg = data(), config(after=after)
    expected = independent(batch, cfg, seed)
    states: dict[int, Any] = {}
    outer = torch.get_rng_state()

    def save(step, u, v, a, replay):
        """Save each step once and consume RNG to challenge observer isolation."""
        assert step not in states
        states[step] = (u, v, a, replay)
        torch.rand(7)  # Exercise the observer's private random stream.

    final = train_window(batch, widths=WIDTHS, seed=seed, config=cfg, on_state=save)
    assert torch.equal(torch.get_rng_state(), outer)

    begin = after * 4
    assert list(states) == list(range(begin, begin + 7))
    assert final["final_step"] == 24
    assert final["epochs_completed"] == 6

    for step, (u, v, a, replay) in states.items():
        weights, m, v2, epoch, offset, perm, shuffle_rng, torch_rng = expected[step]

        for got, wanted in zip((u, v, a), weights, strict=True):
            assert not got.requires_grad and got.grad_fn is None
            torch.testing.assert_close(got, wanted, rtol=2e-13, atol=2e-15)

        position = (replay["step"], replay["epoch"], replay["next_offset"])
        assert position == (step, epoch, offset)

        assert torch.equal(replay["permutation"], perm)
        assert torch.equal(replay["shuffle_rng_state"], shuffle_rng)
        assert torch.equal(replay["torch_rng_state"], torch_rng)

        moments = replay["optimizer"]["state"]
        assert len(moments) == (6 if step else 0)

        for idx, s in moments.items():
            assert s["step"].item() == step

            for field, want in (("exp_avg", m[idx]), ("exp_avg_sq", v2[idx])):
                assert s[field].grad_fn is None
                torch.testing.assert_close(s[field], want, rtol=2e-13, atol=2e-15)

    for key, wanted in zip(("u", "v", "head"), expected[24][0], strict=True):
        torch.testing.assert_close(final["final_state"][key], wanted)

    with io.BytesIO() as archive:
        torch.save((final, states), archive)
        archive.seek(0)

        loaded_final, _ = torch.load(archive, weights_only=True)
        assert torch.equal(
            loaded_final["final_state"]["head"], final["final_state"]["head"]
        )


def test_observer_cannot_mutate_live_model_moments_permutation_or_generators():
    """Mutating observer-owned weights and replay data leaves live training intact."""
    cfg, batch = config(), data()
    kwargs = dict(widths=WIDTHS, seed=8861, config=cfg)
    clean = train_window(batch, **kwargs, on_state=lambda *args: None)

    def corrupt(_, u, v, a, replay):
        """Zero saved tensors and moments and erase the saved parameter ordering."""
        for tensor in (u, v, a, replay["permutation"], replay["shuffle_rng_state"]):
            tensor.zero_()

        replay["optimizer"]["param_groups"][0]["params"].clear()

        for values in replay["optimizer"]["state"].values():
            for val in values.values():
                val.zero_()

    got = train_window(batch, **kwargs, on_state=corrupt)

    for key in ("u", "v", "head"):
        assert torch.equal(clean["final_state"][key], got["final_state"][key])


@pytest.mark.parametrize("step", [4, 7])
def test_resume_one_actual_step_from_boundary_or_before_short_batch(step):
    """Replay fields recover the exact next update at both kinds of batch boundary."""
    batch, cfg, states = data(), config(), {}

    def save(n, u, v, head, replay):
        """Retain weights and replay fields for exact one-step resumption."""
        states[n] = (u, v, head, replay)

    train_window(batch, widths=WIDTHS, seed=8953, config=cfg, on_state=save)
    u, v, head, checkpoint = states[step]
    inputs, targets = batch.train_x, batch.train_y

    params = [
        nn.Parameter(part.clone().contiguous())
        for matrix in (u, v, head)
        for part in (matrix[:, :-1], matrix[:, -1])
    ]

    opt = torch.optim.Adam(params)
    opt.load_state_dict(checkpoint["optimizer"])

    gen = torch.Generator().set_state(checkpoint["shuffle_rng_state"])
    offset = checkpoint["next_offset"]

    order = (
        checkpoint["permutation"]
        if offset
        else torch.randperm(len(inputs), generator=gen)
    )

    ix = order[offset : offset + cfg["training"]["batch_size"]]
    logits = inputs[ix]

    for i in (0, 2, 4):
        logits = F.linear(logits, params[i], params[i + 1])

        if i != 4:
            logits = logits.relu()

    F.cross_entropy(logits, targets[ix]).backward()
    opt.step()

    for i, endpoint in zip((0, 2, 4), states[step + 1][:3], strict=True):
        assert torch.equal(params[i], endpoint[:, :-1])
        assert torch.equal(params[i + 1], endpoint[:, -1])


def test_65_actual_endpoints_and_30_complete_epochs():
    """Training continues through the last epoch after the observation window."""
    cfg, batch, seen = config(30, 20, 64), data(n=25), []
    before = time.perf_counter()
    kwargs = dict(widths=WIDTHS, seed=8129, config=cfg)
    final = train_window(batch, **kwargs, on_state=lambda step, *_: seen.append(step))

    assert seen == list(range(140, 205))
    assert (final["final_step"], final["epochs_completed"]) == (210, 30)

    elapsed = time.perf_counter() - before
    print(f"synthetic: states={len(seen)}, 140..204, final=210, seconds={elapsed:.3f}")


def test_failure_restores_process_settings_and_refuses_impossible_window():
    """Observer failure restores caller settings, and oversized windows are refused."""
    cfg, batch = config(after=0), data()
    rng = torch.get_rng_state()

    old = (
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )

    def fail(*args):
        """Verify training mode, consume RNG, and raise inside the observer."""
        assert torch.get_num_threads() == 1
        assert torch.are_deterministic_algorithms_enabled()
        torch.rand(17)
        raise RuntimeError("observer failed")

    with pytest.raises(RuntimeError, match="observer failed"):
        train_window(batch, widths=WIDTHS, seed=7842, config=cfg, on_state=fail)

    assert torch.equal(rng, torch.get_rng_state())

    assert old == (
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )

    bad = copy.deepcopy(cfg)
    bad["selection"]["consecutive_updates"] = 25

    with pytest.raises(ValueError, match="window"):
        train_window(batch, widths=WIDTHS, seed=7842, config=bad, on_state=fail)
