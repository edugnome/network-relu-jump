"""Train a fixed network and record replayable endpoints of its Adam trajectory.

Initialize layers in order and save the state after each completed update.
A separate generator shuffles full epochs, including each final short batch.
"""

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from relu_jump.experiments.datasets import DatasetBatch, load_dataset, one_cpu_thread
from relu_jump.hessian.numeric import finite, fp64

__all__ = ["DatasetBatch", "load_dataset", "train_window"]

StateObserver = Callable[[int, Tensor, Tensor, Tensor, dict[str, Any]], None]


def _positive(x: Any, name: str, minimum: int = 1) -> int:
    """Require a built-in integer at or above the specified minimum."""
    if type(x) is not int or x < minimum:
        raise ValueError(f"invalid {name}")

    return x


def _settings(cfg: dict) -> None:
    """Reject training modes outside the registered CPU FP64 Adam protocol."""
    t = cfg["training"]

    if cfg["device"] != "cpu" or cfg["dtype"] != "float64":
        raise ValueError("unsupported registered training settings")

    if t["optimizer"] != "Adam" or t["loss"] != "cross_entropy" or t["threads"] != 1:
        raise ValueError("unsupported registered training settings")

    if t["normalization"] != "none" or t["last_partial_batch"] is not True:
        raise ValueError("unsupported registered training settings")

    if any(t[k] is not False for k in ("amsgrad", "foreach", "fused")):
        raise ValueError("unsupported registered training settings")


def _targets(x: Tensor, y: Tensor, widths: tuple[int, ...]) -> None:
    """Require detached FP64 input rows and in-range integer class targets."""
    fp64(x, 2, "registered inputs")

    if x.requires_grad or x.shape[1] != widths[0] or y.shape != (len(x),):
        raise ValueError("invalid registered inputs or CE targets")

    if y.dtype != torch.long or y.device.type != "cpu":
        raise ValueError("invalid registered inputs or CE targets")

    if y.min().item() < 0 or y.max().item() >= widths[-1]:
        raise ValueError("invalid registered inputs or CE targets")


def _validate(
    data: DatasetBatch, widths: tuple[int, ...], seed: int, cfg: dict[str, Any]
) -> tuple[int, int, int, int, int]:
    """Validate training axes and locate a window within actual optimizer updates."""
    t, s = cfg["training"], cfg["selection"]
    _settings(cfg)

    if len(widths) != 4 or any(type(w) is not int or w <= 0 for w in widths):
        raise ValueError("expected four positive widths")

    _positive(seed, "seed", minimum=0)

    for x, y in ((data.train_x, data.train_y), (data.probe_x, data.probe_y)):
        _targets(x, y, widths)

    if len(data.probe_ids) != len(data.probe_x) or len(data.probe_ids) != len(
        set(data.probe_ids)
    ):
        raise ValueError("invalid probe IDs")

    batch = _positive(t["batch_size"], "batch_size")
    epochs = _positive(t["epochs"], "epochs")
    steps_per_epoch = (len(data.train_y) + batch - 1) // batch

    completed = _positive(s["after_complete_epochs"], "completed epochs", 0)
    first = completed * steps_per_epoch
    last = first + _positive(s["consecutive_updates"], "window length")

    if last > epochs * steps_per_epoch:
        raise ValueError("window would exceed the real training updates")

    return batch, epochs, steps_per_epoch, first, last


def train_window(
    data: DatasetBatch, *, widths: tuple[int, ...], seed: int,
    config: dict[str, Any], on_state: StateObserver,
) -> dict[str, Any]:  # fmt: skip
    """Fit all epochs and emit the inclusive [first, last] endpoint window.

    Replay fields ``epoch`` and ``next_offset`` locate the next batch. At epoch
    boundaries ``permutation`` is empty and the shuffle RNG is ready for randperm.
    U/V/head are augmented matrices with bias last; optimizer parameters follow
    weight/bias layer order. The terminal checkpoint is owned independently.
    """

    def record(step, u, v, head, skip, state):
        """Forward an owned checkpoint while omitting the absent shortcut argument."""
        on_state(step, u, v, head, state)

    return fit(data, widths, seed, config, record, skip=False)


def fit(data, widths, seed, config, on_state, *, skip: bool):
    """Use the same Adam stream and checkpoint format for all three networks."""

    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    with one_cpu_thread(), torch.random.fork_rng(devices=[]), torch.enable_grad():
        try:
            torch.use_deterministic_algorithms(True)

            return _fit(data, widths, seed, config, on_state, skip=skip)
        finally:
            torch.use_deterministic_algorithms(was_det, warn_only=was_warn_only)


def adam(parameters, cfg):
    """Construct Adam with the protocol's explicit scalar and execution options."""
    options = {"lr": cfg["learning_rate"], "betas": (cfg["betas"][0], cfg["betas"][1])}
    options.update(eps=cfg["epsilon"], weight_decay=cfg["weight_decay"])
    options.update(amsgrad=cfg["amsgrad"], foreach=cfg["foreach"], fused=cfg["fused"])
    return torch.optim.Adam(parameters, **options)


def _model(widths, seed, skip):
    """Build the main affine layers, adding C's independently initialized shortcut."""
    if skip:
        # C draws its main layers and then R inside the factory's RNG fork.
        from .grid import make_model

        model = make_model("C", seed=seed)

        if model.skip is None:
            raise ValueError("C requires a direct input-output link")

        return model, (model.u, model.v, model.head, model.skip)

    u = nn.Linear(widths[0], widths[1], dtype=torch.float64, device="cpu")
    v = nn.Linear(widths[1], widths[2], dtype=torch.float64, device="cpu")
    a = nn.Linear(widths[2], widths[3], dtype=torch.float64, device="cpu")
    return nn.Sequential(u, nn.ReLU(), v, nn.ReLU(), a), (u, v, a, None)


def _augmented(layer: nn.Linear) -> Tensor:
    """Concatenate layer weights and a final bias column, refusing nonfinite values."""
    return finite(torch.cat([layer.weight, layer.bias[:, None]], 1), "endpoint")


@torch.no_grad()
def _snapshot(layers, opt, gen, position):
    """Copy weights, Adam moments, batch position, and both RNG states for replay."""
    step, epoch, offset, order = position
    opt_state = deepcopy(opt.state_dict())

    for moments in opt_state["state"].values():
        for val in moments.values():
            finite(val, "optimizer state")

    replay = {"step": step, "epoch": epoch, "next_offset": offset}
    replay.update(permutation=order.clone(), optimizer=opt_state)
    replay.update(
        torch_rng_state=torch.get_rng_state(), shuffle_rng_state=gen.get_state()
    )

    u, v, a, shortcut = layers

    r = None

    if shortcut is not None:
        r = finite(shortcut.weight.detach().clone(), "R endpoint")

    return _augmented(u), _augmented(v), _augmented(a), r, replay


def _emit(on_state, layers, opt, gen, position):
    """Run the observer on a private snapshot with an isolated random stream.

    Copy the weights, Adam moments and batch order. Restore the training
    generator state when the callback returns.
    """

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        on_state(position[0], *_snapshot(layers, opt, gen, position))


def _update(forward, opt, data, indices):
    """Apply one mean-cross-entropy Adam update on the supplied row indices."""
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(forward(data.train_x[indices]), data.train_y[indices])
    finite(loss.detach(), "training loss")

    loss.backward()
    opt.step()


def _fit(data, widths, seed, config, on_state, *, skip: bool):
    """Complete every epoch while emitting only the inclusive observation window."""
    batch, epochs, steps_per_epoch, first, last = _validate(data, widths, seed, config)
    n = len(data.train_y)
    torch.random.default_generator.manual_seed(seed)
    forward, layers = _model(widths, seed, skip)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = adam(forward.parameters(), config["training"])
    empty = torch.empty(0, dtype=torch.long, device="cpu")
    step = 0

    if first == 0:
        _emit(on_state, layers, opt, gen, (0, 0, 0, empty))

    for epoch in range(epochs):
        order = torch.randperm(n, generator=gen, device="cpu")

        for offset in range(0, n, batch):
            end = min(offset + batch, n)

            indices = order[offset:end]
            _update(forward, opt, data, indices)
            step += 1

            if first <= step <= last:
                next_epoch, next_offset = (epoch + 1, 0) if end == n else (epoch, end)
                permutation = empty if end == n else order
                position = (step, next_epoch, next_offset, permutation)
                _emit(on_state, layers, opt, gen, position)

    uf, vf, af, rf, terminal = _snapshot(layers, opt, gen, (step, epochs, 0, empty))

    if rf is not None:
        terminal["r"] = rf

    result: dict[str, Any] = {
        "epochs_completed": epochs,
        "steps_per_epoch": steps_per_epoch,
    }

    result.update(first_step=first, last_step=last, final_step=step)
    result.update(states_emitted=last - first + 1)
    result["final_state"] = {"u": uf, "v": vf, "head": af, **terminal}
    return result
