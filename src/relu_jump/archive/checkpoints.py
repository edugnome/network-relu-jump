"""Save diagnostic examples and training states for exact replay.

Each endpoint contains the run identity, completed step, affine matrices U, V and
A with biases last, and replay_state. The latter holds Adam moments, epoch,
permutation, next offset and the two random generator states.

Each run pairs 32 fixed examples with 65 checkpoints spanning 64 updates. Verify
the file inventory before loading any tensors.
"""

import io
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from relu_jump.archive.files import digest, encode, file_sha, member, store_new

type State = tuple[Tensor, Tensor, Tensor, str]


def _json(path: Path, obj: object) -> None:
    """Create a new JSON record atomically in canonical form."""
    store_new(path, encode(obj))


def index(directory: Path, omit: str = "") -> dict[str, str]:
    """Hash all regular files in sorted path order, rejecting symlinks and special
    files.
    """
    found = {}
    for path in sorted(directory.rglob("*")):
        rel = path.relative_to(directory).as_posix()

        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"unexpected bundle entry: {rel}")

        if path.is_file() and rel != omit:
            found[rel] = file_sha(path)

    return found


def archive(path: Path, obj: dict[str, Any]) -> None:
    """Serialize a state dictionary and publish its complete bytes exclusively."""
    buf = io.BytesIO()
    torch.save(obj, buf)
    store_new(path, buf.getvalue())


def load(path: Path) -> dict[str, Any]:
    """Load a verified checkpoint on the CPU in weights-only mode.

    The caller must check the file digest before calling this function.
    """
    return torch.load(path, map_location="cpu", weights_only=True)


def layout(first: int, last: int) -> dict[str, Any]:
    """Name probe, inclusive endpoint window and measurement records for one run."""
    result: dict[str, Any] = dict(probe="probe.pt", training="training.json")
    result["endpoints"] = {
        str(step): f"endpoints/{step}.pt" for step in range(first, last + 1)
    }

    result.update(
        candidates="measurement/candidates.jsonl",
        events="measurement/events.jsonl",
        summary="measurement/summary.json",
    )

    result.update(
        scope="measurement/scope.json",
        law="measurement/law.jsonl",
        law_summary="measurement/law-summary.json",
    )

    return result


def window(data: Any, config: dict[str, Any]) -> tuple[int, int, int]:
    """Return first/last observed completed-update steps and total training steps.

    A final partial minibatch counts as an update. The inclusive endpoint window
    starts after the configured complete epochs; full training can continue past it.
    """
    bs = config["training"]["batch_size"]
    per_epoch = (len(data.train_x) + bs - 1) // bs
    first = config["selection"]["after_complete_epochs"] * per_epoch

    return (
        first,
        first + config["selection"]["consecutive_updates"],
        per_epoch * config["training"]["epochs"],
    )


def _valid_weight(tensor: Tensor, inputs: int, outputs: int) -> bool:
    """Require finite, detached CPU FP64 weights with a final bias column."""
    if not isinstance(tensor, Tensor) or tensor.shape != (outputs, inputs + 1):
        return False

    if tensor.dtype != torch.float64 or tensor.device.type != "cpu":
        return False

    return not tensor.requires_grad and bool(torch.isfinite(tensor).all())


def validate_weights(weights: tuple[Tensor, ...], widths: tuple[int, ...]) -> None:
    """Validate each affine layer against consecutive configured input/output widths."""
    for tensor, inputs, outputs in zip(weights, widths[:-1], widths[1:], strict=True):
        if not _valid_weight(tensor, inputs, outputs):
            raise ValueError("bad endpoint tensor")


def _valid_epoch_state(state: dict[str, Any], step: int) -> bool:
    """Check the step, epoch, offset and generator state formats.

    Epoch and offset must be nonnegative integers. The permutation uses
    torch.long and each generator state is a nonempty byte vector.
    """
    if state["step"] != step or type(state["epoch"]) is not int or state["epoch"] < 0:
        return False

    if type(state["next_offset"]) is not int or state["next_offset"] < 0:
        return False

    if state["permutation"].dtype != torch.long:
        return False

    return all(
        state[key].dtype == torch.uint8 and state[key].ndim == 1 and state[key].numel()
        for key in ("torch_rng_state", "shuffle_rng_state")
    )


def _valid_moments(state: dict[str, Any], step: int) -> bool:
    """Require each stored Adam entry to contain both moments at the requested step."""
    return all(
        moment["step"].item() == step and "exp_avg" in moment and "exp_avg_sq" in moment
        for moment in state.values()
    )


def validate_replay_state(state: dict[str, Any], step: int) -> None:
    """Check the structure of the training checkpoint.

    Adam uses one group of six distinct parameters. After the first update each
    parameter has both moments and the recorded step number.
    """
    if not _valid_epoch_state(state, step):
        raise ValueError("incomplete epoch/shuffle/RNG checkpoint")

    opt = state["optimizer"]
    params = opt["param_groups"][0]["params"]
    valid = len(opt["param_groups"]) == 1 and len(set(params)) == 6
    valid = valid and not (step and set(opt["state"]) != set(params))
    valid = valid and _valid_moments(opt["state"], step)

    if not valid:
        raise ValueError("incomplete Adam checkpoint")


def _same_tensor(stored: Tensor, expected: Tensor) -> bool:
    """Compare tensor shape, dtype and bytes, preserving the distinction of signed
    zero.
    """
    if stored.dtype != expected.dtype or stored.shape != expected.shape:
        return False

    return torch.equal(
        stored.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _check_probe(probe: dict[str, Any], ident: dict[str, Any], data: Any) -> None:
    """Require sealed probe identity, example order and exact preprocessed tensor
    bits.
    """
    valid = probe["identity"] == ident and tuple(probe["ids"]) == data.probe_ids

    valid = valid and all(
        _same_tensor(probe[key], expected)
        for key, expected in [("x", data.probe_x), ("y", data.probe_y)]
    )

    if not valid:
        raise ValueError("probe no longer matches sealed input and preprocessing")


def _endpoint(path: Path, key: str, ident: dict[str, Any], widths: tuple[int, ...]):
    """Validate endpoint identity, step, replay metadata and affine weights.

    Return (U, V, A, file_sha256). File authentication belongs to the caller before
    this function loads the state; the returned digest identifies the on-disk file.
    """
    endpoint = load(path)
    valid = endpoint["identity"] == ident and endpoint["step"] == int(key)
    if not valid or not endpoint["replay_state"]:
        raise ValueError("checkpoint identity mismatch or absent optimizer/RNG state")

    validate_replay_state(endpoint["replay_state"], int(key))
    u, v, a = endpoint["U"], endpoint["V"], endpoint["A"]
    validate_weights((u, v, a), widths)
    return u, v, a, file_sha(path)


def materialize(directory, outputs, ident, data, widths) -> dict[int, State]:
    """Load ordered (U, V, A, file_sha256) states from a verified run.

    Both the initial measurement and replay read the saved tensors. Check the
    probe order and feature bytes before validating the endpoints.
    """
    probe = load(member(directory, outputs["probe"]))
    _check_probe(probe, ident, data)
    states = {}

    for key, rel in outputs["endpoints"].items():
        path = member(directory, rel)
        states[int(key)] = _endpoint(path, key, ident, widths)

    return states


def rows(file: Path) -> int:
    """Count rows in the measurement file."""
    with file.open("rb") as stream:
        return sum(1 for _ in stream)


def save_probe(out, outputs, ident, data):
    """Persist the probe identity, ordered example IDs and preprocessed tensor
    values.
    """
    archive(
        out / outputs["probe"],
        dict(identity=ident, ids=data.probe_ids, x=data.probe_x, y=data.probe_y),
    )


def _training_summary(cfg, first, last, saved, total):
    """Describe the observation window separately from completion of full training."""
    summary = dict(epochs_completed=cfg["training"]["epochs"])
    summary.update(first_step=first, last_step=last, states_emitted=saved)
    summary.update(final_step=total, steps_per_epoch=total // cfg["training"]["epochs"])
    return summary


def train_window(out, outputs, ident, data, cfg, trainer):
    """Save both endpoints of every update in the observation window.

    The trainer supplies consecutive snapshots with detached CPU FP64 weights and
    replay state. Write the training summary once the final epoch and the full
    observation window are complete.
    """
    first, last, total = window(data, cfg)
    widths = tuple(cfg["cohorts"][ident["cohort"]]["widths"])
    saved = 0

    def snapshot(
        step: int, u: Tensor, v: Tensor, a: Tensor, replay_state: dict[str, Any]
    ) -> None:
        """Save the next checkpoint in the observation window."""
        nonlocal saved

        valid = type(step) is int and step == first + saved and step <= last
        if not valid or not replay_state:
            raise ValueError("out-of-order or incomplete training callback")

        validate_weights((u, v, a), widths)
        archive(
            out / outputs["endpoints"][str(step)],
            dict(identity=ident, step=step, U=u, V=v, A=a, replay_state=replay_state),
        )

        saved += 1

    training = trainer.train_window(
        data, widths=widths, seed=ident["seed"], config=cfg, on_state=snapshot
    )
    if saved != last - first + 1:
        raise ValueError("incomplete endpoint window")

    expected_training = _training_summary(cfg, first, last, saved, total)
    if any(training.get(key) != value for key, value in expected_training.items()):
        raise ValueError("trainer did not complete the fixed full trajectory")

    _json(out / outputs["training"], expected_training)
    return saved


def _measurement_counts(out, outputs, data, cfg, saved, first, last):
    """Reconcile saved states and candidate/event counts with the law accounting."""

    counts = dict(
        saved_states=saved,
        candidate_rows=rows(out / outputs["candidates"]),
        selected_rows=rows(out / outputs["events"]),
    )

    valid = counts["candidate_rows"] == (last - first) * len(data.probe_ids)
    if not valid or counts["selected_rows"] > cfg["selection"]["max_per_seed"]:
        raise ValueError("incomplete measurement or invalid selection volume")

    law_summary = json.loads((out / outputs["law_summary"]).read_bytes())
    mc = law_summary["counts"]
    valid = counts["candidate_rows"] == mc["scanned"]
    valid = valid and counts["selected_rows"] == mc["selected"]

    valid = (
        valid
        and 0 <= mc["measured"] <= mc["selected"] <= mc["eligible"] <= mc["scanned"]
    )

    if not valid:
        raise ValueError("measurement counters disagree with published rows")

    return counts


def seal_run(out, outputs, ident, data, cfg, saved, provenance):
    """Seal a diagnostic run after reconciling saved states and measurement counts.

    Publish the canonical manifest last, binding identity, provenance, inclusive
    window, full training length, output paths and every pre-manifest file digest.
    Return the reconciled counts and the manifest's physical digest.
    """
    first, last, total = window(data, cfg)
    counts = _measurement_counts(out, outputs, data, cfg, saved, first, last)
    for rel in (outputs["law"], outputs["summary"], outputs["scope"]):
        member(out, rel)

    manifest = dict(format="relu-jump.c5-seed/1", **ident)
    manifest.update(provenance=provenance, counts=counts, window=[first, last])
    manifest.update(expected_final_step=total, outputs=outputs, files=index(out))
    raw = encode(manifest)
    store_new(out / "manifest.json", raw)

    return counts, digest(raw)
