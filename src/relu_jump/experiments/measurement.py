"""Measure Hessian jumps over consecutive training steps on a fixed test panel.

Rank eligible events before differentiation. Each selected event keeps its rank
and records either a measurement or the reason it failed.
"""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction

# isort: split
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from relu_jump.archive.bundles import BINDING, recorded_event
from relu_jump.archive.files import digest, encode, file_sha, store_new
from relu_jump.archive.identity import new_directory
from relu_jump.archive.storage import verify_blocks, write_blocks

# isort: split
from relu_jump.events import detection as events
from relu_jump.events import schema
from relu_jump.hessian import bridge, metrics
from relu_jump.hessian.numeric import NumericalUnresolved

FORMAT = "relu-jump.c5-measure/1"
type State = tuple[Tensor, Tensor, Tensor, str]
type Row = dict[str, Any]
type States = Mapping[int, State]
type Records = dict[schema.EventID, schema.EventRecord]

_PROVENANCE = {"dataset_sha256", "protocol_sha256", "config_sha256", "source_sha256"}
_PROVENANCE.update({"lock_sha256", "python_version", "torch_version", "namespace"})
_REPORTS = ("law.jsonl", "law-summary.json", "summary.json")
_TABLES = {"scope.json", "candidates.jsonl", "events.jsonl", *_REPORTS}


def _settings(name, config, provenance):
    """Validate diagnostic provenance, cohort, and preassigned per-seed event cap."""
    cohort, selection = config["cohorts"][name], config["selection"]
    error = "expected registered cohort, test split and per-example cross_entropy"
    if config["phase"] != "confirm" or config["training"]["loss"] != "cross_entropy":
        raise ValueError(error)

    if cohort["event_dataset"] != name or cohort["event_split"] != "test":
        raise ValueError(error)

    ns = provenance.get("namespace")
    if not isinstance(ns, str) or not ns.strip() or set(provenance) != _PROVENANCE:
        raise ValueError("missing or unexpected registered provenance fields")

    cap = selection["max_per_seed"]
    if type(cap) is not int or not 0 <= cap <= 12:
        raise ValueError("invalid registered selection cap (maximum 12 per seed)")

    n, m, p, classes = cohort["widths"]
    if not all(type(d) is int and d > 0 for d in (n, m, p, classes)):
        raise ValueError("invalid cohort widths")
    return cohort, selection


def _validate_panel(ids, x, y, size, width, classes):
    """Require distinct fixed probe IDs and finite CPU FP64 rows with valid labels."""
    valid = type(ids) is tuple and ids and len(ids) == size
    distinct = valid and len(set(ids)) == size
    if not distinct or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("incomplete or duplicate probe IDs")

    shapes = x.shape == (size, width) and y.shape == (size,)
    types = x.dtype == torch.float64 and y.dtype == torch.long
    dense = all(t.device.type == "cpu" and t.layout == torch.strided for t in (x, y))

    error = "invalid fixed CPU FP64 probe or CE label"
    if not (shapes and types and dense):
        raise ValueError(error)
    if not torch.isfinite(x).all() or not ((0 <= y) & (y < classes)).all():
        raise ValueError(error)


def _endpoint(tensor: Tensor, shape: tuple[int, ...]) -> None:
    """Require finite dense CPU FP64 endpoints with the expected augmented axes."""
    valid = tensor.shape == shape and tensor.dtype == torch.float64
    dense = tensor.device.type == "cpu" and tensor.layout == torch.strided
    if not valid or not dense or not torch.isfinite(tensor).all():
        raise ValueError("invalid FP64 augmented endpoint matrices")


def _endpoints(states, seed, updates, coords, head_shape):
    """Bind all consecutive optimizer endpoints to their native array identities."""
    steps = sorted(states)
    error = "expected complete consecutive absolute optimizer steps"
    if type(seed) is not int or seed < 0 or len(steps) < 2 or steps[0] < 0:
        raise ValueError(error)

    if not all(type(i) is int for i in steps):
        raise ValueError(error)
    if steps != list(range(steps[0], steps[0] + updates + 1)):
        raise ValueError(error)

    for step in steps:
        u, v, head, sha = states[step]
        _endpoint(u, coords.u_shape)
        _endpoint(v, coords.v_shape)
        _endpoint(head, head_shape)

        identity = schema.arrays_sha(u, v, head)
        yield dict(step=step, checkpoint_sha256=sha, uv_head_sha256=identity)


def _scope(
    name: str, seed: int, config: Row,
    probe_x: Tensor, probe_y: Tensor, probe_ids: tuple[int, ...],
    states: Mapping[int, State], provenance: dict[str, str],
) -> tuple[Row, schema.Coordinates]:  # fmt: skip
    """Bind every example and endpoint, including those outside the selected events."""

    cohort, selection = _settings(name, config, provenance)
    n, m, p, classes = cohort["widths"]
    size = selection["first_test_examples"]
    _validate_panel(probe_ids, probe_x, probe_y, size, n, classes)

    coords = schema.Coordinates.row_major((m, n + 1), (p, m + 1))
    steps = selection["consecutive_updates"]
    endpoints = list(_endpoints(states, seed, steps, coords, (classes, p + 1)))

    scope: Row = dict(format=FORMAT, phase=config["phase"], dataset=name, seed=seed)
    scope.update(split=cohort["event_split"], loss=config["training"]["loss"])
    scope.update(provenance=provenance, parsed_config_sha256=digest(encode(config)))
    scope.update(coordinates=asdict(coords), orientation="active-minus-inactive")
    scope.update(search=config["search"], measurement=config["measurement"])

    examples = zip(probe_ids, probe_x, probe_y, strict=True)
    probe = [
        dict(example=i, label=y.item(), x_sha256=schema.arrays_sha(x))
        for i, x, y in examples
    ]

    scope.update(selection=selection, states=endpoints, probe=probe)
    return scope, coords


def _time(t: schema.ExactTime) -> Row:
    """Encode the exact root as a rational number or a quadratic surd."""
    if isinstance(t, Fraction):
        return {"rational": str(t)}
    return {"center": str(t.center), "radical": str(t.radical), "side": t.side}


def _geometry(scan: events.SegmentResult) -> Row:
    """Serialize all detected roots, issues, and branch data for one segment."""
    roots = []
    for r in scan.roots:
        location = dict(layer=r.layer, neuron=r.neuron, fraction=r.fraction)
        roots.append(dict(**location, kind=r.kind, exact_time=_time(r.exact_time)))

    row: Row = dict(status=scan.status, reasons=scan.reasons, roots=roots)
    row["issues"] = [asdict(i) for i in scan.issues]
    row["branches"] = None if scan.branches is None else asdict(scan.branches)
    row["segment_arrays_sha256"] = scan.segment_arrays_sha256
    return row


def _scan(
    scope: Row, coordinates: schema.Coordinates, probe_x: Tensor, states: States
) -> tuple[list[Row], Records]:
    """Keep the search log for every segment and the exact records for eligible ones."""

    search = schema.SearchTolerances(**scope["search"])
    measurement = schema.MeasurementTolerances(**scope["measurement"])
    fields = {k: v for k, v in scope["provenance"].items() if k != "namespace"}
    run = scope["dataset"], scope["split"], scope["seed"]

    candidates, records = [], {}
    for before, after in pairwise(sorted(states)):
        u0, v0, _, sha0 = states[before]
        u1, v1, _, sha1 = states[after]

        prov = schema.Provenance(
            **fields, snapshot_before_sha256=sha0, snapshot_after_sha256=sha1
        )
        options = dict(provenance=prov, phase=scope["phase"], measurement=measurement)

        for probe, x in zip(scope["probe"], probe_x, strict=True):
            segment = schema.SegmentID(*run, probe["example"], before, after)
            scan = events.scan_segment(x, u0, v0, u1, v1, tolerances=search)
            if scan.coordinates != coordinates or scan.tolerances != search:
                raise ValueError("scan coordinates/search mismatch")

            key = None
            if scan.status == "eligible":
                common = replace(scan, coordinates=coordinates)
                record = common.to_record(segment, **options)
                records[record.event_id] = record

                key = record.event_id.key

            row = dict(segment=asdict(segment), geometry=_geometry(scan))
            candidates.append(dict(**row, event_key=key, selection_rank=None))
    return candidates, records


def _unresolved(k: int, reason: str) -> Row:
    """Preserve a selected event's numerical refusal in every diagnostic metric."""
    result: Row = dict(t1_status="unresolved", t2_status="unresolved", k=k, alpha=None)
    result.update(t1={"reason": reason}, t2={"reason": reason})
    result.update(eta_status="unresolved", eta_f=None, eta={"reason": reason})

    result["directed"] = dict(
        update_status="unresolved", update_value=None, reason=reason
    )
    return result


@dataclass(frozen=True)
class _Window:
    """Fixed probes and consecutive checkpoints used after event selection."""

    x: Tensor
    y: Tensor
    ids: tuple[int, ...]

    states: States

    def measure(self, record, rank, index, out, scope_sha) -> Row:
        """Record the measured blocks or the numerical failure at this rank."""
        segment = record.event_id.segment
        u0, v0, head0, _ = self.states[segment.step_before]
        u1, v1, head1, _ = self.states[segment.step_after]
        x, label = self.x[index], self.y[index].item()

        target = torch.tensor([label], dtype=torch.long, device="cpu")

        def loss(z: Tensor) -> Tensor:
            """Evaluate this probe's cross-entropy on a single class-logit vector."""
            return cross_entropy(z.unsqueeze(0), target)

        k = sum(record.branches.u_mask)
        row: Row = dict(event_key=record.event_id.key, selection_rank=rank, label=label)
        row.update(
            record=record.to_dict(), loss="cross_entropy", scope_sha256=scope_sha
        )

        try:
            result = bridge.measure_event(x, u0, v0, head0, u1, v1, head1, record, loss)
        except bridge.PredictionUnresolved as exc:
            # Both direct branches are available for the norm ratio.
            b, p, diagnostics = exc.reference, None, exc.diagnostics
            row.update(status="unresolved", stage="prediction", reason=str(exc))

        except NumericalUnresolved as exc:
            row.update(status="unresolved", stage="measure_event", reason=str(exc))
            row.update(blocks=None, diagnostics=None, metrics=_unresolved(k, str(exc)))
            return row

        else:
            b, p = result.reference, result.prediction
            diagnostics = result.diagnostics
            row.update(status="measured", stage="complete", reason=None)

        row["diagnostics"] = diagnostics
        row["blocks"] = write_blocks(out, record.event_id.key, b, p)

        row["metrics"] = metrics.event_metrics(
            b, p, k, u1 - u0, v1 - v0, record.measurement, x=x
        )
        return row


def _law(row: Row) -> Row:
    """Extract the spectral checks for one selected event."""
    keys: tuple[str, ...] = ("event_key", "selection_rank", "scope_sha256", "label")
    keys += ("status", "stage", "reason")
    event = {k: row[k] for k in keys}

    event.update({k: row["record"][k] for k in ("event_id", "direction")})
    event["reference_admitted"] = row["blocks"] is not None

    metrics_keys = ("t1_status", "t2_status", "k", "alpha", "t1", "t2")
    event.update({k: row["metrics"][k] for k in metrics_keys})
    return event


def _file_match(original: Path, out: Path, name: str) -> None:
    """Reject missing, linked, or byte-different independent replay files."""
    path = original / name
    regular = not path.is_symlink() and path.is_file()
    if not regular or file_sha(path) != file_sha(out / name):
        raise ValueError(f"independent replay mismatch: {name}")


def _semantic(row: Row) -> Row:
    """Exclude container-byte hashes when comparing decoded block semantics."""
    blocks = row["blocks"]
    if blocks is None:
        return row

    content = {k: v for k, v in blocks.items() if k != "file_sha256"}
    return {**row, "blocks": content}


def _compare_event(original: Path, out: Path, saved: Row, fresh: Row) -> None:
    """Authenticate both block archives and compare their signed matrix records."""
    # The same signed tensors can have different ZIP headers.
    for root, row in ((original, saved), (out, fresh)):
        if row["blocks"] is not None:
            verify_blocks(root, fresh["event_key"], row["blocks"])

    if encode(_semantic(saved)) != encode(_semantic(fresh)):
        raise ValueError(f"independent replay mismatch: event {fresh['event_key']}")


def _check_journal(original: Path, out: Path, blocks: set[str]) -> None:
    """Require the exact output inventory and one matching record at every rank."""
    actual = {p.relative_to(original).as_posix() for p in original.rglob("*")}
    folder = original / "blocks"
    journal = original / "events.jsonl"

    valid = actual == _TABLES | blocks | {"blocks"}
    valid = valid and not folder.is_symlink() and folder.is_dir()
    if not valid or not journal.is_file() or journal.is_symlink():
        raise ValueError("replay measurement inventory mismatch")

    with journal.open("rb") as old, (out / journal.name).open("rb") as fresh:
        for line in fresh:
            other = old.readline()
            if not other:
                raise ValueError("replay missing selected event")

            saved = json.loads(other)
            if encode(saved) != other:
                raise ValueError("replay event encoding mismatch")
            _compare_event(original, out, saved, json.loads(line))

        if old.readline():
            raise ValueError("replay unexpected selected event")


def _verify(original, out, summary, blocks):
    """Verify replay frames and signed blocks, then seal a verification receipt."""
    _check_journal(original, out, blocks)
    for part in _REPORTS:
        _file_match(original, out, part)

    fields = ("format", "namespace", "scope_sha256", "counts")
    receipt = {k: summary[k] for k in fields}
    receipt.update(
        status="verified", verified=True, signed_archives_checked=len(blocks)
    )

    receipt["original"] = {p: file_sha(original / p) for p in sorted(_TABLES)}
    receipt["recomputed"] = {p: file_sha(out / p) for p in sorted(_TABLES)}
    store_new(out / "verification.json", encode(receipt))
    return receipt


def _select(scope, coords, window, out):
    """Rank eligible geometry once and record every segment before measurement."""
    candidates, records = _scan(scope, coords, window.x, window.states)

    opts = scope["selection"]
    selected = events.rank_for_seed(
        records.keys(), salt=opts["hash_salt"], limit=opts["max_per_seed"]
    )

    ranks = {e.key: n for n, e in enumerate(selected, start=1)}
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()

    with (out / "candidates.jsonl").open("xb") as stream:
        for candidate in candidates:
            candidate["selection_rank"] = ranks.get(candidate["event_key"])
            statuses[candidate["geometry"]["status"]] += 1
            reasons.update(candidate["geometry"]["reasons"])

            stream.write(encode(candidate))

    counts = dict(scanned=len(candidates), eligible=len(records))
    counts.update(selected=len(selected), measured=0)
    scan = dict(scan_status=dict(statuses), scan_reasons=dict(reasons), counts=counts)
    return [records[e] for e in selected], scan


def _write_events(window, selected, out, audit):
    """Measure each selected rank, retaining refusals and separate metric counts."""
    keys = ("t1_status", "t2_status")
    audit.update({k: dict.fromkeys(("pass", "fail", "unresolved"), 0) for k in keys})
    eta = dict.fromkeys(("resolved", "undefined", "unresolved"), 0)
    blocks = set()

    positions = {i: j for j, i in enumerate(window.ids)}
    journal = out / "events.jsonl"
    equations = out / "law.jsonl"

    with journal.open("xb") as stream, equations.open("xb") as law:
        for rank, record in enumerate(selected, 1):
            index = positions[record.event_id.segment.example]
            row = window.measure(record, rank, index, out, audit["scope_sha256"])

            saved = recorded_event(row) if audit["namespace"] == BINDING else row
            stream.write(encode(saved))
            law.write(encode(_law(saved)))

            for key in keys:
                audit[key][row["metrics"][key]] += 1
            eta[row["metrics"]["eta_status"]] += 1

            if row["blocks"] is not None:
                blocks.add(row["blocks"]["path"])
                audit["counts"]["measured"] += 1

    store_new(out / "law-summary.json", encode(audit))
    summary = {**audit, "eta_status": eta}
    store_new(out / "summary.json", encode(summary))
    return summary, blocks


def _run(window, name, seed, config, provenance, out, original=None):
    """Bind a new measurement run, fix selection, and optionally verify its replay."""
    if original is not None and (
        original.is_symlink() or out.resolve().is_relative_to(original.resolve())
    ):
        raise ValueError("replay output must not alter original")

    new_directory(out)
    (out / "blocks").mkdir()
    if torch.get_num_threads() != 1:
        raise ValueError("Measurement requires one CPU thread")

    scope, coords = _scope(
        name, seed, config, window.x, window.y, window.ids, window.states, provenance
    )
    raw = encode(scope)
    store_new(out / "scope.json", raw)

    if original is not None:
        _file_match(original, out, "scope.json")
    selected, scan = _select(scope, coords, window, out)
    if original is not None:
        _file_match(original, out, "candidates.jsonl")

    audit = dict(
        format=FORMAT, namespace=provenance["namespace"], scope_sha256=digest(raw)
    )
    audit.update(dataset=name, seed=seed, **scan)
    summary, blocks = _write_events(window, selected, out, audit)

    if original is None:
        return summary
    return _verify(original, out, summary, blocks)


def measure_seed(
    *, name: str, seed: int, config: dict[str, Any],
    probe_x: Tensor, probe_y: Tensor, probe_ids: tuple[int, ...],
    states: Mapping[int, State], provenance: dict[str, str], out: Path,
) -> dict[str, Any]:  # fmt: skip
    """Scan a fixed observation window and write one record per selected switch."""

    window = _Window(probe_x, probe_y, probe_ids, states)
    return _run(window, name, seed, config, provenance, out)


def replay_seed(
    *, original: Path, out: Path, name: str, seed: int, config: dict[str, Any],
    probe_x: Tensor, probe_y: Tensor, probe_ids: tuple[int, ...],
    states: Mapping[int, State], provenance: dict[str, str],
) -> dict[str, Any]:  # fmt: skip
    """Repeat selection and measurement and compare signed blocks at each rank."""

    window = _Window(probe_x, probe_y, probe_ids, states)
    return _run(window, name, seed, config, provenance, out, original)
