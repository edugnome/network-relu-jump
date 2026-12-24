"""Measure and independently replay fixed numeric ReLU endpoint controls.

Geometry is scanned before ranking and measurement. Replay authenticates all
inputs, then repeats the scan and full AD calculation from decoded endpoints.
"""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction

# isort: split
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from relu_jump.archive import identity as archive
from relu_jump.diagnostics import cases as controls
from relu_jump.events.detection import SegmentResult, scan_segment
from relu_jump.events.schema import EventRecord, ExactTime, Provenance
from relu_jump.hessian.numeric import NumericalUnresolved

FORMAT = "relu-jump.smoke/1"
RESULTS = ("candidates.json", "events.json", "summary.json")


def _time(t: ExactTime) -> dict[str, Any]:
    """Preserve the rational or quadratic form of an event time in JSON."""
    if isinstance(t, Fraction):
        return {"rational": str(t)}
    return {"center": str(t.center), "radical": str(t.radical), "side": t.side}


def _geometry(s: SegmentResult) -> dict[str, Any]:
    """Serialize the complete scan outcome, branch masks and parameter coordinates."""
    result: dict[str, Any] = {"status": s.status, "reasons": s.reasons}
    result["issues"] = [asdict(i) for i in s.issues]

    result["roots"] = [
        {**asdict(r), "exact_time": _time(r.exact_time)} for r in s.roots
    ]

    result["branches"] = None if s.branches is None else asdict(s.branches)
    result["coordinates"] = asdict(s.coordinates)
    result["segment_arrays_sha256"] = s.segment_arrays_sha256

    return result


def _study_files(
    root: Path, raw: bytes, policy: controls.SmokeConfig
) -> dict[str, bytes]:
    """Capture configuration, protocol and source identities used by a smoke study."""

    files = {
        "config.toml": raw,
        "protocol.md": (root / policy.protocol_path).read_bytes(),
    }

    files["pyproject.toml"] = (root / "pyproject.toml").read_bytes()
    files["sources.json"] = archive.encode(archive.source_hashes(root))
    return files


def _study_identity(
    files: dict[str, bytes], policy: controls.SmokeConfig
) -> dict[str, Any]:
    """Bind the fixed policy and runtime to their configuration and source digests."""

    identity: dict[str, Any] = {
        "format": FORMAT,
        "phase": "pilot",
        "mode": "synthetic_smoke",
    }

    identity["protocol_path"] = policy.protocol_path
    identity["runtime"] = archive.runtime_identity()

    identity["config_sha256"] = archive.digest(files["config.toml"])
    identity["protocol_sha256"] = archive.digest(files["protocol.md"])
    identity["source_sha256"] = archive.digest(files["sources.json"])
    identity["lock_sha256"] = archive.digest(files["pyproject.toml"])
    return identity


@dataclass
class Study:
    """Hold smoke policies, authenticated source bytes and their study namespace."""

    policy: controls.SmokeConfig
    identity: dict[str, Any]
    files: dict[str, bytes]

    namespace: str
    root: Path
    config: Path

    @classmethod
    def open(cls, config: Path, source_root: Path | None = None) -> "Study":
        """Resolve the source snapshot and bind its bytes to the parsed smoke policy."""
        config = config.resolve(strict=True)
        raw = config.read_bytes()
        policy = controls.SmokeConfig.parse(raw)

        root = (source_root or (config.parent / policy.source_root)).resolve(
            strict=True
        )

        files = _study_files(root, raw, policy)
        identity = _study_identity(files, policy)
        namespace = archive.digest(archive.encode(identity))
        return cls(policy, identity, files, namespace, root, config)


def _path(case: str, part: str) -> str:
    """Locate one case's example or endpoint context in a result bundle."""
    return f"contexts/{case}/{part}.json"


def _contexts(cases: dict[str, controls.Case]) -> dict[str, bytes]:
    """Encode every control's primary arrays independently of measurement results."""

    return {
        _path(name, part): archive.encode(data)
        for name, case in cases.items()
        for part, data in case.primary().items()
    }


def _provenance(study: Study, name: str, primary: dict[str, bytes]) -> Provenance:
    """Bind case data, source configuration and runtime to event provenance."""
    i = study.identity
    example = archive.digest(primary[_path(name, "example")])
    before = archive.digest(primary[_path(name, "before")])
    after = archive.digest(primary[_path(name, "after")])

    protocol, config = i["protocol_sha256"], i["config_sha256"]
    source, lock = i["source_sha256"], i["lock_sha256"]

    python, torch_version = (
        i["runtime"]["python_version"],
        i["runtime"]["torch_version"],
    )

    return Provenance(
        example, before, after, protocol, config, source, lock, python, torch_version
    )


def _unresolved_measurement(exc: NumericalUnresolved) -> dict[str, Any]:
    """Record the numerical failure with missing blocks and ratio."""
    metrics: dict[str, Any] = {"t1_status": "unresolved", "t2_status": "unresolved"}
    metrics.update(eta_status="unresolved", eta_f=None)
    outcome = {"status": "unresolved", "stage": "measure_event", "reason": str(exc)}
    return {**outcome, "metrics": metrics, "blocks": None}


def _measurement(case: controls.Case, r: EventRecord) -> dict[str, Any]:
    """Keep direct blocks when only prediction fails; local metrics remain usable."""
    from relu_jump.hessian.bridge import PredictionUnresolved, measure_event
    from relu_jump.hessian.metrics import event_metrics

    target = torch.tensor([case.label], dtype=torch.long, device="cpu")

    def loss(z: Tensor) -> Tensor:
        """Evaluate the control's fixed-label CE loss on one logit vector."""
        return cross_entropy(z.unsqueeze(0), target)

    try:
        m = measure_event(
            case.x, case.u0, case.v0, case.head0, case.u1, case.v1, case.head1, r, loss
        )

    except PredictionUnresolved as exc:
        b, p, diagnostics = exc.reference, None, exc.diagnostics
        outcome = {"status": "unresolved", "stage": "prediction", "reason": str(exc)}
    except NumericalUnresolved as exc:
        return _unresolved_measurement(exc)

    else:
        b, p, diagnostics = m.reference, m.prediction, m.diagnostics
        outcome = {"status": "measured"}

    matrices: dict[str, Tensor | None] = {
        "h_active": b.active.h_uv,
        "h_inactive": b.inactive.h_uv,
    }
    matrices.update(g_active=b.active.g_uv, g_inactive=b.inactive.g_uv)

    matrices.update(delta_h=b.delta_h, delta_g=b.delta_g, residual=b.residual)
    matrices["predicted_alpha"] = None if p is None else p.alpha
    matrices["predicted_residual"] = None if p is None else p.residual
    matrices["predicted_h_bw"] = None if p is None else p.delta_h_bw
    matrices["predicted_g_bw"] = None if p is None else p.delta_g_bw

    blocks = {
        k: None if a is None else controls.tensor_json(a) for k, a in matrices.items()
    }

    # The Frobenius ratio depends on the two directly differentiated branches.
    active_count = sum(r.branches.u_mask)
    du, dv = case.u1 - case.u0, case.v1 - case.v0
    metrics = event_metrics(b, p, active_count, du, dv, r.measurement, x=case.x)
    return {**outcome, "diagnostics": diagnostics, "blocks": blocks, "metrics": metrics}


def _candidate(
    study: Study, name: str, case: controls.Case, prov: Provenance, s: SegmentResult
) -> dict[str, Any]:
    """Record scanned geometry and context before any selection rank is assigned."""

    row: dict[str, Any] = {
        "case": name,
        "namespace": study.namespace,
        "segment": asdict(case.segment),
    }

    row.update(loss=controls.LOSS, label=case.label)

    row["context"] = {k: _path(name, k) for k in ("example", "before", "after")}
    row["provenance"] = asdict(prov)
    row["geometry"] = _geometry(s)
    row["event_key"], row["selection_rank"] = None, None
    return row


def _scan(
    study: Study, cases: dict[str, controls.Case], primary: dict[str, bytes]
) -> tuple[list[dict[str, Any]], dict[str, EventRecord]]:
    """Scan all controls before applying the common premeasurement hash cap."""
    candidates: list[dict[str, Any]] = []
    records: dict[str, EventRecord] = {}

    for name, case in cases.items():
        s = scan_segment(
            case.x, case.u0, case.v0, case.u1, case.v1, tolerances=study.policy.search
        )

        prov = _provenance(study, name, primary)
        row = _candidate(study, name, case, prov, s)

        mt = study.policy.measurement

        if s.status == "eligible":
            r = s.to_record(
                case.segment, provenance=prov, phase="pilot", measurement=mt
            )

            records[name], row["event_key"] = r, r.event_id.key

        candidates.append(row)

    ranks = controls.rank_groups(
        ((controls.LOSS, cases[n].label, r.event_id) for n, r in records.items()),
        salt=study.policy.salt,
        limit=study.policy.limit,
    )

    for row in candidates:
        row["selection_rank"] = ranks.get(row["event_key"])
    return candidates, records


def _empty_counts() -> Counter[str]:
    """Initialize geometry, selection, measurement and eta-status counts separately."""
    counts = dict.fromkeys(("scanned", "eligible", "selected", "measured"), 0)
    counts.update(dict.fromkeys(("eta_resolved", "eta_undefined", "eta_unresolved"), 0))
    return Counter(counts)


def _measure_candidate(row, case, record, count) -> dict[str, Any]:
    """Measure one selected control while counting block availability and eta status."""
    count["selected"] += 1
    outcome = _measurement(case, record)
    count["measured"] += int(outcome["blocks"] is not None)
    count["eta_" + outcome["metrics"]["eta_status"]] += 1

    event = {
        "case": row["case"],
        "namespace": row["namespace"],
        "context": row["context"],
    }

    event.update(selection_rank=row["selection_rank"], event_key=record.event_id.key)
    event.update(geometry_record=record.to_dict(), measurement=outcome)

    return event


def _summary(
    study: Study, counts: dict[tuple[str, str, int, str, int], Counter[str]]
) -> dict[str, Any]:
    """Summarize control outcomes by dataset, split, seed, loss and label."""

    groups = []
    for (d, s, seed, loss, label), count in sorted(counts.items()):
        group = {"dataset": d, "split": s, "seed": seed}
        group.update(loss=loss, label=label, counts=count)
        groups.append(group)

    summary = {"namespace": study.namespace, "phase": "pilot", "groups": groups}
    return {**summary, "h1": "not_applicable"}


def _compute(study, cases, primary, *, expected_candidates=None) -> dict[str, bytes]:
    """Rescan and measure endpoints, requiring any supplied candidate bytes to match."""
    candidates, records = _scan(study, cases, primary)
    inventory = archive.encode(candidates)

    if expected_candidates is not None and inventory != expected_candidates:
        raise ValueError(
            "independent scan disagrees with recorded geometry or selection"
        )

    events = []
    counts: dict[tuple[str, str, int, str, int], Counter[str]] = {}
    for row in candidates:
        name = row["case"]
        case = cases[name]

        seg = case.segment
        group = (seg.dataset, seg.split, seg.seed, controls.LOSS, case.label)
        count = counts.setdefault(group, _empty_counts())
        count["scanned"] += 1

        if name not in records:
            count["excluded:" + row["geometry"]["status"]] += 1
            continue
        count["eligible"] += 1

        if row["selection_rank"] is None:
            count["excluded:rank_cap"] += 1
            continue
        events.append(_measure_candidate(row, case, records[name], count))

    return {
        "candidates.json": inventory,
        "events.json": archive.encode(events),
        "summary.json": archive.encode(_summary(study, counts)),
    }


def _publish(
    out: Path, files: dict[str, bytes], seal_name: str, seal: dict[str, Any]
) -> None:
    """Create a result bundle and write its completion seal only after all payloads."""

    archive.new_directory(out)
    for name, raw in files.items():
        archive.store_new(out / name, raw)

    archive.store_new(out / seal_name, archive.encode(seal))


def _index(files: dict[str, bytes]) -> dict[str, str]:
    """Map every bundle payload name to its content digest."""
    return {key: archive.digest(raw) for key, raw in files.items()}


def _require_new(out: Path) -> None:
    """Reject existing paths and symlinks before creating an output bundle."""
    if out.is_symlink() or out.exists():
        raise FileExistsError(f"output must be new: {out}")


def run(config: Path, out: Path) -> None:
    """Measure the fixed six controls and seal primary inputs with their results."""
    _require_new(out)
    torch.set_num_threads(1)
    study = Study.open(config)
    cases = controls.smoke_cases()

    primary = _contexts(cases)
    files = {**study.files, **primary, **_compute(study, cases, primary)}

    seal = {
        "identity": study.identity,
        "namespace": study.namespace,
        "files": _index(files),
    }

    seal.update(source_root_hint=str(study.root), config_hint=str(study.config))
    _publish(out, files, "manifest.json", seal)


def _read_files(directory: Path, expected: set[str]) -> dict[str, bytes]:
    """Require exactly the expected ordinary replay files, rejecting symlinks."""
    found = {}
    for p in directory.rglob("*"):
        name = p.relative_to(directory).as_posix()

        if p.is_symlink() or (
            not p.is_dir() and (name not in expected or not p.is_file())
        ):
            raise ValueError(f"unexpected replay entry: {name}")

        if not p.is_dir():
            found[name] = p.read_bytes()

    if set(found) != expected:
        raise ValueError(f"missing replay files: {sorted(expected - found.keys())}")
    return found


def _read_bundle(
    directory: Path, expected_primary: dict[str, bytes]
) -> tuple[dict[str, bytes], bytes, dict[str, Any]]:
    """Authenticate bundle membership, canonical manifest bytes and payload digests."""
    provenance_files = {"manifest.json", "config.toml", "pyproject.toml"}
    provenance_files.update(("sources.json", "protocol.md"))

    expected = set(expected_primary) | set(RESULTS) | provenance_files
    files = _read_files(directory, expected)
    raw_manifest = files.pop("manifest.json")
    m = json.loads(raw_manifest)

    manifest_keys = {"identity", "namespace", "files"}
    manifest_keys.update(("source_root_hint", "config_hint"))
    valid_keys = isinstance(m, dict) and set(m) == manifest_keys
    if not valid_keys or archive.encode(m) != raw_manifest:
        raise ValueError("invalid replay manifest")

    if _index(files) != m["files"]:
        raise ValueError("bundle checksum mismatch")

    return files, raw_manifest, m


def _replay_study(m, files, source_root, config) -> Study:
    """Require unchanged study identity when resolving relocated sources."""
    root = source_root or Path(m["source_root_hint"])

    if config is None:
        config = Path(m["config_hint"])
        if source_root is not None and config.is_relative_to(m["source_root_hint"]):
            config = root / config.relative_to(m["source_root_hint"])

    study = Study.open(config, root)
    identity_matches = archive.encode(study.identity) == archive.encode(m["identity"])
    same_namespace = identity_matches and study.namespace == m["namespace"]

    if not same_namespace or any(files[k] != raw for k, raw in study.files.items()):
        raise ValueError(
            "live identity or provenance files differ from the recorded namespace"
        )

    return study


def _decode_cases(
    controls_by_name: dict[str, controls.Case], files: dict[str, bytes]
) -> dict[str, controls.Case]:
    """Rebuild the six cases from the verified endpoint arrays in the archive."""
    cases = {}

    for name in controls.CASES:
        data = {
            k: json.loads(files[_path(name, k)]) for k in ("example", "before", "after")
        }
        cases[name] = controls.Case.from_primary(controls_by_name[name].segment, data)

    return cases


def replay(
    directory: Path, out: Path, *, source_root: Path | None = None,
    config: Path | None = None,
) -> None:  # fmt: skip
    """Rescan and remeasure a bundle, requiring identical result bytes."""

    _require_new(out)
    directory = directory.resolve(strict=True)
    if out.resolve().is_relative_to(directory):
        raise ValueError("replay output must not alter the input directory")

    torch.set_num_threads(1)
    fixtures = controls.smoke_cases()
    expected_primary = _contexts(fixtures)
    files, raw_manifest, manifest = _read_bundle(directory, expected_primary)
    study = _replay_study(manifest, files, source_root, config)

    if any(files[k] != raw for k, raw in expected_primary.items()):
        raise ValueError("primary data differ from the declared six synthetic controls")

    cases = _decode_cases(fixtures, files)
    regenerated = _compute(
        study, cases, files, expected_candidates=files["candidates.json"]
    )

    for key in RESULTS:
        if regenerated[key] != files[key]:
            raise ValueError(f"independent replay mismatch: {key}")

    verification: dict[str, Any] = {
        "format": FORMAT,
        "status": "verified",
        "namespace": study.namespace,
    }

    verification["input_manifest_sha256"] = archive.digest(raw_manifest)
    verification["recomputed"] = _index(regenerated)

    _publish(out, regenerated, "verification.json", verification)
