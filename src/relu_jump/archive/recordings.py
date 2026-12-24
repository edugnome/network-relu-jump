"""Recompute signed Hessian jumps for the 240 authenticated diagnostic events.

Rebuild reduced blocks from the original directory of twenty runs. Compare
with full matrices wherever they were saved. Bound each run median from the
cross-entropy intervals before comparing it with the fixed threshold.
"""

import argparse
import json
import math
import multiprocessing
import os

# isort: split
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

# isort: split
from statistics import median
from typing import Any

import torch
from torch import Tensor

from relu_jump.archive import checkpoints
from relu_jump.archive.bundles import BINDING, SEED_INDEX, manifest_index
from relu_jump.archive.identity import digest, encode, runtime_identity, store_new
from relu_jump.archive.storage import verify_blocks
from relu_jump.diagnostics.synthetic import _geometry

# isort: split
from relu_jump.archive import integrity as b
from relu_jump.events import detection as events
from relu_jump.events import schema
from relu_jump.events.algebraic import coefficient
from relu_jump.experiments import datasets, measurement

# isort: split
from relu_jump.hessian import compact
from relu_jump.hessian.meter import BLOCKS, THRESHOLD, measure

LABEL = "retrospective comparison"
FORMAT = "relu-jump.comparison/1"
type Row = dict[str, Any]


def _need(ok: bool, msg: str) -> None:
    """Reject an inconsistent archive identity or measurement with a named error."""
    if not ok:
        raise ValueError(msg)


def _json(root: Path, name: str) -> Row:
    """Read JSON from a regular file inside the recording directory."""
    return json.loads(b.member(root, name).read_bytes())


def _lines(root: Path, name: str) -> list[Row]:
    """Read a confined JSON-lines member into ordered measurement records."""
    with b.member(root, name).open("rb") as f:
        return [json.loads(line) for line in f]


def _validate_index(index: dict[str, str]) -> None:
    """Require the diagnostic seed manifests to match the independently pinned index."""
    manifest_index(index)


def _open_study(root):
    """Verify the archived study chain as data and bind live sources and input bytes."""
    source, stage = root / "source", root / "binding/accepted-v1"
    body = _json(root, "binding/accepted-v1/binding.json")
    science, accepted = b.verify_archive_sources(source, root / "s4-receipt")
    study = b.Study(b.config_from(source, science), body["study"])

    _need(study.binding_id == body["binding_id"] == BINDING, "not the official binding")
    _need(
        study.document() == b.member(stage, "binding.json").read_bytes(),
        "noncanonical binding bytes",
    )

    # Verify archived source bytes before loading the recorded inputs.
    b.check_archived_evaluator(source, accepted, study.body)
    _need(science == study.body["science"], "archived protocol mismatch")
    current = Path(__file__).resolve().parents[3]
    b.verify_sources(current)

    _need(
        b.input_inventory(source, root / "inputs", study.config)
        == study.body["inputs"],
        "registered input registry mismatch",
    )

    b.verify_golden(source, study.config)
    return study, stage


def _seed_receipt(root, stage, study, name, seed, manifests):
    """Validate one seed receipt and collect its canonical manifest digest for
    pinning.
    """
    tag = f"{name}-{seed}"
    raw = b.member(root, f"results/official/{tag}/manifest.json").read_bytes()
    manifests[tag] = digest(raw)

    m = json.loads(raw)

    ident = dict(binding_id=BINDING, cohort=name, seed=seed)
    slot = stage / f"attempts/{name}/{seed}"

    _need(
        {f.name for f in slot.iterdir()}
        == {"completed.json", "consumed.json", "claim.json"},
        "invalid registered slot",
    )

    claim, done = _json(slot, "claim.json"), _json(slot, "completed.json")
    output = f"../../results/official/{tag}"
    message = "invalid official registered seed receipt"
    _need(b.member(slot, "consumed.json").read_bytes() == encode(ident), message)
    _need(claim["output"] == done["output"] == output, message)

    _need(m["format"] == "relu-jump.c5-seed/1", message)
    _need(done["manifest_sha256"] == manifests[tag], message)
    for k, v in ident.items():
        _need(m[k] == done[k] == claim[k] == v, message)

    _need(m["provenance"] == study.provenance(name), message)
    counts = dict(candidate_rows=2048, saved_states=65, selected_rows=12)
    _need(done["counts"] == m["counts"] == counts, message)
    _need(raw == encode(m), message)


def _check_inventory(root, study, manifests):
    """Require exactly the bound seed directories and the prescribed slot list."""
    official = root / "results/official"

    _need(
        {p.name for p in official.iterdir()} == set(manifests) | {"slots.txt", "logs"},
        "unexpected registered results inventory",
    )

    slots = [
        f"{name} {seed}"
        for name, seeds in study.body["slots"].items()
        for seed in seeds
    ]

    _need(
        b.member(official, "slots.txt").read_text().splitlines() == slots,
        "official slot list differs from binding",
    )


def _open(root: Path) -> tuple[Path, b.Study, dict[str, str]]:
    """Validate study receipts, the pinned manifest index and official result
    inventory.
    """
    root = root.resolve(strict=True)
    study, stage = _open_study(root)
    manifests: dict[str, str] = {}

    for name, seeds in study.body["slots"].items():
        for seed in seeds:
            _seed_receipt(root, stage, study, name, seed, manifests)

    _validate_index(manifests)
    _check_inventory(root, study, manifests)
    return root, study, manifests


@dataclass
class Probe:
    """Hold preprocessed probe tensors, example order and the training window."""

    probe_x: Tensor
    probe_y: Tensor
    probe_ids: tuple[int, ...]

    window: tuple[int, int, int]


def _probe(root: Path, study: b.Study, name: str) -> Probe:
    """Load registered inputs and derive the configured diagnostic observation
    window.
    """
    data = datasets.load_dataset(
        name, root / "inputs", Path(__file__).resolve().parents[3]
    )

    window = checkpoints.window(data, study.config)
    return Probe(data.probe_x, data.probe_y, data.probe_ids, window)


@dataclass
class Bundle:
    """Group a verified seed's manifest, probe, endpoints and ranked event evidence."""

    base: Path
    manifest: Row
    manifest_sha: str

    scope: Row
    probe: Probe
    states: dict[int, measurement.State]
    rows: list[Row]
    candidates: dict[str, Row]


def _selection(
    candidates: list[Row], probe: Probe, name: str, seed: int, salt: str
) -> dict[str, Row]:
    """Verify every candidate's segment order and reconstruct the twelve selected
    ranks.
    """
    first, last, _ = probe.window

    expected = (
        (step, example) for step in range(first, last) for example in probe.probe_ids
    )

    eligible = {}

    for c, (step, example) in zip(candidates, expected, strict=True):
        seg = schema.SegmentID(name, "test", seed, example, step, step + 1)
        _need(
            seg == schema.SegmentID(**c["segment"]), "candidate segment/order mismatch"
        )

        geom, key = c["geometry"], c["event_key"]

        if geom["status"] == "eligible":
            (root,) = geom["roots"]
            eid = schema.EventID(seg, root["fraction"], root["layer"], root["neuron"])
            _need(eid.key == key and eid not in eligible, "invalid geometric event key")
            eligible[eid] = c

        else:
            _need(key is None and c["selection_rank"] is None, "ineligible selection")

    selected = events.rank_for_seed(eligible, salt=salt, limit=12)
    ranks = {eid: i for i, eid in enumerate(selected, 1)}

    _need(
        len(ranks) == 12
        and all(c["selection_rank"] == ranks.get(eid) for eid, c in eligible.items()),
        "rank mismatch",
    )

    return {eid.key: eligible[eid] for eid in selected}


def _seed_input(root, study, manifests, name, seed, probe) -> Bundle:
    """Authenticate the full seed inventory before loading probes and endpoint
    states.
    """
    tag = f"{name}-{seed}"
    base = root / "results/official" / tag
    raw = b.member(base, "manifest.json").read_bytes()
    _need(digest(raw) == manifests[tag], "changed seed manifest")

    m = json.loads(raw)

    first, last, total = probe.window
    outputs = checkpoints.layout(first, last)

    error = "seed inventory or trajectory window mismatch"
    _need(m["files"] == checkpoints.index(base, "manifest.json"), error)
    _need(outputs == m["outputs"] and m["window"] == [first, last], error)
    _need(m["expected_final_step"] == total, error)

    cfg = study.config

    ident = dict(binding_id=BINDING, cohort=name, seed=seed)

    states = checkpoints.materialize(
        base, outputs, ident, probe, tuple(cfg["cohorts"][name]["widths"])
    )

    scope_args = (name, seed, cfg, probe.probe_x, probe.probe_y)
    scope, _ = measurement._scope(
        *scope_args, probe.probe_ids, states, study.provenance(name)
    )

    _need(
        encode(scope) == b.member(base, outputs["scope"]).read_bytes(),
        "scope mismatch (inputs, endpoint bytes, axes or provenance)",
    )

    candidates = _selection(
        _lines(base, outputs["candidates"]), probe, name, seed, study.body["hash_salt"]
    )
    rows, laws = _lines(base, outputs["events"]), _lines(base, outputs["law"])

    error = "saved event/law disagrees with geometric selection"
    for rank, (key, row, law) in enumerate(zip(candidates, rows, laws, strict=True), 1):
        _need(row["selection_rank"] == rank and row["event_key"] == key, error)
        _need(row["scope_sha256"] == m["files"][outputs["scope"]], error)
        _need(row["loss"] == "cross_entropy" and measurement._law(row) == law, error)

    return Bundle(base, m, manifests[tag], scope, probe, states, rows, candidates)


def _check_support(scope, before, after):
    """Match selected endpoint arrays and checkpoint bytes to their scope entries."""
    by_step = {s["step"]: s for s in scope["states"]}

    for step, weights, sha in (before, after):
        valid = by_step[step]["uv_head_sha256"] == schema.arrays_sha(*weights)
        valid = valid and by_step[step]["checkpoint_sha256"] == sha
        _need(valid, "selected endpoint support mismatch")


def _point(bundle: Bundle, index: int) -> compact.Point:
    """Reconstruct a selected boundary point and require its full record to replay."""
    row = bundle.rows[index]
    c = bundle.candidates[row["event_key"]]
    seg = schema.SegmentID(**c["segment"])
    pos = bundle.probe.probe_ids.index(seg.example)

    x = bundle.probe.probe_x[pos]
    label = int(bundle.probe.probe_y[pos])
    _need(row["label"] == label, "incorrect archived target")

    u0, v0, a0, sha0 = bundle.states[seg.step_before]
    u1, v1, a1, sha1 = bundle.states[seg.step_after]
    scope = bundle.scope

    before = (seg.step_before, (u0, v0, a0), sha0)
    after = (seg.step_after, (u1, v1, a1), sha1)
    _check_support(scope, before, after)

    scan = events.scan_segment(
        x, u0, v0, u1, v1, tolerances=schema.SearchTolerances(**scope["search"])
    )

    geometry = _geometry(scan)
    # Read coordinates from the complete event record.
    geometry.pop("coordinates")
    _need(
        encode(geometry) == encode(c["geometry"]), "selected geometry replay mismatch"
    )

    provenance = schema.Provenance(
        **{k: v for k, v in scope["provenance"].items() if k != "namespace"},
        snapshot_before_sha256=sha0,
        snapshot_after_sha256=sha1,
    )

    tolerance = schema.MeasurementTolerances(**scope["measurement"])
    rec = scan.to_record(
        seg, phase="confirm", provenance=provenance, measurement=tolerance
    )

    _need(
        encode(rec.to_dict()) == encode(row["record"])
        and rec.event_id.key == row["event_key"],
        "mandatory event record fields disagree with replay",
    )

    point = compact.prepare(x, u0, v0, a0, u1, v1, a1, rec, label)

    if row["blocks"] is not None:
        diag = row["diagnostics"]
        valid = diag["head_arrays_sha256"] == schema.arrays_sha(a0, a1)

        valid = valid and diag["common_logits"] == [
            coefficient(z, "logit") for z in point.z_exact
        ]

        _need(valid, "measured endpoint/head diagnostics mismatch")

    return point


def _archive_errors(bundle, row, key, chosen, p):
    """Authenticate archived signed blocks and compare their compact lifts by field."""
    original_errors = None

    if row["blocks"] is not None:
        root = bundle.base / "measurement"
        block = row["blocks"]
        verify_blocks(root, key, block)
        full = checkpoints.load(b.member(root, block["path"]))

        if chosen is not None:
            original_errors = {}

            for name in BLOCKS:
                expanded = compact.lift(chosen[name], p.x)
                _need(expanded.shape == full[name].shape, "invalid comparison axes")
                d = expanded - full[name]

                errors = dict(
                    max_abs=d.abs().max().item(),
                    signed_min=d.min().item(),
                    signed_max=d.max().item(),
                )

                errors["signed_error_f"] = torch.linalg.vector_norm(d).item()
                original_errors[name] = errors

    return original_errors


def _event(bundle: Bundle, index: int, out: Path) -> Row:
    """Remeasure one selected event and persist compact evidence with archive errors."""
    row = bundle.rows[index]
    p = _point(bundle, index)
    key = row["event_key"]
    result = measure(p)

    chosen, intervals, ad = (
        result.pop(k) for k in ("matrices", "matrix_intervals", "ad_candidate")
    )

    original_errors = _archive_errors(bundle, row, key, chosen, p)

    rel = f"compact/{key}.pt"
    path = out / rel
    path.parent.mkdir(exist_ok=True)

    with path.open("xb") as f:
        document = dict(
            format=FORMAT, event_key=key, matrix_status=result["matrix_status"]
        )

        document.update(
            x=p.x, matrices=chosen, matrix_intervals=intervals, ad_candidate=ad
        )
        torch.save(document, f)

    record = dict(label=LABEL, format=FORMAT, cohort=bundle.manifest["cohort"])

    record.update(
        seed=bundle.manifest["seed"], event_key=key, event_id=row["record"]["event_id"]
    )

    record.update(
        selection_rank=row["selection_rank"],
        original_eta_status=row["metrics"]["eta_status"],
    )

    record.update(
        original_eta_f=row["metrics"]["eta_f"],
        original_eta_reason=row["metrics"]["eta"].get("reason"),
        original_signed_archive=row["blocks"]["file_sha256"] if row["blocks"] else None,
    )

    record.update(target=row["label"], orientation=row["record"]["orientation"])

    record.update(
        direction=row["record"]["direction"], exact_time=row["record"]["exact_time"]
    )

    record.update(
        original_reason=row["reason"],
        original_status=row["status"],
        original_stage=row["stage"],
    )

    record.update(
        methods=["compact_direct_ad_fp64", "analytic_ce_interval"],
        seed_manifest_sha256=bundle.manifest_sha,
        scope_sha256=row["scope_sha256"],
    )

    record.update(
        record_sha256=digest(encode(row["record"])),
        archive_signed_errors=original_errors,
    )

    record.update(compact=dict(path=rel, sha256=b.file_sha(path)), **result)

    return record


def _median_bound(values: list[float], direction: float) -> float:
    """Round the exact median outward to enclose the reported ratio."""
    exact = median(list(map(Fraction, values)))
    v = float(exact)
    if (direction < 0 and v > exact) or (direction > 0 and v < exact):
        return math.nextafter(v, direction)

    return v


def _threshold_relation(bounds):
    """Classify a median interval as above, below or containing the fixed threshold."""
    if bounds is None:
        return None
    if bounds[0] > THRESHOLD:
        return "above"

    if bounds[1] < THRESHOLD:
        return "below"
    return "contains_threshold"


def _seed_summary(rows: list[Row]) -> Row:
    """Summarize resolved ratios with outward median bounds, retaining missing
    outcomes.
    """
    ok = [r for r in rows if r["eta_status"] == "resolved"]
    bounds = None

    if ok:
        bounds = [
            _median_bound([r["eta_interval"][i] for r in ok], d)
            for i, d in enumerate((-math.inf, math.inf))
        ]

    result: Row = dict(selected=len(rows), resolved=len(ok))

    result.update(
        matrix_status=Counter(r["matrix_status"] for r in rows),
        eta_status=Counter(r["eta_status"] for r in rows),
        original_eta_status=Counter(r["original_eta_status"] for r in rows),
    )

    result.update(
        eta_median=float(median([Fraction(r["eta_f"]) for r in ok])) if ok else None
    )

    result.update(
        eta_median_interval=bounds, threshold_relation=_threshold_relation(bounds)
    )

    return result


def _seed(job) -> list[Row]:
    """Verify and remeasure all ranked events from one diagnostic seed job."""
    root, study, manifests, name, seed, probe, out = job
    bundle = _seed_input(root, study, manifests, name, seed, probe)
    return [_event(bundle, i, out) for i in range(len(bundle.rows))]


def _cohort_summary(sub):
    """Count resolved ratios and threshold outcomes, including missing medians."""

    result: Row = dict(
        seeds=len(sub),
        seeds_with_complete_eta=sum(s["resolved"] == s["selected"] for s in sub),
        matrix_status=sum((s["matrix_status"] for s in sub), Counter()),
    )

    result.update(
        eta_status=sum((s["eta_status"] for s in sub), Counter()),
        original_eta_status=sum((s["original_eta_status"] for s in sub), Counter()),
    )

    result.update(
        selected=sum(s["selected"] for s in sub),
        resolved=sum(s["resolved"] for s in sub),
    )

    result["median_threshold_counts"] = Counter(
        s["threshold_relation"] or "unavailable" for s in sub
    )
    result["original_s4_verdict"] = "insufficient_data"

    return result


def run(root: Path, out: Path, workers: int = 1) -> Row:
    """Validate a complete diagnostic container and write outside its input tree."""
    _need(type(workers) is int and 1 <= workers <= 4, "workers must be in 1..4")
    root = root.resolve(strict=True)
    if root.parts[-2:] == ("results", "official"):
        root = root.parent.parent

    out = b.fresh_output(out, (root,))

    _need(
        os.environ.get("OPENBLAS_NUM_THREADS") == "1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "expected offline CPU environment",
    )

    b.configure_runtime()
    root, study, manifests = _open(root)
    probes = {name: _probe(root, study, name) for name in study.body["slots"]}
    out.mkdir(mode=0o700)

    jobs = [
        (root, study, manifests, name, seed, probes[name], out)
        for name, seeds in study.body["slots"].items()
        for seed in seeds
    ]

    if workers == 1:
        groups = list(map(_seed, jobs))

    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, context, b.configure_runtime) as pool:
            groups = list(pool.map(_seed, jobs))

    rows = [r for group in groups for r in group]
    _need(
        len({r["event_key"] for r in rows}) == len(rows) == 240,
        "incomplete official scope",
    )

    store_new(out / "events.jsonl", b"".join(encode(row) for row in rows))

    seeds = [
        dict(cohort=g[0]["cohort"], seed=g[0]["seed"], label=LABEL, **_seed_summary(g))
        for g in groups
    ]

    store_new(out / "seeds.jsonl", b"".join(encode(row) for row in seeds))

    cohorts = {}
    for name in study.body["slots"]:
        sub = [s for s in seeds if s["cohort"] == name]
        cohorts[name] = _cohort_summary(sub)

    src = Path(__file__).resolve().parents[1]
    summary: Row = dict(
        format=FORMAT, label=LABEL, completion="complete", binding_id=BINDING
    )

    summary.update(
        seed_manifest_index_sha256=SEED_INDEX,
        seed_manifests=manifests,
        runtime=runtime_identity(),
    )

    summary["evaluator_sha256"] = {
        p.relative_to(src).as_posix(): b.file_sha(p) for p in sorted(src.rglob("*.py"))
    }

    summary.update(selected=len(rows), cohorts=cohorts, workers=workers)

    summary.update(
        files={f: b.file_sha(out / f) for f in ("events.jsonl", "seeds.jsonl")}
    )
    store_new(out / "summary.json", encode(summary))  # completion marker, last
    return summary


def main(argv: list[str] | None = None) -> int:
    """Parse archive replay arguments and report the new summary location."""
    archive = argparse.ArgumentParser(
        prog="python -m relu_jump archive", description=__doc__
    )

    run_help = "Raw run container or its results/official directory"
    archive.add_argument("--run", type=Path, required=True, help=run_help)

    out_help = "new directory outside the input archive"
    archive.add_argument("--out", type=Path, required=True, help=out_help)
    archive.add_argument("--workers", type=int, default=1, choices=range(1, 5))

    args = archive.parse_args(argv)
    result = run(args.run, args.out, args.workers)
    print(f"{result['label']}: {result['selected']} IDs; {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
