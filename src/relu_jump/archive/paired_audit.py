"""Check how many selected events yielded a compact error ratio.

The two methods share twelve hash-ranked events per seed, including failed
measurements. Coverage requires at least eleven resolved compact ratios per seed.
For a trusted archive, check the experiment metadata and compare file digests
with the completion records.
"""

import csv
import hashlib
import json
import statistics
import sys

# isort: split
from collections import Counter
from pathlib import Path


def read(p):
    """Read a JSON document from the paired experiment."""
    return json.loads(p.read_bytes())


def sha(p):
    """Compute the physical SHA-256 digest of a recorded file."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(obj):
    """Encode finite JSON with stable key order, separators and a trailing newline."""
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _binding(root):
    """Validate binding self-consistency and the fixed paired calibration dimensions."""
    binding = read(root / "binding.json")
    ident = binding["binding_id"]

    assert hashlib.sha256(canonical(binding["body"])).hexdigest() == ident
    grid = read(root / "source/grid-2x2.json")
    cfg = read(root / "source/calibration.json")

    slots = [s for s in grid["slots"] if s["phase"] == "calibration"]
    assert len(slots) == 12 and cfg["event_cap"] == 12 and cfg["coverage_min"] == 11

    return ident, grid, cfg, slots


def _manifest(p, c, slot, ident, panel):
    """Bind a completed slot and all recorded file digests to its claim and panel."""
    comp = read(c / "complete.json")

    assert sha(p / "manifest.json") == comp["manifest_sha256"]
    assert comp["binding_id"] == ident and not (c / "failed.json").exists()
    m = read(p / "manifest.json")

    assert m["identity"]["binding_id"] == ident
    assert m["identity"]["slot"] == slot and m["identity"] == read(c / "claim.json")
    assert m["identity"]["panel_sha256"] == panel["panel_sha256"]
    assert all(sha(p / k) == v for k, v in m["files"].items())

    return comp["manifest_sha256"]


def _selected(p, panel, dataset, cfg):
    """Check the candidate order and shared sample of twelve events."""
    stage = p / "measurement"
    cand = [json.loads(line) for line in (stage / "candidates.jsonl").open()]
    ev = [json.loads(line) for line in (stage / "events.jsonl").open()]
    summary = read(stage / "summary.json")

    assert len(cand) == 2560
    ids = [i["row"] for i in panel["rows"]]
    first, last = (300, 364) if dataset == "digits" else (12500, 12564)
    pairs = [(s, i) for s in range(first, last) for i in ids]
    actual = [(z["segment"]["step_before"], z["segment"]["example"]) for z in cand]

    assert actual == pairs
    assert len(list((p / "endpoints").glob("*.pt"))) == 65
    eligible = [z for z in cand if z["geometry"]["status"] == "eligible"]
    salt = cfg["selection_salt"].encode() + b"\0"

    # Rebuild the ranking from eligible event IDs before comparing measurements.
    ordered = sorted(
        (hashlib.sha256(salt + bytes.fromhex(z["event_key"])).digest(), z["event_key"])
        for z in eligible
    )[:12]

    assert [(i + 1, k) for i, (_, k) in enumerate(ordered)] == [
        (z["selection_rank"], z["event_key"]) for z in ev
    ]
    selected = {z["event_key"]: z for z in cand if z.get("selection_rank") is not None}

    assert len(selected) == len(ev)

    return cand, eligible, ev, selected, summary


def _event_row(slot, e, example):
    """Flatten paired ratio dispositions and the compact matrix status for CSV
    output.
    """
    a, b = e["full"], e["compact"]
    row = dict(cell=slot["cell_id"], seed=slot["seed"], rank=e["selection_rank"])
    row.update(event_key=e["event_key"], example=example, label=e["label"])
    row.update(full_eta_status=a["eta_status"], compact_eta_status=b["eta_status"])

    row.update(matrix_status=b["matrix_status"], eta_f_descriptive=b.get("eta_f"))
    row.update(full_reason=a.get("reason"))

    return row


def _seed_row(slot, p, panel, cfg, events):
    """Recompute paired outcome counts, descriptive medians and the seed coverage
    gate.
    """
    arch, ds = slot["cell_id"].split("/")
    cand, eligible, ev, selected, summary = _selected(p, panel, ds, cfg)
    labels = {i["row"]: i["label"] for i in panel["rows"]}

    full_status: Counter[str] = Counter()
    compact_status: Counter[str] = Counter()
    table: Counter[str] = Counter()
    matrices: Counter[str] = Counter()

    classes = set()
    reason: Counter[str] = Counter()
    comparable: Counter[str] = Counter()
    objects, etas = set(), []

    for e in ev:
        a, b = e["full"], e["compact"]
        full_status[a["eta_status"]] += 1
        compact_status[b["eta_status"]] += 1
        matrices[b["matrix_status"]] += 1

        reason[a.get("reason") or "none"] += 1

        full = a["eta_status"] == "resolved"
        compact = b["eta_status"] == "resolved"

        if full:
            table["both" if compact else "full_only"] += 1
        else:
            table["compact_only" if compact else "neither"] += 1

        example = selected[e["event_key"]]["segment"]["example"]
        assert labels[example] == e["label"]
        classes.add(e["label"])
        objects.add(example)

        comp_eta = e.get("agreement", {}).get("eta") or {}
        comparable[comp_eta.get("status", "unavailable")] += 1

        if compact:
            assert b["eta_f"] is not None
            assert b["eta_interval"][0] <= b["eta_f"] <= b["eta_interval"][1]
            etas.append(b["eta_f"])

        events.append(_event_row(slot, e, example))

    gate = len(ev) == 12 and compact_status["resolved"] >= 11
    assert gate == summary["coverage_gate"] and table == Counter(summary["contingency"])
    assert sum(table.values()) == min(12, len(eligible))
    row = dict(cell=slot["cell_id"], dataset=ds, architecture=arch, seed=slot["seed"])

    row.update(scanned=len(cand), eligible=len(eligible), selected=len(ev))
    row.update(
        full_resolved=full_status["resolved"],
        compact_resolved=compact_status["resolved"],
    )

    row.update(compact_undefined=compact_status["undefined"])
    row.update(compact_unresolved=compact_status["unresolved"])
    row.update(both=table["both"], full_only=table["full_only"])
    row.update(compact_only=table["compact_only"], neither=table["neither"])

    row.update(
        direct=matrices["checked_fp64"], fallback=matrices["ce_interval_fallback"]
    )
    row.update(matrix_unresolved=matrices["unresolved"])

    row.update(distinct_examples=len(objects), distinct_classes=len(classes))
    row.update(
        agreement=dict(comparable),
        overlap_disagreements=summary["overlap_disagreements"],
    )

    row.update(guard_terms=summary["guard_terms"], full_reasons=dict(reason))
    row.update(coverage_pass=gate)
    row.update(descriptive_eta_median=statistics.median(etas) if etas else None)

    return row


_COUNT_FIELDS: tuple[str, ...] = ("scanned", "eligible", "selected")
_COUNT_FIELDS += ("full_resolved", "compact_resolved")
_COUNT_FIELDS += ("compact_undefined", "compact_unresolved")

_COUNT_FIELDS += ("both", "full_only", "compact_only", "neither")
_COUNT_FIELDS += ("direct", "fallback", "matrix_unresolved", "coverage_pass")


def _cell_rows(grid, rows):
    """Aggregate available seed counts and require three coverage passes per cell."""
    cells = {}

    for cell in grid["cells"]:
        cid = cell["id"]
        rr = [x for x in rows if x["cell"] == cid]
        counts = {k: sum(s[k] for s in rr) for k in _COUNT_FIELDS}

        result = dict(counts, completed_seeds=len(rr))
        result.update(
            all_three_seeds_pass=len(rr) == 3 and counts["coverage_pass"] == 3
        )

        result.update(per_seed_compact=[r["compact_resolved"] for r in rr])
        result.update(per_seed_full=[r["full_resolved"] for r in rr])
        result.update(
            overlap_disagreements=[i for r in rr for i in r["overlap_disagreements"]]
        )

        guard_terms = sum((Counter(r["guard_terms"]) for r in rr), Counter())
        result["full_guard_terms"] = dict(guard_terms)

        agreement = sum((Counter(s["agreement"]) for s in rr), Counter())
        result["comparison_status_counts"] = dict(agreement)
        cells[cid] = result

    return cells


def _write(out, payload, events):
    """Publish verified JSON and event CSV in a new directory and print cell
    outcomes.
    """
    out.mkdir()
    text = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    (out / "verified.json").write_text(text)

    with (out / "event-outcomes.csv").open("x") as f:
        if events:
            w = csv.DictWriter(f, fieldnames=list(events[0]))
            w.writeheader()
            w.writerows(events)

    fields = ("binding", "complete", "cells", "all_cells_pass_coverage")
    print(json.dumps({k: payload[k] for k in fields}, sort_keys=True, allow_nan=False))


def main(root, out):
    """Audit completed paired calibration slots, retaining missing or failed
    attempts.
    """
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    if out.exists():
        raise FileExistsError(out)

    ident, grid, cfg, slots = _binding(root)
    rows, failures = [], []
    events: list[dict] = []
    manifest_ids = {}

    for slot in slots:
        arch, ds = slot["cell_id"].split("/")
        tag = f"{arch}-{ds}-{slot['seed']}"
        p, c = root / "results" / tag, root / "claims" / tag

        if not (c / "complete.json").is_file():
            failure = dict(slot=tag, claimed=(c / "claim.json").is_file())
            failure["failure"] = (c / "failed.json").is_file()
            failures.append(failure)
            continue

        panel = grid["panels"][ds + "/test"]
        manifest_ids[tag] = _manifest(p, c, slot, ident, panel)
        rows.append(_seed_row(slot, p, panel, cfg, events))

    cells = _cell_rows(grid, rows)
    payload = dict(
        calibration_only=True, binding=ident, complete=len(rows) == 12 and not failures
    )

    payload.update(failures=failures, cells=cells, seed_manifest_sha256=manifest_ids)
    payload.update(
        all_cells_pass_coverage=all(x["all_three_seeds_pass"] for x in cells.values())
    )

    payload.update(
        overlap_disagreements=[i for r in rows for i in r["overlap_disagreements"]]
    )
    payload["seeds"] = rows
    _write(out, payload, events)

    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
