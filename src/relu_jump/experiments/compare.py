"""Recalculate the article tables from saved weights or fresh training runs.

Match each run to the original sample before evaluating derivatives. The
reported differences compare independent calculations on the same crossings.
"""

import argparse
import math
from collections import defaultdict
from itertools import pairwise
from multiprocessing import get_context

# isort: split
from pathlib import Path
from statistics import median

import torch

from relu_jump.archive.files import encode, store_new
from relu_jump.archive.identity import runtime_identity
from relu_jump.directions import control_summary
from relu_jump.reporting import paper, verify
from relu_jump.reporting.verify import DATA, require, run_name

from . import matching
from . import reproduce as rep

# A fraction of 1e-9 corresponds to 1e-7 percentage points in the tables.
VALUE_ATOL = 1e-9


def _controls(event, archived):
    """Check the direction samples, counts and quantiles at this crossing."""
    worst = 0.0

    for kind in control_summary.KINDS:
        a, b = event["control"][kind], archived["control"][kind]
        for field in ("n", "below", "below_eta", "equal"):
            require(a[field] == b[field], f"{kind} {field}")

        for q in ("q05", "q50", "q95"):
            error = abs(a[q] - b[q])
            require(math.isfinite(error), f"{kind} {q}")
            worst = max(worst, error)

        if b["q50"] > archived["R"]:
            require(a["q50_lo"] > event["R_hi"], kind + ": order")
        else:
            require(a["q50_hi"] < event["R_lo"], kind + ": order")
    return worst


def _check_values(event, row):
    """Compare dimensionless measurements and preserve strict interval order."""
    saved = rep.CONTROLS[row["event_key"]]
    errors = {k: abs(event[k] - float(row[k])) for k in ("eta", "f")}
    errors["R"] = abs(event["R"] - saved["R"])
    event["errors"] = errors

    errors["quantile"] = _controls(event, saved)
    for key, error in errors.items():
        require(error <= VALUE_ATOL, f"{key}: absolute error {error:.6g}")

    if saved["R"] < saved["eta"]:
        require(event["R_hi"] < event["eta_lo"], "expected R < eta")
    else:
        require(event["R_lo"] > event["eta_hi"], "expected R > eta")


def _spectrum(x, left, right, rec, label, row, arrays):
    """Use the original signed-block tolerances and both spectral scales."""
    s = rep.spectra_at(x, left, right, rec, label, row["series"], arrays)
    e, b, _ = verify.spectral_errors(row, s)

    require(e < 1e-6 * s["L"], "residual spectrum")
    if b is not None:
        require(b < 1e-6 * abs(s["alpha"]), "bias–weight spectrum")
    return s


def _measure(event, row, rec, states, steps, offset, x, label):
    """Use the observed root and actual step for every recomputed quantity."""
    left, right = states[offset], states[offset + 1]
    point = rep.prepare_point(x, left, right, rec, label)

    result = rep.meter.measure(point)
    status = result["matrix_status"]
    event["matrix_status"] = status
    require(status == row["matrix_status"], "matrix status")
    require(result["eta_status"] == "resolved", "unresolved eta")

    rep.check_admission(result["block_checks"], rep.ARCHIVE[row["event_key"]])
    arrays = rep.block_arrays(result)
    projection = rep.project_step(x, left, right, rec, label, arrays)
    require(projection["fraction_status"] == "resolved", "unresolved projection")

    event["f"] = projection["fraction"]
    event["f_lo"], event["f_hi"] = projection["fraction_lo"], projection["fraction_hi"]
    if status == "checked_fp64":
        event["spectrum"] = _spectrum(x, left, right, rec, label, row, arrays)

    norms = rep.response.compute(left[1], right[1], result["matrix_intervals"])
    obs = rep.response.fields(norms)
    current = dict(row, event_key=rec.event_id.key, eta=result["eta_f"])
    current["eta_lo"], current["eta_hi"] = result["eta_interval"]

    controls = rep.control.compute(current, offset, states, steps, point, result, obs)
    event.update(controls)
    event["selection_rank"] = int(row["selection_rank"])
    _check_values(event, row)


def _run(task):
    """Save all discrepancies, retaining the rank of each failed measurement."""
    run, inputs, out = task
    name = run_name(run)
    source = "weights" if inputs is None else "training"

    runtime = runtime_identity()
    runtime["cpu_capability"] = torch.backends.cpu.get_cpu_capability()

    report = dict(run=name, source=source, runtime=runtime, events=[], ok=False)

    failures = (ValueError, ArithmeticError, AssertionError, torch.linalg.LinAlgError)
    try:
        states, x, y, selected, rows = matching.prepare(run, inputs, report)
    except failures as exc:
        report["error"] = str(exc) or type(exc).__name__

    else:
        steps = torch.stack([b[1] - a[1] for a, b in pairwise(states)]).flatten(1)

        for rec, row in zip(selected, rows, strict=True):
            eid = rec.event_id
            offset = eid.segment.step_before - int(run["first_step"])
            i = eid.segment.example

            event = dict(id=eid.location(run["network"]), root=eid.fraction)
            event.update(selection_rank=int(row["selection_rank"]))
            event["reference_key"] = row["event_key"]
            event["reference_root"] = float.fromhex(row["root_f64_hex"])
            report["events"].append(event)

            try:
                _measure(event, row, rec, states, steps, offset, x[i], y[i])
            except failures as exc:
                event["error"] = str(exc) or type(exc).__name__

        report["ok"] = all("error" not in e for e in report["events"])

    store_new(out / (name + ".json"), encode(report))
    return report


def _tables(reports):
    """Aggregate fresh event measurements within runs, then within cells."""
    by_cell = defaultdict(list)
    events = []

    for report in reports:
        rows = report["events"]
        first = rows[0]
        cell = first["network"] + "/" + first["dataset"]

        medians = tuple(median(r[k] for r in rows) for k in ("eta", "R", "f"))
        by_cell[cell].append(medians)
        events.extend(rows)

    cells = {}
    for name, runs in by_cell.items():
        require(len(runs) == 3, name + ": missing run")
        cells[name] = tuple(f"{100 * median(g):.2f}" for g in zip(*runs, strict=True))

    controls = {}
    for kind in control_summary.KINDS:
        values = control_summary.summarize(events, kind, False)
        controls[kind] = events[0]["control"][kind]["n"], *values
    return paper.render(cells, controls)


def _finish(reports, out, expected):
    """Publish the comparison status and full tables only for a complete sample."""
    failed = [r["run"] for r in reports if not r["ok"]]
    summary = dict(source=reports[0]["source"], runs=len(reports), failed=failed)
    summary.update(root_atol=matching.ROOT_ATOL, weight_atol=matching.WEIGHT_ATOL)
    summary["value_atol"] = VALUE_ATOL

    if not failed:
        events = [e for r in reports for e in r["events"]]
        summary.update(selected=len(events), matched=sum(r["matched"] for r in reports))
        for field in ("max_root_error", "max_weight_error"):
            summary[field] = max(r[field] for r in reports)

        summary["max_errors"] = {
            key: max(e["errors"][key] for e in events) for key in events[0]["errors"]
        }
        summary["below_eta"] = sum(e["R_hi"] < e["eta_lo"] for e in events)
        summary["spectra"] = sum("spectrum" in e for e in events)

        summary["exact_roots"] = sum(r["exact_roots"] for r in reports)

        if len(reports) == 27:
            try:
                tables = _tables(reports)
            except ValueError as exc:
                summary.update(tables_match=False, error=str(exc))

            else:
                store_new(out / "tables.txt", tables.encode())
                summary["tables_match"] = tables == expected

    summary["ok"] = not failed and summary.get("tables_match", True)
    store_new(out / "summary.json", encode(summary))
    require(summary["ok"], f"Numerical comparison failed: {out / 'summary.json'}")
    print(f"Numerical comparison: {len(reports)} runs, {summary['selected']} events")


def main(argv=None):
    """Compare one or more article runs using either weights or training data."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump compare", description=__doc__
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", action="store_true", help="use packaged weights")
    source.add_argument("--inputs", type=Path, help="retrain on original images")

    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--jobs", type=int, default=1, help="CPU workers (1–27)")
    parser.add_argument(
        "--run", action="append", default=[], help="run ID (repeatable)"
    )

    args = parser.parse_args(argv)

    require(
        __debug__ and 1 <= args.jobs <= 27, "use 1–27 workers with assertions enabled"
    )

    expected = paper.render(*verify.verify())
    runs = [r for r in verify.csv_rows(DATA, "runs.csv") if r["series"] in ("2", "3")]
    if args.run:
        runs = [r for r in runs if run_name(r) in args.run]
        require(len(runs) == len(args.run), "unknown or repeated article run")

    out = args.output.resolve()
    protected = [DATA, DATA.parent / "data", DATA.parent / "src"]
    if args.inputs is not None:
        protected.append(args.inputs.resolve())
        rep.preflight(args.inputs, runs)

    require(not any(out.is_relative_to(p) for p in protected), "protected directory")
    out.mkdir(parents=True, exist_ok=False)
    tasks = [(r, args.inputs, out) for r in runs]

    workers = min(args.jobs, len(runs))
    with get_context("spawn").Pool(workers, initializer=rep.setup) as pool:
        reports = pool.map(_run, tasks)
    _finish(reports, out, expected)
