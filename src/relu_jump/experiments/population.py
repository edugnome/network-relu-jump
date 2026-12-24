"""Compare matrix, step and control errors at every eligible crossing.

Scan all example–step pairs before differentiation. The rank identifies a row
within its run and links it to the twelve observations used for the tables.
"""

import argparse
import csv
from io import StringIO
from math import isclose
from multiprocessing import get_context

# isort: split
from pathlib import Path

from relu_jump.archive import windows
from relu_jump.archive.files import encode, store_new
from relu_jump.archive.identity import runtime_identity
from relu_jump.directions import comparisons, response
from relu_jump.hessian import precision

# isort: split
from relu_jump.reporting import population
from relu_jump.reporting.verify import DATA, require, run_name, sha, verify_hashes

from . import matching
from . import reproduce as rep


def measure(x, label, left, right, record, steps, offset):
    """Use one pair of interval blocks for the observed step and the 63 controls."""
    point = rep.prepare_point(x, left, right, record, label)
    cert = precision.enclose_ce(point)
    key = record.event_id.key
    require(cert["eta_status"] == "resolved", f"{key}: {cert['reason']}")

    norms = response.compute(left[1], right[1], cert["sides"])
    row = {"k": sum(record.branches.u_mask), "direction": record.direction}
    row["eta_lo"], row["eta_hi"] = cert["eta_interval"]
    row["R_lo"], row["R_hi"], row["R"] = response.quotient(norms["e"], norms["a"])

    row["M_step_lo"], row["M_step_hi"] = norms["a"]
    row["E_step_lo"], row["E_step_hi"] = norms["e"]

    blocks = comparisons.matrices(cert["sides"])
    values = comparisons.other_steps(blocks, steps, offset)[0]
    row["R_other_median"] = comparisons.median(values)

    chronological = values.tolist()
    chronological.insert(offset, "")
    row.update(zip(population.SLOTS, chronological, strict=True))
    return row


def _run(run):
    """Recover a complete ordered window and measure the actual second-layer steps."""
    states, inputs, labels = windows.load(run, rep.PANELS)
    runtime = sha(encode(runtime_identity()))
    records, _ = matching.reference_events(run, states, inputs, labels, runtime)

    name = run_name(run)
    steps = comparisons.window_steps(states)
    rows = []

    for rank, record in enumerate(records, 1):
        event = record.event_id
        i, step = event.segment.example, event.segment.step_before

        offset = step - int(run["first_step"])
        left, right = states[offset : offset + 2]
        row = dict(run=name, rank=rank, example_id=i, step_before=step)
        row.update(neuron=event.neuron, root_f64_hex=event.fraction.hex())
        row["event_key"] = event.key

        row.update(measure(inputs[i], labels[i], left, right, record, steps, offset))
        rows.append(row)
    return rows


def _compare(rows):
    """Verify recorded intervals exactly and compare FP64 controls by step position."""
    with (DATA / "population.csv").open(encoding="utf-8", newline="") as stream:
        for row, saved in zip(rows, csv.DictReader(stream), strict=True):
            key = row["event_key"]

            exact = all(row[k] == saved[k] for k in population.EXACT)
            require(exact, key + ": population records differ")

            actual = float(row["R"])
            below = actual < float(row["R_other_median"])
            require(below == (actual < float(saved["R_other_median"])), key + ": order")

            for slot in population.SLOTS:
                if row[slot] == saved[slot]:
                    continue
                a, b = float(row[slot]), float(saved[slot])
                require(isclose(a, b, rel_tol=1e-10, abs_tol=1e-13), f"{key}: {slot}")


def _export(groups, output):
    """Verify the complete CSV before publishing its run medians and totals."""
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=population.FIELDS, lineterminator="\n")
    writer.writeheader()

    for group in groups:
        writer.writerows(group)

    raw = stream.getvalue().encode()
    stream.seek(0)
    rows = list(csv.DictReader(stream))
    summary = population.summarize(rows)
    _compare(rows)

    store_new(output / "population.csv", raw)
    store_new(output / "runtime.json", encode(runtime_identity()))
    store_new(output / "summary.json", encode(summary))
    return summary["all"]


def main(argv=None):
    """Process the saved windows in parallel and write rows in run and rank order."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump population", description=__doc__
    )

    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--jobs", type=int, default=1, help="CPU workers (1–27)")
    args = parser.parse_args(argv)
    require(1 <= args.jobs <= 27, "use 1–27 workers")

    output = args.output.resolve()
    protected = (DATA, DATA.parent / "data", DATA.parent / "src")
    require(not any(output.is_relative_to(p) for p in protected), "protected directory")
    verify_hashes(DATA)
    output.mkdir(parents=True, exist_ok=False)

    rep.setup()
    with get_context("spawn").Pool(args.jobs, initializer=rep.setup) as pool:
        groups = pool.map(_run, population.article_runs())

    totals = _export(groups, output)
    print(
        f"{totals['runs']} runs, {totals['n']} crossings, R < η: {totals['R_lt_eta']}"
    )
    print(f"R below the median of the other 63 steps: {totals['R_lt_control']}")
