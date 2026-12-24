"""Check matrix and directional errors by independent branch differentiation.

For a fixed input, the mixed derivatives for one first-layer neuron are
its bias derivatives multiplied by the augmented input coordinates. The
input norm cancels in both ratios, so the bias rows suffice.
"""

import argparse
import json
from collections import defaultdict
from itertools import groupby
from math import isfinite

# isort: split
from operator import itemgetter
from statistics import median

import torch
from torch.func import grad, jacrev

from relu_jump.archive import windows
from relu_jump.directions import control_summary
from relu_jump.experiments import reproduce as rep
from relu_jump.reporting import population
from relu_jump.reporting.verify import DATA, csv_rows, require, run_name, verify_hashes


def _loss(contrasts):
    """Evaluate cross-entropy on output scores relative to the labelled class."""
    return torch.logsumexp(contrasts, dim=0)


def _blocks(scores, bias, layer):
    """Differentiate a smooth branch and form its output-curvature term separately."""

    def objective(b, v):
        """Vary the first-layer biases and the augmented second-layer matrix."""
        return _loss(scores(b, v))

    mixed = jacrev(grad(objective, 0), 1)(bias, layer)
    jb, jv = jacrev(scores, (0, 1))(bias, layer)
    curvature = jacrev(grad(_loss))(scores(bias, layer))
    return mixed.flatten(1), jb.T @ curvature @ jv.flatten(1)


def blocks(left, right, x, label, neuron, fraction):
    """Evaluate both branch differences at the same rounded crossing on the step."""

    def interpolate(i):
        """Interpolate the affine layer at the recorded binary64 coordinate."""
        return (1 - fraction) * left[i] + fraction * right[i]

    u, v, head = map(interpolate, range(3))
    bias = u[:, -1]
    fixed = u[:, :-1] @ x
    one = x.new_ones(1)

    offset = head[:, -1]
    if left[3] is not None:
        offset = offset + interpolate(3) @ x

    # A constant shift cancels rounding at the root and preserves both derivatives.
    arg = v @ torch.cat(((fixed + bias).relu(), one))
    correction = torch.zeros_like(arg)
    correction[neuron] = arg[neuron]

    def branch(active):
        """Hold every other second-layer gate at its observed state."""
        mask = (arg > 0).double()
        mask[neuron] = active

        def scores(b, layer):
            """Express both continuations in the same class-contrast coordinates."""
            s = layer @ torch.cat(((fixed + b).relu(), one)) - correction
            z = head[:, :-1] @ (s * mask) + offset
            return z - z[label]

        return _blocks(scores, bias, v)

    hp, gp = branch(True)
    hm, gm = branch(False)
    matrix = hp - hm
    return matrix, matrix - (gp - gm)


def errors(matrix, residual, step):
    """Use the unscaled observed increment for the two reference errors."""
    eta = residual.norm() / matrix.norm()
    ratio = (residual @ step).norm() / (matrix @ step).norm()
    return float(eta), float(ratio)


def _measurements(rows):
    """Load one training window at a time and pair direct values with interval rows."""
    runs = {run_name(run): run for run in population.article_runs()}
    for name, group in groupby(rows, itemgetter("run")):
        run = runs[name]
        states, inputs, labels = windows.load(run, rep.PANELS)

        # Homogeneity of R lets the direct calculation use unit directions.
        steps = torch.stack([state[1].flatten() for state in states]).diff(dim=0)
        directions = steps / steps.norm(dim=1, keepdim=True)

        for row in group:
            index = int(row["example_id"])
            offset = int(row["step_before"]) - int(run["first_step"])
            left, right = states[offset : offset + 2]

            neuron = int(row["neuron"])
            root = float.fromhex(row["root_f64_hex"])

            matrix, residual = blocks(
                left, right, inputs[index], labels[index], neuron, root
            )
            eta, ratio = errors(matrix, residual, steps[offset])

            observed = (directions @ matrix.T).norm(dim=1)
            ratios = (directions @ residual.T).norm(dim=1) / observed
            values = ratios.tolist()
            values.pop(offset)
            yield row, eta, ratio, values


def _comparison(groups):
    """Summarize the direct measurements using the same within-run contrasts as Table 3."""
    runs = [control_summary.compare_run(pairs) for pairs in groups.values()]
    below, count, gap = control_summary.compare_runs(runs)
    totals = dict(n=sum(map(len, groups.values())), R_lt_control=below)
    return dict(totals, runs_below_control=count, median_gap_pp=gap)


def _control_errors(row, values):
    """Compare all 63 directions in time order, including those outside the median."""
    key = row["event_key"]
    valid = len(values) == 63 and all(isfinite(x) and x >= 0 for x in values)
    require(valid, key + ": invalid direct control")

    stored = population.control_values(row)
    error = max(abs(a - b) for a, b in zip(values, stored, strict=True))
    control = median(values)
    return control, error, abs(control - float(row["R_other_median"]))


def check(measurements):
    """Check all three orderings at each event and all directions at their own slots."""
    count = below = above_one = 0
    distances = {"eta": 0.0, "R": 0.0}
    mismatches = []

    groups = defaultdict(list)
    sample = defaultdict(list)
    max_error = max_median_error = 0.0

    for row, eta, ratio, values in measurements:
        key = row["event_key"]
        require(isfinite(eta) and isfinite(ratio), key + ": nonfinite error")
        control, error, median_error = _control_errors(row, values)
        require(ratio not in (eta, 1, control), key + ": unresolved order")

        for field, value in (("eta", eta), ("R", ratio)):
            lo, hi = (float(row[field + side]) for side in ("_lo", "_hi"))
            distances[field] = max(distances[field], lo - value, value - hi)

        max_error = max(max_error, error)
        max_median_error = max(max_median_error, median_error)
        groups[row["run"]].append((ratio, control))
        if int(row["rank"]) <= 12:
            sample[row["run"]].append((ratio, control))

        lower = float(row["R_hi"]) < float(row["eta_lo"])
        above = float(row["R_lo"]) > 1
        better = float(row["R_hi"]) < float(row["R_other_median"])
        if (ratio < eta, ratio > 1, ratio < control) != (lower, above, better):
            mismatches.append(key)

        count += 1
        below += ratio < eta
        above_one += ratio > 1

    controls = dict(n_controls=count * 63, max_abs_error=max_error)
    controls["max_abs_median_error"] = max_median_error
    controls.update(selected=_comparison(sample), all=_comparison(groups))

    report = dict(n=count, R_lt_eta=below, R_gt_one=above_one, mismatches=mismatches)
    report.update({"max_distance_" + k: v for k, v in distances.items()})
    return dict(report, other_steps=controls)


def main(argv=None):
    """Verify the complete set of step responses and their ordering at each crossing."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump check-population", description=__doc__
    )

    parser.parse_args(argv)
    verify_hashes(DATA)
    rows = csv_rows(DATA, "population.csv")
    reference = population.summarize(rows)

    rep.setup()
    report = check(_measurements(rows))
    print(json.dumps(report, indent=2, allow_nan=False))

    population.check_ad(reference, report)
