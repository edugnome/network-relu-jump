"""Check the order of η, R and the unit threshold by direct differentiation.

For a fixed input, the mixed derivatives for one first-layer neuron are
its bias derivatives multiplied by the augmented input coordinates. The
input norm cancels in both ratios, so the bias rows suffice.
"""

import argparse
import json
from itertools import groupby
from math import isfinite
from operator import itemgetter

import torch
from torch.func import grad, jacrev

from relu_jump.archive import windows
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


def errors(left, right, x, label, neuron, fraction):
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
    residual = matrix - (gp - gm)

    step = (right[1] - left[1]).flatten()
    eta = residual.norm() / matrix.norm()
    ratio = (residual @ step).norm() / (matrix @ step).norm()
    return float(eta), float(ratio)


def _measurements(rows):
    """Load one training window at a time and pair direct values with interval rows."""
    runs = {run_name(run): run for run in population.article_runs()}
    for name, group in groupby(rows, itemgetter("run")):
        run = runs[name]
        states, inputs, labels = windows.load(run, rep.PANELS)

        for row in group:
            index = int(row["example_id"])
            offset = int(row["step_before"]) - int(run["first_step"])
            left, right = states[offset : offset + 2]

            neuron = int(row["neuron"])
            root = float.fromhex(row["root_f64_hex"])
            eta, ratio = errors(left, right, inputs[index], labels[index], neuron, root)
            yield row, eta, ratio


def check(measurements):
    """Compare signs event by event and report distances to the enclosing intervals."""
    count = below = above_one = 0
    distances = {"eta": 0.0, "R": 0.0}
    mismatches = []

    for row, eta, ratio in measurements:
        key = row["event_key"]
        require(isfinite(eta) and isfinite(ratio), key + ": nonfinite error")
        require(ratio != eta and ratio != 1, key + ": unresolved order")

        for field, value in (("eta", eta), ("R", ratio)):
            lo, hi = (float(row[field + side]) for side in ("_lo", "_hi"))
            distances[field] = max(distances[field], lo - value, value - hi)

        lower = float(row["R_hi"]) < float(row["eta_lo"])
        above = float(row["R_lo"]) > 1
        if (ratio < eta, ratio > 1) != (lower, above):
            mismatches.append(key)

        count += 1
        below += ratio < eta
        above_one += ratio > 1

    report = dict(n=count, R_lt_eta=below, R_gt_one=above_one, mismatches=mismatches)
    report.update({"max_distance_" + k: v for k, v in distances.items()})
    return report


def main(argv=None):
    """Require both strict comparisons to agree at every authenticated crossing."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump check-population", description=__doc__
    )

    parser.parse_args(argv)
    verify_hashes(DATA)
    rows = csv_rows(DATA, "population.csv")
    reference = population.summarize(rows)["all"]

    rep.setup()
    report = check(_measurements(rows))
    print(json.dumps(report, indent=2, allow_nan=False))

    require(not report["mismatches"], "direct and interval orderings differ")
    for field in ("n", "R_lt_eta", "R_gt_one"):
        require(report[field] == reference[field], "direct comparison: " + field)
