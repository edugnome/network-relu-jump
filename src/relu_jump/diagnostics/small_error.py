"""Construct cross-entropy blocks of fixed active width with arbitrarily small eta.

Vary one bias of a three-class readout with the middle class as target. The
common residual singular value tends to zero with the loss sensitivity alpha. For
nonzero alpha the exact rank stays fixed as the singular values cross the
numerical rank cutoff.
"""

import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path

import torch

from relu_jump.events import schema
from relu_jump.events.detection import scan_segment
from relu_jump.hessian.compact import prepare
from relu_jump.hessian.meter import measure


def _case(k, eps):
    """Measure a fixed-width CE example and compare eta with its analytic expression."""

    def fp(x):
        """Construct binary64 arrays for the fixed-root CE example."""
        return torch.tensor(x, dtype=torch.float64)

    x = fp([0])
    u = fp([[0, 1]] * k)
    v = fp([[1] * k + [-k]])
    a = fp([[-1, 0], [0, 0], [1, eps]])
    left, right = v.clone(), v.clone()

    left[0, -1] -= 0.5
    right[0, -1] += 0.5
    scan = scan_segment(x, u, left, u, right)
    assert scan.status == "eligible" and scan.roots[0].exact_time == F(1, 2)

    segment = schema.SegmentID("CE-rank-example", "not-data", 0, 0, 0, 1)
    provenance = schema.Provenance(*(("3" * 64,) * 7), "3.12", "2.12")
    tolerance = schema.MeasurementTolerances()

    rec = scan.to_record(
        segment, provenance=provenance, phase="pilot", measurement=tolerance
    )
    result = measure(prepare(x, u, left, a, u, right, a, rec, 1))

    # Along c=(-1,0,1), alpha is the CE gradient and beta its curvature.
    e = math.exp(eps)
    alpha = math.expm1(eps) / (2 + e)
    beta = (1 + e) / (2 + e) - alpha**2
    want = abs(alpha) / math.sqrt(beta * beta * (k + 1) + 2 * alpha * beta + alpha**2)

    assert result["eta_status"] == "resolved" and abs(result["eta_f"] - want) < 2e-15
    sigma = torch.linalg.svdvals(result["matrices"]["residual"])
    assert torch.allclose(
        sigma, torch.full_like(sigma, abs(alpha)), atol=1e-15, rtol=1e-12
    )

    row = dict(k=k, epsilon=eps, alpha=alpha, beta=beta, exact_expression_eta=want)
    row.update(measured_eta=result["eta_f"], matrix_status=result["matrix_status"])
    row["numerical_rank"] = int((sigma > 1e-12).sum())
    return row


def main(path):
    """Export small-residual examples, distinguishing numerical and exact rank."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    torch.set_num_threads(1)
    rows = []
    for k in (3, 11):
        for eps in (0.0, 1 / 8, 1 / 128, 1 / 1024):
            rows.append(_case(k, eps))

    with path.open("x") as f:
        json.dump(rows, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
