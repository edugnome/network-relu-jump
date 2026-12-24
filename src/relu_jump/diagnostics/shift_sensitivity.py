"""Measure ideal constant-logit-shift sensitivity of the contraction budget.

Centering the logit range minimizes its absolute bound Z, while exact CE
probabilities, derivatives and physical network directions remain unchanged.
Compare the original and centered error estimates on the same events.
"""

import json
import statistics
import sys
from pathlib import Path


def _shifted_budget(r):
    """Recompute branch budget ratios at the ideal range-centered logit scale."""
    z = max(1.0, r["scales"]["zspan"] / 2)
    a = r["active"]
    factor = a["Z"] / z

    # The same constant shifts both endpoints: J, CE p/K and P+C stay fixed.
    high = max(
        max(s["non_ZS_ratio"], s["gamma"] * s["S"] * z * 1e11) if s["live"] else 0
        for s in (r["active"], r["inactive"])
    )

    return factor, high


def _dataset_summary(rr):
    """Count the extra events that would meet the tolerance after centering."""
    old = [r for r in rr if r["official_pass"]]
    new, factors = [], []

    for r in rr:
        factor, high = _shifted_budget(r)
        factors.append(factor)

        if high <= 1:
            new.append(r)

    assert {r["key"] for r in old} <= {r["key"] for r in new}
    result: dict = dict(
        official=len(old), minimum_Z_extra_admissions=len(new) - len(old)
    )
    result["ideal_remaining_refused"] = len(rr) - len(new)

    result["old_to_min_Z_median"] = statistics.median(factors)
    result["newly_nonempty"] = sorted(
        {r["seed"] for r in new} - {r["seed"] for r in old}
    )
    return result


def main(path, out):
    """Export constant-shift sensitivity for the fixed diagnostic event list."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows) == 240
    answer = {}
    for name in ["digits", "fashion_mnist"]:
        rr = [r for r in rows if r["dataset"] == name]

        answer[name] = _dataset_summary(rr)
    with out.open("x") as f:
        json.dump(answer, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(answer, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
