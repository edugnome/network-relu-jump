"""Measure agreement between independent estimates of eta.

Compare high-precision eta with the ratio from reduced derivatives and with
the norm–angle identity for H = G + E. Compute medians by seed and rank
correlations by measurement status.
"""

import json
import math
import statistics
import sys
from pathlib import Path


def jl(p):
    """Decode an event journal into its ordered JSON records."""
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def rho(x, y):
    """Compute descriptive Spearman correlation using average ranks for ties."""

    def ranks(z):
        """Assign each observation its average one-based rank within equal values."""
        s = sorted(z)
        return [(s.index(v) + len(s) - s[::-1].index(v)) / 2 for v in z]

    return statistics.correlation(ranks(x), ranks(y))


def _verify_labels(events, official, budgets):
    """Match event IDs, seeds, ranks and measurement statuses across calculations."""
    assert len(events) == 120 and set(official) == {e["key"] for e in events}
    for e in events:
        q = official[e["key"]]
        b = budgets[e["key"]]

        observed = e["admitted"], e["seed"], e["rank"]
        expected = q["measured"], q["seed"], q["rank"]
        assert observed == expected and q["measured"] == b["official_pass"]


def _seed_contrasts(events):
    """Compare point-estimate and compressed-AD threshold decisions within each seed."""
    seed_rows = []
    maxerr = 0.0

    for s in sorted({e["seed"] for e in events}):
        subset = [e for e in events if e["seed"] == s]
        assert len(subset) == 12

        vals = [float(e["eta100"]) for e in subset]
        ad = [float(e["compressed_AD64"]["eta"]) for e in subset]
        med = statistics.median(vals)
        assert (med > 0.1) == (statistics.median(ad) > 0.1)
        assert all((0.1 < v) == (0.1 < a) for v, a in zip(vals, ad))

        maxerr = max(maxerr, max(abs(v - a) for v, a in zip(vals, ad)))
        row = dict(seed=s, median=med, above=med > 0.10)
        row["measured"] = sum(e["admitted"] for e in subset)
        seed_rows.append(row)

    return seed_rows, maxerr


def _group_contrast(rows, budgets):
    """Verify the norm/angle identity and describe budget association in one group."""
    vals = [float(e["eta100"]) for e in rows]
    ratios = [float(e["G_norm"]) / float(e["E_norm"]) for e in rows]

    cs = [
        float(e["inner_GE"]) / (float(e["G_norm"]) * float(e["E_norm"])) for e in rows
    ]

    # Divide ||G+E||² by ||E||² before taking the reciprocal square root.
    assert all(
        abs(1 / math.sqrt(1 + r * r + 2 * r * c) - v) < 1e-12
        for r, c, v in zip(ratios, cs, vals)
    )

    result = dict(n=len(rows), median_eta=statistics.median(vals))
    result.update(
        above=sum(v > 0.10 for v in vals), median_G_to_E=statistics.median(ratios)
    )

    result["median_cos"] = statistics.median(cs)

    result["rho_gate_eta_descriptive"] = rho(
        [budgets[e["key"]]["active"]["ratio"] for e in rows], vals
    )
    return result


def _dataset_contrasts(events, budgets):
    """Contrast all, admitted and rejected events while retaining equal-weight seeds."""
    seed_rows, maxerr = _seed_contrasts(events)
    groups = {}
    partitions = [("all", events), ("admitted", [e for e in events if e["admitted"]])]
    partitions.append(("rejected", [e for e in events if not e["admitted"]]))

    for group, rows in partitions:
        groups[group] = _group_contrast(rows, budgets)

    answer = {"post_hoc_above_seed_count": sum(e["above"] for e in seed_rows)}
    answer["median_of_seed_medians"] = statistics.median(e["median"] for e in seed_rows)
    answer["max_abs_eta_difference_between_algorithms"] = maxerr
    answer.update(groups=groups, seeds=seed_rows)
    return answer


def main(base, orig, out):
    """Join the diagnostic results by event and retain each measurement status."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    rr = jl(base / "mp-ce/events.jsonl")
    budgets = {z["key"]: z for z in jl(base / "budget/result/events.jsonl")}
    answer = {}

    for name in ("digits", "fashion_mnist"):
        official = {
            z["key"]: z for z in jl(orig / "verified" / f"{name}-observations.jsonl")
        }

        events = [e for e in rr if e["dataset"] == name]
        _verify_labels(events, official, budgets)
        result = _dataset_contrasts(events, budgets)
        answer[name] = result

        above = result["post_hoc_above_seed_count"]
        median = result["median_of_seed_medians"]
        error = result["max_abs_eta_difference_between_algorithms"]
        print(name, above, median, error, result["groups"])

    with out.open("x") as f:
        json.dump(answer, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main(*(Path(s) for s in sys.argv[1:]))
