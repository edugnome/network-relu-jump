"""Summarize MP enclosures and point estimates with seed as the descriptive unit.

Decimal arithmetic retains interval endpoints and threshold decisions while
finite-difference truncation errors remain a separate summary.
"""

import csv
import hashlib
import json
import sys

# isort: split
from decimal import Decimal as D
from decimal import localcontext
from pathlib import Path
from typing import Any

T = D("0.10")


def dec(x):
    """Convert floats exactly to Decimal, preserving their represented binary value."""
    return D.from_float(x) if isinstance(x, float) else D(x)


def med(xs):
    """Average the central sorted Decimal values, or return None for an empty sample."""
    a = sorted(xs)
    return None if not a else (a[(len(a) - 1) // 2] + a[len(a) // 2]) / 2


def fmt(x):
    """Format an optional decimal statistic to eighteen significant digits."""
    return None if x is None else format(x, ".18g")


def enc(x):
    """Encode Decimal as text without changing other value types."""
    return str(x) if isinstance(x, D) else x


def desc(events):
    """Describe event eta values and verify their strict 0.10 threshold labels."""
    a = [D(z["eta100"]) for z in events]
    n = len(a)

    tags = [z["above_10pct"] for z in events]
    if not n:
        return dict(n=0, median=None, above=0, fraction_above=None)

    assert all(v == (t > T) for v, t in zip(tags, a))
    result = dict(n=n, median=fmt(med(a)), above=sum(tags))

    result.update(
        fraction_above=fmt(D(sum(tags)) / n), min=fmt(min(a)), max=fmt(max(a))
    )

    return result


def maxfield(rows, path):
    """Locate the largest Decimal value at a slash-separated field path."""

    def get(row):
        """Traverse a nested event field and convert its value without FP64 rounding."""
        v = row

        for k in path.split("/"):
            v = v[k]

        return dec(v)

    w = max(rows, key=get)
    return dict(value=fmt(get(w)), key=w["key"], seed=w["seed"], rank=w["rank"])


def keydesc(z):
    """Retain event identity, admission and both enclosed and point-estimated eta."""
    return {
        k: z[k] for k in ("key", "seed", "rank", "admitted", "eta_interval", "eta100")
    }


def main(out):
    """Summarize results using a 140-digit Decimal context for endpoint comparisons."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    with localcontext() as context:
        context.prec = 140

        return _summarize(out)


def _seed_summary(dataset, s, e):
    """Keep the seed median inside the median of outward interval endpoints."""

    o = [z for z in e if z["admitted"]]
    r = [z for z in e if not z["admitted"]]
    full, yes, no = desc(e), desc(o), desc(r)

    lo, hi = [med([D(z["eta_interval"][i]) for z in e]) for i in (0, 1)]
    mp60 = med([D(z["eta60"]) for z in e])
    mp100 = med([D(z["eta100"]) for z in e])
    ad = med([dec(z["compressed_AD64"]["eta"]) for z in e])

    assert (
        lo <= mp60 <= hi
        and lo <= mp100 <= hi
        and (mp100 > T) == (lo > T) == (hi > T) == (ad > T)
    )

    off = med([dec(z["official"]["eta"]) for z in o])
    result = dict(dataset=dataset, seed=s, selected=12)
    result.update(median100=fmt(mp100), median60=fmt(mp60), median_AD64=fmt(ad))
    result.update(median_low=str(lo), median_high=str(hi), above_10pct=int(mp100 > T))

    result.update(
        event_count_above=full["above"],
        event_fraction_above=full["fraction_above"],
        admitted_count=yes["n"],
    )

    result.update(
        admitted_above=yes["above"],
        admitted_fraction=yes["fraction_above"],
        admitted_median=yes["median"],
    )

    result.update(
        official_admitted_median=fmt(off),
        rejected_count=no["n"],
        rejected_above=no["above"],
    )

    result.update(rejected_fraction=no["fraction_above"], rejected_median=no["median"])

    return result


def _cohort_summary(pool, cohortrows):
    """Describe events separately from the ten equally weighted seed medians."""

    pos = sum(z["above_10pct"] for z in cohortrows)
    o = [z for z in pool if z["admitted"]]
    r = [z for z in pool if not z["admitted"]]
    near_seed = min(cohortrows, key=lambda z: abs(D(z["median100"]) - T))

    nearest = min(pool, key=lambda z: abs(D(z["eta100"]) - T))
    alpha = min(pool, key=lambda z: abs(D(z["alpha"])))

    nearest_o = min(o, key=lambda z: abs(D(z["eta100"]) - T))
    nearest_r = min(r, key=lambda z: abs(D(z["eta100"]) - T))

    margins = [
        min(abs(D(a) - T), abs(D(b) - T)) for a, b in (z["eta_interval"] for z in pool)
    ]

    widths = [D(z["eta_interval"][1]) - D(z["eta_interval"][0]) for z in pool]

    assert all(
        (D(a) > T) == (D(b) > T) == z["above_10pct"]
        for z in pool
        for a, b in [z["eta_interval"]]
    )

    assert all((z["compressed_AD64"]["eta"] > 0.1) == z["above_10pct"] for z in pool)

    sdict = dict(all_events=desc(pool), admitted=desc(o), rejected=desc(r))
    sdict.update(positive_seed_medians=pos, seeds=10)
    changes = []

    for z in cohortrows:
        if z["official_admitted_median"] is not None:
            changed = (D(z["official_admitted_median"]) > T) != bool(z["above_10pct"])
            if changed:
                changes.append(z["seed"])

    sdict["official_comparable_seed_median_sign_changes"] = changes

    sdict.update(
        closest_event=keydesc(nearest),
        closest_admitted=keydesc(nearest_o),
        closest_rejected=keydesc(nearest_r),
    )

    sdict.update(
        closest_seed=near_seed,
        min_event_threshold_margin_lower_bound=str(min(margins)),
        max_event_interval_width=fmt(max(widths)),
    )

    sdict.update(
        min_k=min((z["k"] for z in pool)),
        max_k=max((z["k"] for z in pool)),
        k_zero=sum((z["k"] == 0 for z in pool)),
    )

    sdict.update(
        alpha_abs_lt_1e_10=sum((z["alpha_abs_lt_1e_10"] for z in pool)),
        min_abs_alpha=dict(key=alpha["key"], abs_value=fmt(abs(D(alpha["alpha"])))),
        max_alpha_cancel_factor=maxfield(pool, "alpha_cancel_factor"),
    )

    sdict.update(
        max_H2_cancel_factor=maxfield(pool, "H2_sum_cancel_factor"),
        min_H_norm=fmt(min((D(z["H_norm"]) for z in pool))),
        max_60_100_abs_eta=maxfield(pool, "diff_abs_60_100"),
    )

    fields: tuple[str, ...] = (
        "eta_abs_error",
        "eta_fraction_of_radius",
        "E_abs_error",
    )

    fields += ("E_fraction_of_radius",)
    fields += ("H_abs_error", "H_fraction_of_radius", "alpha_abs_error")

    sdict["max_official_discrepancies"] = {
        k: maxfield(o, "official/" + k) for k in fields
    }

    fields = ("abs_eta", "abs_H", "abs_E")
    fields += ("signed_H_diff_F", "signed_G_diff_F", "signed_E_diff_F")
    errors = {}
    for group, ee in [("admitted", o), ("rejected", r)]:
        errors[group] = {k: maxfield(ee, "compressed_AD64/" + k) for k in fields}

    sdict["max_abs_AD64_error"] = errors

    return sdict


def _fd_summary(w):
    """Separate finite-difference truncation errors from interval widths."""

    sweeps = [c[side]["sweep"] for c in w["checks"] for side in ("active", "inactive")]

    maxerr = {}

    for delta in ("1e-4", "1e-8", "1e-14", "1e-20"):
        maxerr[delta] = {
            k: fmt(max(D(y[k]) for sw in sweeps for y in sw if y["delta"] == delta))
            for k in ("abs_H", "abs_G", "abs_J")
        }

    signed_E = [D(c["jump_E_fast"]) for c in w["checks"]]

    assert (
        any(q > 0 for q in signed_E)
        and any(q < 0 for q in signed_E)
        and any(q == 0 for q in signed_E)
    )

    result = dict(dataset=w["task"], seed=w["seed"], rank=w["rank"])

    result.update(
        admitted=w["admitted"], n_directions=len(w["checks"]), max_abs_by_step=maxerr
    )

    result.update(
        max_signed_jump_error=fmt(
            max((D(c["max_jump_abs_error"]) for c in w["checks"]))
        )
    )

    return result


def _summarize(out):
    """Export seed summaries, witness errors and diagnostic input hashes."""
    es = [json.loads(b) for b in (out / "events.jsonl").open()]
    fd = [json.loads(b) for b in (out / "fd.jsonl").open()]

    prov = json.loads((out / "provenance.json").read_text())
    assert len(es) == len(set(z["key"] for z in es)) == prov["counts"]["events"] == 240
    assert all(z["post_hoc"] and z["exact_gate_checked"] for z in es)

    summaries: dict[str, Any] = dict(post_hoc=True)

    summaries["precision_comparison"] = (
        "two point estimates (60/100 dps) and mpmath.iv enclosing arithmetic "
        "(50 dps), distinct from truncation error of finite differences"
    )

    summaries.update(binding=prov["binding"], tasks={}, FD={})

    rows = []

    for dataset, ss in [
        ("digits", range(101, 111)),
        ("fashion_mnist", range(201, 211)),
    ]:
        pool = [z for z in es if z["dataset"] == dataset]

        assert len(pool) == 120

        for seed in ss:
            events = [z for z in pool if z["seed"] == seed]
            assert sorted(z["rank"] for z in events) == list(range(1, 13))
            rows.append(_seed_summary(dataset, seed, events))

        cohortrows = [z for z in rows if z["dataset"] == dataset]
        summaries["tasks"][dataset] = _cohort_summary(pool, cohortrows)

    with (out / "seeds.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    assert len(fd) == 4 and {z["key"] for z in fd} == set(prov["witnesses"])

    for witness in fd:
        summaries["FD"][witness["key"]] = _fd_summary(witness)

    summaries["data_sha256"] = {
        fn: hashlib.sha256((out / fn).read_bytes()).hexdigest()
        for fn in ("events.jsonl", "fd.jsonl", "seeds.csv", "provenance.json")
    }

    with (out / "summary.json").open("x") as f:
        json.dump(summaries, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
