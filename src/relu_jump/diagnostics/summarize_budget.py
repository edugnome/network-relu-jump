"""Summarize how the per-entry tolerance affects admission on a fixed event list.

Each row compares a branch's estimated rounding scale with the same tolerance.
Within-run correlations use centered ranks so differences between runs drop out.
"""

import csv
import hashlib
import json
import math
import os

# isort: split
import sys
from collections import Counter
from pathlib import Path
from statistics import correlation, mean, median

COHORTS = ("digits", "fashion_mnist")
MULT = (1, 2, 5, 10, 100)
Q = (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)

ABLATIONS = ("non_ZS_ratio", "no_Z_ratio", "PC_ratio")
TERMS: tuple[str, ...] = ("d", "gamma", "P", "C", "PC", "U", "V")
TERMS += ("PA", "UV", "Z", "S", "ZS", "M", "ratio")
TERMS += ABLATIONS + ("ZS_over_runner", "X", "B", "Amax", "Wmax", "live")
SCALES = ("zmax", "zspan", "zmean", "pmax", "Kmax")


def quant(v, p):
    """Interpolate at p(n-1), returning None for an empty empirical sample."""
    if not v:
        return None

    s = sorted(v)
    t = (len(s) - 1) * p
    i = math.floor(t)
    return s[i] + (t - i) * (s[math.ceil(t)] - s[i])


def ranks(xs):
    """Assign tied observations the average of their one-based ranks."""
    by: dict[float, list[int]] = {}
    for j, x in enumerate(xs):
        by.setdefault(x, []).append(j)

    ret = [0.0] * len(xs)
    n = 0

    for _, ix in sorted(by.items()):
        for j in ix:
            ret[j] = n + (len(ix) + 1) / 2
        n += len(ix)
    return ret


def _feature(row, field):
    """Retrieve geometry, logit-scale or active-branch features from one event."""
    if field == "k":
        return row[field]
    source = "scales" if field in row["scales"] else "active"
    return row[source][field]


def assoc(rows, feature):
    """Correlate active budget ratios with pooled and seed-centered ranks."""
    x = [_feature(row, feature) for row in rows]
    y = [row["active"]["ratio"] for row in rows]
    if len(set(x)) == 1:
        return None, None

    rho = correlation(ranks(x), ranks(y))
    xx: list[float] = []
    yy: list[float] = []

    for seed in sorted({r["seed"] for r in rows}):
        ix = [j for j, r in enumerate(rows) if r["seed"] == seed]
        a, b = ranks([x[j] for j in ix]), ranks([y[j] for j in ix])
        xx.extend(v - mean(a) for v in a)
        yy.extend(v - mean(b) for v in b)

    within = correlation(xx, yy) if max(xx) > min(xx) and max(yy) > min(yy) else None
    return rho, within


def save(out, fn, rows):
    """Create a CSV table whose columns follow the first row's field order."""
    with (out / fn).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def countstr(xs):
    """Encode category frequencies as a stable compact JSON cell."""
    return json.dumps(Counter(xs), sort_keys=True, separators=(",", ":"))


def _sensitivity(rows, cohort):
    """Count event and seed coverage under each tolerance multiplier."""
    n_seeds = len({r["seed"] for r in rows})

    for m in MULT:
        passed = [r for r in rows if m in r["pass"]]
        row = dict(
            dataset=cohort, cutoff_multiplier=m, passes=len(passed), total=len(rows)
        )

        row["seeds_with_any"] = len({r["seed"] for r in passed})
        row.update(total_seeds=n_seeds, ratio_cutoff=m)
        yield row


def _seeds(rows, cohort):
    """Describe budget ratios and passing counts within each fixed seed."""
    for seed in sorted({r["seed"] for r in rows}):
        one = [r for r in rows if r["seed"] == seed]
        ratios = [r["active"]["ratio"] for r in one]
        row = dict(dataset=cohort, seed=seed, n=len(one))

        row.update({f"pass_{m}": sum(m in r["pass"] for r in one) for m in MULT})
        row.update(
            ratio_min=min(ratios), ratio_med=median(ratios), ratio_max=max(ratios)
        )

        row["inactive_med"] = median(r["inactive"]["ratio"] for r in one)
        row["zmax_med"] = median(r["scales"]["zmax"] for r in one)
        row["k_med"] = median(r["k"] for r in one)
        row["live_med"] = median(r["active"]["live"] for r in one)
        yield row


def _associations(rows, cohort):
    """Compare pooled rank correlations with correlations within runs."""
    features = ("k", "live", "zmax", "zspan", "B", "U", "V", "S")

    for field in features + ("pmax", "Kmax", "P", "C", "gamma"):
        between, within = assoc(rows, field)
        row = dict(dataset=cohort, variable=field, response="active_ratio")
        yield dict(**row, rho_all=between, rho_within_seed=within)


def _strata(row):
    """Express active counts both absolutely and relative to layer widths."""
    k, live = row["k"], row["active"]["live"]
    widths = row["widths"]
    counts = dict(k=k, V_live=live)
    return dict(**counts, k_fraction=k / widths[1], V_live_fraction=live / widths[2])


def _groups(rows, cohort):
    """Describe admission and budgets at observed active-count strata."""
    groups: dict[str, dict[float, list]] = {}
    for row in rows:
        for name, value in _strata(row).items():
            groups.setdefault(name, {}).setdefault(value, []).append(row)

    for name, levels in groups.items():
        for level, members in sorted(levels.items()):
            group = dict(dataset=cohort, stratum=name, value=level, n=len(members))
            group["passes"] = sum(bool(r["official_pass"]) for r in members)
            group["seeds"] = len({r["seed"] for r in members})

            group["ratio_median"] = median(r["active"]["ratio"] for r in members)
            group["zmax_median"] = median(r["scales"]["zmax"] for r in members)
            yield group


def _quantiles(sample, cohort, group, side):
    """Compute empirical quantiles from the available values of each field."""
    fields = TERMS + ("k",) + SCALES

    for field in fields:
        if field in TERMS:
            values = [r[side][field] for r in sample if field in r[side]]
        else:
            values = [_feature(r, field) for r in sample]

        assert values or field != "ratio"
        row = dict(dataset=cohort, official_group=group, side=side, variable=field)
        row["n"] = len(values)
        row.update({f"q{round(p * 100):02d}": quant(values, p) for p in Q})
        yield row


def causes(sample, cohort, group, side):
    """Count empty branches as passing and identify dominant paths on live branches."""
    live = [r[side] for r in sample if r[side]["live"]]
    empty = len(sample) - len(live)
    # The rounding margin keeps ratios on the correct side of the cutoff.
    assert all(abs(r[f] - 1) > 1e-12 for r in live for f in ABLATIONS)

    row = dict(dataset=cohort, official_group=group, side=side, n=len(sample))
    row["seeds"] = len({r["seed"] for r in sample})
    row["pass_side"] = sum(1 in r[side]["pass"] for r in sample)
    row["dominant"] = countstr(r[side]["dominant"] for r in sample)
    row["s_source"] = countstr(r["S_source"] for r in live)

    row["pass_without_ZS"] = empty + sum(r["non_ZS_ratio"] <= 1 for r in live)
    row["pass_if_Z1"] = empty + sum(r["no_Z_ratio"] <= 1 for r in live)
    row["fail_with_PC_only"] = sum(r["PC_ratio"] > 1 for r in live)
    row["fail_with_S_only"] = sum(r["gamma"] * r["S"] * 1e11 > 1 for r in live)

    row["first_failure"] = countstr(str(r["first_failure"]) for r in sample)
    return row


def _factors(rows):
    """Factor the ratio of geometric means when the same term dominates all events."""
    factors = ["gamma", "Z", "U", "V", "ratio"]
    geo: list[dict] = []

    for name in COHORTS:
        active = [r["active"] for r in rows if r["dataset"] == name]
        assert all(r["dominant"] == "ZS" and r["S_source"] == "UV" for r in active)

        values = {v: math.exp(mean(math.log(r[v]) for r in active)) for v in factors}
        geo.append(dict(group=name, **values))

    quot = {v: geo[1][v] / geo[0][v] for v in factors}
    product = math.prod(quot[k] for k in factors[:-1])
    assert math.isclose(quot["ratio"], product, rel_tol=1e-12)
    geo.append(dict(group="ratio_Fashion_to_digits", **quot))
    return geo


def _scalars(r):
    """Flatten event identifiers and branch ratios into one descriptive table row."""
    row = {k: r[k] for k in ("dataset", "seed", "rank", "key", "k")}
    row.update(pass_official=r["official_pass"], official_reason=r["official_reason"])
    row.update(first_failure=r["first_failure"], Z=r["scales"]["zmax"])

    keys = ("live", "d", "gamma", "P", "C", "U", "V", "S", "M", "ratio", "dominant")
    for side in ("active", "inactive"):
        row.update({f"{side}_{k}": r[side].get(k) for k in keys})

    row["predictor_ratio"] = r["predictor"]["ratio"]
    row["smallest_passing_multiplier"] = min(r["pass"])
    return row


def _tables(rows):
    """Assemble fixed-cohort sensitivity, association and budget-attribution tables."""
    seeds, thresholds, quantiles = [], [], []
    features, groups, decisions = [], [], []

    for cohort in COHORTS:
        observations = [r for r in rows if r["dataset"] == cohort]

        seeds.extend(_seeds(observations, cohort))
        thresholds.extend(_sensitivity(observations, cohort))
        features.extend(_associations(observations, cohort))
        groups.extend(_groups(observations, cohort))

        for group in ("all", "pass", "fail"):
            sample = observations
            if group != "all":
                passed = group == "pass"
                sample = [r for r in observations if passed == r["official_pass"]]

            for side in ("active", "inactive"):
                quantiles.extend(_quantiles(sample, cohort, group, side))
                decisions.append(causes(sample, cohort, group, side))

    thresholds.extend(_sensitivity(rows, "all"))
    tables = {"seeds": seeds, "sensitivity": thresholds, "quantiles": quantiles}
    tables.update({"associations": features, "by-k-live": groups, "causes": decisions})

    tables.update(
        {"geometric-factors": _factors(rows), "key-scalars": list(map(_scalars, rows))}
    )
    return tables


def main():
    """Verify and tabulate the recorded per-entry error estimates."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    data, out = (Path(arg).resolve() for arg in sys.argv[1:])
    assert not out.is_relative_to(data) and not out.exists()
    threads = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    assert sys.flags.isolated and sys.dont_write_bytecode
    assert all(os.environ[k] == "1" for k in threads)

    raw = (data / "events.jsonl").read_bytes()
    prov = json.loads((data / "provenance.json").read_bytes())
    assert prov["events_sha256"] == hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 240

    tables = _tables(rows)
    out.mkdir(mode=0o700)
    for name, table in tables.items():
        save(out, name + ".csv", table)
    print(f"Summarized {len(rows)} events in {len(tables)} tables.")


if __name__ == "__main__":
    main()
