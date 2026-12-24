"""Check independent diagnostic measurements and the precision of reported values."""

from collections import defaultdict
from fractions import Fraction
from statistics import median


def need(ok, what):
    """Reject an inconsistent diagnostic, precision, or spectral observation."""
    if not ok:
        raise ValueError(what)


def _diagnostic_event(e, d, record):
    """Match a high-precision interval to the same event and its FP64 result."""
    fields = [("dataset", "dataset"), ("seed", "seed"), ("rank", "selection_rank")]

    fields += [
        ("example", "example_id"),
        ("before", "step_before"),
        ("after", "step_after"),
    ]

    fields += [("neuron", "neuron"), ("label", "label")]
    fields += [("k", "k"), ("direction", "direction")]

    need(
        d["post_hoc"] is True and d["exact_gate_checked"] is True, "diagnostic identity"
    )
    need(all(str(d[f]) == e[g] for f, g in fields), "diagnostic identity")

    measured = e["old_eta_status"] == "resolved"
    need(d["admitted"] == measured == (d["official"] is not None), "original decision")
    need(record["old_reason"] == d["reason"], "original decision")
    need((d["official"] or {}).get("eta") == record["old_eta"], "original decision")

    lo, hi = map(Fraction, d["eta_interval"])
    value = Fraction(d["eta100"])
    need(0 < lo <= value <= hi, "diagnostic interval")
    need(lo <= Fraction(d["eta60"]) <= hi, "diagnostic interval")
    need(hi - lo < value / 10**30, "diagnostic interval")

    ad = Fraction(d["compressed_AD64"]["eta"])
    need(abs(ad - value) < Fraction(1, 10**12), "diagnostic AD")

    need(
        (hi < Fraction(1, 10) or lo > Fraction(1, 10))
        and (10 * value > 1) == d["above_10pct"] == (10 * ad > 1),
        "diagnostic threshold",
    )

    return lo, value, hi, ad


def first_series(events, archive, diagnostic):
    """Compare high-precision and reduced estimates on the full diagnostic panel.

    Exact fractions bracket the high-precision ratio and preserve strict
    threshold decisions before the per-run median is rounded for display.
    """
    first = {e["event_key"]: e for e in events if e["series"] == "1"}
    need(len(first) == 240 and first.keys() == diagnostic.keys(), "diagnostic coverage")
    runs = defaultdict(list)

    for key, e in first.items():
        runs[e["dataset"], e["seed"]].append(
            _diagnostic_event(e, diagnostic[key], archive[key])
        )

    need(
        len(runs) == 20 and all(len(g) == 12 for g in runs.values()),
        "diagnostic groups",
    )

    for ds, expected, pct in [("digits", 2, "7.82"), ("fashion_mnist", 7, "13.42")]:
        groups = [g for (name, _), g in runs.items() if name == ds]
        need(len(groups) == 10, "diagnostic runs")
        for col in range(4):
            medians = [median(r[col] for r in g) for g in groups]

            need(
                sum(10 * x > 1 for x in medians) == expected
                and round(median(medians) * 100, 2) == Fraction(pct),
                "diagnostic medians",
            )


def _response_groups(events, responses, controls):
    """Group the later panel by cell and run while validating control ordering."""
    later = {e["event_key"]: e for e in events if e["series"] in ("2", "3")}

    need(
        len(later) == 324 and later.keys() == responses.keys() == controls.keys(),
        "response panel",
    )

    groups: defaultdict[tuple[str, str], defaultdict[str, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    order = [0, 0, 0]

    for key, e in later.items():
        groups[e["network"], e["dataset"]][e["seed"]].append(key)
        q = controls[key]["control"]
        a, b = q["other"]["q50"], q["sphere"]["q50"]
        r = float(responses[key]["R"])

        need(a < b and r != a and r != b, "control tie or order")

        order[int(r > a) + int(r > b)] += 1
    need(order == [180, 113, 31], "control partition")
    need(len(groups) == 9, "network/dataset pairs")
    return later, groups


def _median_precision(later, responses, groups):
    """Require interval endpoints to yield the same printed cell-median percent."""
    for cell in groups.values():
        need(len(cell) == 3 and all(len(g) == 12 for g in cell.values()), "run size")
        for data, field in ((later, "eta"), (responses, "R"), (later, "f")):
            printed = set()

            for suffix in ("_lo", "", "_hi"):
                values = [
                    median(Fraction(float(data[k][field + suffix])) for k in g)
                    for g in cell.values()
                ]

                printed.add(round(100 * median(values), 2))
            need(len(printed) == 1, "printed median precision: " + field)


def _relative_spectra(later, spectra):
    """Normalize event spectral deviations by L or |alpha| before taking maxima."""
    residual, sliced = [], []
    for key, s in spectra.items():
        k, level, alpha = int(later[key]["k"]), s["L"], abs(s["alpha"])
        need(level > 0 and alpha > 0, "nonzero spectral scale")

        errors = (
            abs(x - (level if i < k else 0)) for i, x in enumerate(s["residual_sv"])
        )
        residual.append(max(errors) / level)

        if k > 2:
            sliced.append(sorted(abs(x - alpha) for x in s["slice_sv"])[k - 3] / alpha)

    need(
        len(residual) == 320 and len(sliced) == 317 and max(residual + sliced) < 1e-6,
        "relative spectral summary",
    )


def reported_precision(events, spectra, responses, controls):
    """Check rounding and relative spectral errors for the two main series.

    Compute run medians before combining runs within a cell. Divide absolute
    errors by L for the residual and by |alpha| for the bias–weight slice.
    """
    later, groups = _response_groups(events, responses, controls)
    _median_precision(later, responses, groups)
    _relative_spectra(later, spectra)
