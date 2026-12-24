"""Check error orderings, normalized spectra and split-sample medians.

Binary64 values become exact fractions before taking deviations. This arithmetic
is independent of the float-based table check and rounds only the final maxima.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from statistics import median

from relu_jump.reporting import population
from relu_jump.reporting.verify import DATA, csv_rows, indexed, require, verify_hashes


def _spectral_event(key, e, spectra, archived, excluded, residual, block):
    """Store exact normalized deviations or classify a signed-residual fallback."""
    if e["matrix_status"] != "checked_fp64":
        require(e["network"] == "C", "exception")
        require(e["matrix_status"] == "ce_interval_fallback", "exception")

        failure = {"residual": ["signed_frobenius_ok"]}
        require(archived[key]["failed_tests"] == failure, "exception")
        excluded.append(key)
        return

    s = spectra[key]
    k, m = int(e["k"]), 12 if e["network"] == "A" else 24

    level, alpha = F(s["L"]), abs(F(s["alpha"]))
    require(level > 0 and alpha > 0 and 0 < k <= m, "scales")

    require(
        len(s["residual_sv"]) == m
        and len(s["slice_sv"]) == (m if e["series"] == "2" else k),
        "axes",
    )

    # Compare each stored binary64 value as a rational before rounding the maximum.
    values = sorted(map(F, s["residual_sv"]), reverse=True)
    residual[key] = max(
        abs(x - (level if i < k else 0)) / level for i, x in enumerate(values)
    )

    if k > 2:
        distances = sorted(abs(F(x) - alpha) / alpha for x in s["slice_sv"])
        block[key] = distances[k - 3]  # largest of the k-2 nearest values


def _collect_spectra(events, responses, controls, spectra, archived):
    """Join response/control identities and collect per-event spectral populations."""
    groups = defaultdict(list)
    residual: dict[str, F] = {}
    block: dict[str, F] = {}
    excluded: list[str] = []

    for key, e in events.items():
        group = (e["series"], e["network"], e["dataset"], e["seed"])
        groups[group].append(key)
        fields = ("network", "dataset", "seed", "selection_rank", "matrix_status")

        require(
            all(e[f] == responses[key][f] == controls[key][f] for f in fields),
            "identity",
        )

        _spectral_event(key, e, spectra, archived, excluded, residual, block)

    return groups, residual, block, excluded


def _check_populations(groups, residual, block, excluded, spectra):
    """Require the fixed 27-run composition and distinct spectral denominators."""
    require(len(excluded) == 4 and len(residual) == 320, "spectra")
    require(residual.keys() == spectra.keys(), "spectra")

    require(
        len(block) == 317
        and max(max(residual.values()), max(block.values())) < F(1, 10**6),
        "relative deviations",
    )

    require(len(groups) == 27 and all(len(g) == 12 for g in groups.values()), "runs")
    cells = Counter(key[:3] for key in groups)

    expected = {
        ("2" if net != "C" and ds != "kmnist" else "3", net, ds): 3
        for net in "ABC"
        for ds in ("digits", "fashion_mnist", "kmnist")
    }

    require(cells == expected, "series composition")


def _control_stability(kind, groups, responses, controls):
    """Compare half-sample and pooled control-minus-response run-median gaps."""
    runs = []
    for group, keys in groups.items():
        actual = median(F(float(responses[k]["R"])) for k in keys)
        samples = [controls[k]["control"][kind] for k in keys]

        require(
            all(c["n"] == 16384 and len(c["half"]) == 2 for c in samples),
            "sample coverage",
        )

        # Keep the two 8192-vector checks distinct from the pooled 16384-vector median.
        gaps = [
            median(F(c["half"][i]["q50"]) for c in samples) - actual for i in (0, 1)
        ]
        gaps.append(median(F(c["q50"]) for c in samples) - actual)
        require(all(gaps), "run tie")

        runs.append((group, gaps))
    flips = [g for g, d in runs if d[0] * d[1] < 0]

    require(
        len(flips) == (1 if kind == "row" else 0),
        "unexpected split-sample sign changes",
    )
    medians = [100 * median(d[i] for _, d in runs) for i in range(3)]

    return dict(
        flipped_runs=flips,
        halves_pp=list(map(float, medians[:2])),
        pooled_pp=float(medians[2]),
    )


def check():
    """Summarize both event populations and check spectra and controls on the sample.

    Spectral normalization is per event. Control gaps are run-median differences,
    then a median over runs in percentage points; the two halves remain distinct.
    """
    verify_hashes(DATA)

    events = {
        e["event_key"]: e
        for e in csv_rows(DATA, "events.csv")
        if e["series"] in ("2", "3")
    }

    responses = indexed(DATA, "response.csv")
    controls = indexed(DATA, "controls.jsonl")
    spectra = indexed(DATA, "spectra.jsonl")
    archived = indexed(DATA, "archived.jsonl")
    settings = json.loads((DATA / "protocol.json").read_bytes())["controls"]

    require(
        len(events) == 324 and events.keys() == responses.keys() == controls.keys(),
        "coverage",
    )

    require(
        (settings["halves"], settings["samples_per_half"]) == (2, 8192), "sample sizes"
    )

    groups, residual, block, excluded = _collect_spectra(
        events, responses, controls, spectra, archived
    )
    _check_populations(groups, residual, block, excluded, spectra)
    result: dict = {"series": {}, "exceptions": excluded, "controls": {}}

    for series in ("2", "3"):
        selected_keys = {k for k in events if events[k]["series"] == series}
        counts = dict(runs=len(selected_keys) // 12, selected=len(selected_keys))

        counts.update(
            residual=len(selected_keys & residual.keys()),
            block=len(selected_keys & block.keys()),
        )
        result["series"][series] = counts

    for label, deviations in [
        ("residual_over_L", residual),
        ("slice_over_abs_alpha", block),
    ]:
        key = max(deviations, key=deviations.__getitem__)

        result[label] = dict(
            count=len(deviations), maximum=float(deviations[key]), event_key=key
        )
    for kind in ("sphere", "normal", "row"):
        result["controls"][kind] = _control_stability(kind, groups, responses, controls)

    result["population"] = population.verify()
    return result


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
