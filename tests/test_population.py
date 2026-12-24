"""Check coverage and strict comparisons on the paired ReLU measurements."""

import json
from fractions import Fraction
from statistics import median

import pytest

from relu_jump.reporting import population
from relu_jump.reporting.verify import DATA, csv_rows, indexed, run_name


def test_population_and_sample():
    """The first twelve ranks give the panel used in the four paper tables."""
    summary = population.summarize(csv_rows(DATA, "population.csv"))
    selected, full = summary["selected"], summary["all"]
    fields = "n R_lt_eta R_gt_eta R_gt_one separated_runs".split()

    assert tuple(selected[k] for k in fields) == (324, 282, 42, 1, 27)
    assert tuple(full[k] for k in fields) == (3909, 3468, 441, 20, 27)
    assert selected["min_gap_pp"] == pytest.approx(1.185535411214363)
    assert full["min_gap_pp"] == pytest.approx(2.818056109194301)

    runs = full["per_run"]
    assert len(runs) == 27 and runs.keys() == selected["per_run"].keys()
    assert all(selected["per_run"][name]["n"] == 12 for name in runs)
    assert all(r["median_eta_lo"] > r["median_R_hi"] for r in runs.values())


def test_measurements_match_candidate_order_and_selected_norms():
    """Join every measurement to the detector and both selected-event tables."""
    rows = csv_rows(DATA, "population.csv")
    runs = {run_name(r) for r in csv_rows(DATA, "runs.csv") if r["series"] != "1"}
    found = [r for r in csv_rows(DATA, "candidates.csv") if r["run"] in runs]

    for row, candidate in zip(rows, found, strict=True):
        assert candidate.items() <= row.items()

    events = indexed(DATA, "events.csv")
    responses = indexed(DATA, "response.csv")
    selected = {r["event_key"]: r for r in rows if int(r["rank"]) <= 12}
    assert selected.keys() == responses.keys()

    for key, row in selected.items():
        event, norms = events[key], responses[key]
        assert row["rank"] == event["selection_rank"]
        for field in ("direction", "k", "eta_lo", "eta_hi"):
            assert row[field] == event[field]

        for name, alias in (("M_step", "a"), ("E_step", "e"), ("R", "R")):
            for side in ("_lo", "_hi"):
                assert row[name + side] == norms[alias + side]


def test_even_medians_use_both_central_bounds():
    """The gap uses rational medians before conversion to percentage points."""
    rows = csv_rows(DATA, "population.csv")
    name = rows[0]["run"]
    group = [r for r in rows if r["run"] == name]
    assert len(group) == 76

    eta = median(Fraction(float(r["eta_lo"])) for r in group)
    upper = median(Fraction(float(r["R_hi"])) for r in group)
    stats = population.summarize(rows)["all"]["per_run"][name]
    assert stats["gap_pp"] == float(100 * (eta - upper))


@pytest.mark.parametrize("issue", ["missing", "duplicate", "rank", "root", "sample"])
def test_broken_population_inventory(issue):
    """Reject absent, repeated, misranked and misidentified observations."""
    rows = csv_rows(DATA, "population.csv")
    if issue == "missing":
        rows.pop()

    if issue == "duplicate":
        rows[1] = rows[0]
    if issue == "rank":
        rows[12]["rank"] = "14"

    if issue == "root":
        rows[12]["root_f64_hex"] = rows[13]["root_f64_hex"]
    if issue == "sample":
        rows[0]["k"] = "1"

    with pytest.raises(ValueError):
        population.summarize(rows)


@pytest.mark.parametrize("field", ["M_step_lo", "R_hi", "eta_lo", "E_step_hi", "one"])
def test_invalid_interval_comparison(field):
    """Demand positive norms, enclosing ratios and separation from both thresholds."""
    row = csv_rows(DATA, "population.csv")[0]
    if field == "one":
        row.update(eta_lo="2", eta_hi="3", R_hi="1")

    else:
        changes = {"M_step_lo": "0", "R_hi": "nan", "eta_lo": row["R_lo"]}
        row[field] = changes.get(field, "10")
    with pytest.raises(ValueError):
        population.bounds(row)


def test_independent_comparison_records():
    """Relate the direct derivative counts and repeated training to the same runs."""
    evidence = json.loads((DATA.parent / "data/evidence/population.json").read_bytes())
    ad, training = evidence["autograd"], evidence["training"]
    assert ad["n"] == 3909 and ad["mismatches"] == []
    assert ad["R_lt_eta"] == 3468 and ad["R_gt_one"] == 20

    runs = training["per_run"]
    assert training["scanned"] == 69120 and training["states_compared"] == 1755
    assert len(runs) == 27 and sum(r["matched"] for r in runs.values()) == 3909
    assert all(r["ok"] and r["matched"] == r["eligible"] for r in runs.values())

    summary = training["summary"]
    assert summary["selected"] == 324 and summary["tables_match"]


def test_full_window_includes_events_beyond_the_first_twelve():
    """The detector and interval calculation reproduce every rank in a digits run."""
    from relu_jump.experiments import population as experiment

    run = population.article_runs()[0]
    actual = experiment._run(run)
    rows = csv_rows(DATA, "population.csv")
    reference = [row for row in rows if row["run"] == run_name(run)]

    assert len(actual) == len(reference) == 76
    for row, expected in zip(actual, reference, strict=True):
        assert {k: str(v) for k, v in row.items()} == expected


def test_changed_unselected_measurement_prevents_export(tmp_path):
    """Even a valid wider interval outside the sample violates strict replay."""
    from relu_jump.experiments import population as experiment

    rows = csv_rows(DATA, "population.csv")
    rows[12]["eta_hi"] = str(float(rows[12]["eta_hi"]) * 1.00001)
    population.bounds(rows[12])

    with pytest.raises(ValueError, match="population records differ"):
        experiment._export([rows], tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("scale", [0.0, 2.0])
def test_direct_branch_ratios_on_two_active_units(scale):
    """Changing the weight increment at a fixed boundary changes only the step ratio."""
    import torch

    from relu_jump.diagnostics.population_ad import errors

    x = torch.zeros(1, dtype=torch.float64)
    u = x.new_tensor([[0, 1], [0, 1]])
    v = x.new_tensor([[-2, 0, 2]])
    head = x.new_tensor([[1, 0], [0, 0]])

    step = x.new_tensor([[scale, 0, -1]])
    left, right = (u, v - step / 2, head, None), (u, v + step / 2, head, None)
    eta, ratio = errors(left, right, x, 1, 0, 0.5)
    assert eta == pytest.approx((2 / 3) ** 0.5)
    assert ratio == pytest.approx(scale)


def test_ordering_changes_cannot_cancel_in_totals():
    """Two opposite reversals preserve the count and identify both mismatched rows."""
    from relu_jump.diagnostics.population_ad import check

    rows = csv_rows(DATA, "population.csv")
    a = next(r for r in rows if float(r["R_hi"]) < float(r["eta_lo"]))
    b = next(r for r in rows if float(r["R_lo"]) > float(r["eta_hi"]))

    report = check([(a, 0.1, 0.2), (b, 0.2, 0.1)])
    assert report["R_lt_eta"] == 1
    assert report["mismatches"] == [a["event_key"], b["event_key"]]


@pytest.mark.parametrize("ratio", [0.5, 1.0, float("nan"), float("inf")])
def test_direct_comparisons_require_finite_distinct_values(ratio):
    """An equality or nonfinite result cannot certify a strict ordering."""
    from relu_jump.diagnostics.population_ad import check

    row = csv_rows(DATA, "population.csv")[0]
    with pytest.raises(ValueError, match="nonfinite|unresolved"):
        check([(row, 0.5, ratio)])


def test_population_output_and_worker_limits(tmp_path):
    """Reject invalid worker counts, existing output and reference directories."""
    from relu_jump.experiments import population as experiment

    for jobs in ("0", "28"):
        with pytest.raises(ValueError, match="workers"):
            experiment.main(["--output", str(tmp_path / "unused"), "--jobs", jobs])

    with pytest.raises(FileExistsError):
        experiment.main(["--output", str(tmp_path)])
    with pytest.raises(ValueError, match="protected directory"):
        experiment.main(["--output", str(DATA)])
    assert not list(tmp_path.iterdir())
