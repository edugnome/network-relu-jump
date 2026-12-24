"""Check coverage and strict comparisons on the paired ReLU measurements."""

import csv
import json
from fractions import Fraction
from statistics import median

import pytest

from relu_jump.directions import control_summary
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

    comparison = ("R_lt_control", "runs_below_control")
    assert tuple(selected[k] for k in comparison) == (180, 12)
    assert tuple(full[k] for k in comparison) == (2117, 16)
    assert round(selected["median_control_gap_pp"], 2) == -0.20
    assert round(full["median_control_gap_pp"], 2) == 0.06

    runs = full["per_run"]
    assert len(runs) == 27 and runs.keys() == selected["per_run"].keys()
    assert all(selected["per_run"][name]["n"] == 12 for name in runs)
    assert all(r["median_eta_lo"] > r["median_R_hi"] for r in runs.values())


@pytest.fixture
def first_event():
    """Use a crossing in the interior of a window for slot and ratio checks."""
    with (DATA / "population.csv").open(encoding="utf-8", newline="") as stream:
        return next(csv.DictReader(stream))


def test_control_medians_by_event():
    """Locate the observed step independently and recover the Table 3 control medians."""
    sample = indexed(DATA, "controls.jsonl")
    starts = {run_name(r): int(r["first_step"]) for r in csv_rows(DATA, "runs.csv")}
    offsets = set()
    count = 0

    for row in csv_rows(DATA, "population.csv"):
        offset = int(row["step_before"]) - starts[row["run"]]
        offsets.add(offset)
        slots = [row[f"R_{i:02d}"] for i in range(64)]
        assert slots.pop(offset) == ""

        count += len(slots)
        control = median(map(float, slots))
        assert control == float(row["R_other_median"])

        if int(row["rank"]) <= 12:
            record = sample.pop(row["event_key"])
            assert float(row["R"]) == record["R"]
            other = record["control"]["other"]["q50"]
            assert control == pytest.approx(other, rel=1e-10, abs=1e-13)

    assert count == 246267 and not sample
    assert {0, 63} <= offsets


@pytest.mark.parametrize("value", ["", "-0.1", "inf", "nan"])
def test_invalid_directional_error(first_event, value):
    """Every control must be finite and nonnegative, even far from the median."""
    with pytest.raises(ValueError, match="invalid control|excluded step"):
        population._observation(dict(first_event, R_00=value), 300)


@pytest.mark.parametrize("field", ["R_25", "R", "R_other_median"])
def test_wrong_observed_step_or_median(first_event, field):
    """The crossing step has a dedicated error and an empty control slot."""
    assert first_event["R_25"] == ""
    first_event[field] = "0"

    with pytest.raises(ValueError, match="excluded step|control median|observed step"):
        population._observation(first_event, 300)


def test_event_counts_and_run_contrasts_have_distinct_signs():
    """The observed step can win most pairs and still have the larger run median."""
    stats = control_summary.compare_run([(1, 2), (9, 10), (10, 3)])
    assert stats["median_R"] == 9 and stats["median_control"] == 3
    assert control_summary.compare_runs([stats]) == (2, 0, -600)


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
def test_invalid_interval_comparison(first_event, field):
    """Demand positive norms, enclosing ratios and separation from both thresholds."""
    row = first_event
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

    other = ad["other_steps"]
    assert other["n_controls"] == 3909 * 63
    assert 0 < other["max_abs_median_error"] <= other["max_abs_error"] <= 2.01e-9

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
        assert all(str(row[k]) == expected[k] for k in population.EXACT)
        values = population.control_values(row)
        controls = population.control_values(expected)
        assert values == pytest.approx(controls, rel=1e-10, abs=1e-13)

        assert row["R_other_median"] == median(values)
        slot = population.SLOTS[int(expected["step_before"]) - int(run["first_step"])]
        assert row[slot] == ""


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

    from relu_jump.diagnostics.population_ad import blocks, errors

    x = torch.zeros(1, dtype=torch.float64)
    u = x.new_tensor([[0, 1], [0, 1]])
    v = x.new_tensor([[-2, 0, 2]])
    head = x.new_tensor([[1, 0], [0, 0]])

    step = x.new_tensor([[scale, 0, -1]])
    left, right = (u, v - step / 2, head, None), (u, v + step / 2, head, None)
    matrix, residual = blocks(left, right, x, 1, 0, 0.5)
    eta, ratio = errors(matrix, residual, step.flatten())

    assert eta == pytest.approx((2 / 3) ** 0.5)
    assert ratio == pytest.approx(scale)


def test_ordering_changes_cannot_cancel_in_totals():
    """Two opposite reversals preserve the count and identify both mismatched rows."""
    from relu_jump.diagnostics.population_ad import check

    rows = csv_rows(DATA, "population.csv")
    a = next(r for r in rows if float(r["R_hi"]) < float(r["eta_lo"]))
    b = next(r for r in rows if float(r["R_lo"]) > float(r["eta_hi"]))

    direct = [(a, 0.1, 0.2, population.control_values(a))]
    direct.append((b, 0.2, 0.1, population.control_values(b)))
    report = check(direct)
    assert report["R_lt_eta"] == 1
    assert report["mismatches"] == [a["event_key"], b["event_key"]]


@pytest.mark.parametrize("ratio", [0.5, 1.0, float("nan"), float("inf")])
def test_direct_comparisons_require_finite_distinct_values(first_event, ratio):
    """An equality or nonfinite result cannot certify a strict ordering."""
    from relu_jump.diagnostics.population_ad import check

    values = population.control_values(first_event)
    with pytest.raises(ValueError, match="nonfinite|unresolved"):
        check([(first_event, 0.5, ratio, values)])


def test_permuted_steps_change_the_error_even_with_an_identical_median(first_event):
    """A swap preserves the order statistic but changes two chronological responses."""
    from relu_jump.diagnostics.population_ad import _control_errors
    from relu_jump.experiments.population import _compare

    values = population.control_values(first_event)
    values[0], values[1] = values[1], values[0]
    _, gap, median_gap = _control_errors(first_event, values)
    assert gap > 0 and median_gap == 0

    first_event.update(R_00=str(values[0]), R_01=str(values[1]))
    with pytest.raises(ValueError, match="R_00"):
        _compare([first_event])


def test_direct_controls_on_a_shortcut_network():
    """A crossing outside the table sample uses its own operators for all 63 steps."""
    from relu_jump.diagnostics import population_ad as ad

    rows = csv_rows(DATA, "population.csv")
    name = next(r["run"] for r in rows if r["run"].startswith("C-"))
    events = [r for r in rows if r["run"] == name and r["rank"] in ("1", "13")]
    report = ad.check(ad._measurements(events))

    assert report["other_steps"]["selected"]["n"] == 1
    assert report["other_steps"]["all"]["n"] == 2
    assert not report["mismatches"]
    assert report["other_steps"]["max_abs_error"] <= 2.01e-9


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
