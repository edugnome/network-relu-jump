"""Independent checks of diagnostic arithmetic and fail-closed entry points."""

import gzip
import hashlib
import json

# isort: split

# isort: split
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from relu_jump.diagnostics import active_slice, dense_blocks, shift_sensitivity
from relu_jump.diagnostics import compare_diagnostics as comparisons
from relu_jump.diagnostics import coverage_bound as coverage
from relu_jump.diagnostics import inputs_and_precision as inputs

# isort: split
from relu_jump.diagnostics import skip_identity, small_error, zero_skip


@pytest.mark.parametrize("missing", range(13))
def test_completion_bounds_enclose_nonnegative_completions(missing):
    """Completion bounds enclose medians for every tested nonnegative fill."""
    known = [float(i + 1) for i in range(12 - missing)]
    low, high = inputs.bounds(known, missing)

    minimum = sorted(known + [0.0] * missing)
    assert low == (minimum[5] + minimum[6]) / 2

    for fill in (0.0, 0.125, 1000.0):
        completed = sorted(known + [fill] * missing)
        median = (completed[5] + completed[6]) / 2
        assert low <= median and (high is None or median <= high)

    maximum = sorted(known + [float("inf")] * missing)
    expected = (maximum[5] + maximum[6]) / 2
    assert high == (None if expected == float("inf") else expected)


def test_completion_requires_twelve_selected_events():
    """Median completion bounds reject a total other than twelve selected events."""
    with pytest.raises(AssertionError):
        inputs.bounds([1.0], 10)


def test_spearman_uses_average_tied_ranks():
    """Spearman correlation matches Pearson correlation of average tied ranks."""
    x, y = [2, 1, 2, 4], [4, 3, 3, 1]
    rx = torch.tensor([2.5, 1, 2.5, 4], dtype=torch.float64)
    ry = torch.tensor([4, 2.5, 2.5, 1], dtype=torch.float64)
    expected = torch.corrcoef(torch.stack((rx, ry)))[0, 1].item()

    assert comparisons.rho(x, y) == pytest.approx(expected, abs=1e-15)


def test_frozen_accuracy_keeps_logits_and_top_two_margin():
    """Frozen predictions retain cross-entropy, accuracy and the top-two logit gap."""
    state = {key: torch.eye(2, 3, dtype=torch.float64) for key in ("U", "V")}
    state["A"] = torch.tensor([[2, 0, -1], [0, 3, 1]], dtype=torch.float64)

    x = torch.tensor([[1, 0], [0, 1], [-1, -2]], dtype=torch.float64)
    y = torch.tensor([0, 1, 0])
    logits = torch.tensor([[1, 1], [-1, 4], [-1, 1]], dtype=torch.float64)

    actual = inputs.acc(state, x, y)
    expected_ce = torch.nn.functional.cross_entropy(logits, y).item()
    assert actual == pytest.approx(
        {"accuracy": 2 / 3, "ce": expected_ce, "gap_median": 2}
    )


def test_outward_interval_sum_and_products_enclose_exact_values():
    """Outward products and sums enclose exact values across mixed signs."""
    a = torch.tensor([0.1, -2.0, 3.0], dtype=torch.float64)
    b = torch.tensor([0.2, 0.5, -4.0], dtype=torch.float64)
    low, high = coverage.mul(coverage.value(a), coverage.value(b))

    exact = a * b
    assert torch.all(low < exact) and torch.all(exact < high)

    lo, hi = coverage.sum_last((low, high))
    assert lo.item() < -12.98 < hi.item()
    abs_lo, abs_hi = coverage.abs_interval((torch.tensor(-2.0), torch.tensor(3.0)))
    assert abs_lo.item() == 0 and abs_hi.item() == 3


def test_small_error_constructs_the_independent_ce_formula(tmp_path):
    """Independent cross-entropy constructions recover effect ratios and ranks."""
    target = tmp_path / "small.json"
    small_error.main(target)
    rows = json.loads(target.read_bytes())

    assert len(rows) == 8
    assert {row["k"] for row in rows} == {3, 11}

    for row in rows:
        assert row["measured_eta"] == pytest.approx(
            row["exact_expression_eta"], abs=2e-15
        )
        assert row["numerical_rank"] == (row["k"] if row["epsilon"] else 0)


def test_fixed_input_skip_folding_preserves_both_signed_blocks(tmp_path):
    """Folding a fixed-input skip preserves signed Hessian and Gauss blocks."""
    target = tmp_path / "skip.json"
    skip_identity.main(target)
    result = json.loads(target.read_bytes())
    assert set(result) == {"plain", "skip"}

    for row in result.values():
        errors = row["native_vs_folded_HG_max_abs_by_side"]
        assert max(max(pair) for pair in errors) < 2e-14
        assert row["sigma_first3"][:2] == pytest.approx([row["expected_sigma"]] * 2)


def test_active_slice_retains_the_rank_two_plateau():
    """The active slice requires k − 2 matches only for k greater than two."""
    k, width, neuron = 4, 5, 1
    matrix = torch.zeros((width, 2 * (width + 1)), dtype=torch.float64)

    block = torch.eye(k, dtype=torch.float64) * -2
    block += torch.tensor([1, 2, 0, 0])[:, None] * torch.tensor([0, 1, 3, 0])
    offset = neuron * (width + 1)
    matrix[:k, offset : offset + k] = block * 3

    result = active_slice._slice_result(matrix, (-2, 3, [1, 1, 1, 1, 0], neuron))
    assert result["required"] == k - 2
    assert result["required_error"] < 1e-14 and result["pass_nonvacuous"]

    matrix[:k, offset : offset + k] = torch.eye(k) * 9
    assert not active_slice._slice_result(matrix, (-2, 3, [1, 1, 1, 1, 0], neuron))[
        "pass_nonvacuous"
    ]

    vacuous = active_slice._slice_result(matrix, (-2, 3, [1, 0, 0, 0, 0], neuron))
    assert vacuous["required"] == 0 and vacuous["required_error"] is None
    assert vacuous["pass_nonvacuous"] is None


@pytest.mark.parametrize("scale,status", [(1.0, "within"), (10000.0, "blocked")])
def test_coverage_budget_encloses_exact_positive_contraction(scale, status):
    """The coverage interval encloses an exact rational contraction budget."""
    x = torch.zeros(1, dtype=torch.float64)

    u = torch.tensor([[0, 1], [0, 2]], dtype=torch.float64)
    v = torch.tensor([[1, 1, -3]], dtype=torch.float64)
    a = torch.tensor([[scale, 0], [0, 0]], dtype=torch.float64)

    left, right = v.clone(), v.clone()

    left[0, -1] -= 0.5
    right[0, -1] += 0.5
    branches = dict(u_mask=[True, True], left_v=[False], right_v=[True])
    root = dict(layer="V", fraction=0.5, neuron=0)
    row = {"geometry": {"roots": [root], "branches": branches}}

    observed, low, high = coverage.assessment(x, (u, left, a), (u, right, a), row)
    exact = Fraction(84, 2**53 - 84) * 2 * Fraction(scale) ** 2 * 10**11
    assert observed == status
    assert Fraction(low) <= exact <= Fraction(high)


def test_native_directional_mixed_blocks_match_independent_polynomial():
    """Directional Hessian and Gauss blocks match a bilinear-logit calculation."""
    z = torch.zeros(2, dtype=torch.float64)
    label = torch.tensor([0])

    def logits(t):
        """Return two logits with a known bilinear mixed derivative."""
        return torch.stack((2 * t[0] + 3 * t[1] + t.prod(), t.sum() * 0))

    g, h = dense_blocks._mixed_blocks(logits, label, z)
    assert g == pytest.approx(1.5)
    assert h == pytest.approx(1.0)


def test_minimum_logit_bound_keeps_non_logit_constraints():
    """Shifted logit bounds retain the largest live non-logit budget constraint."""
    active = dict(Z=10, non_ZS_ratio=0.25, gamma=1e-12, S=1, live=True)
    inactive = dict(active, non_ZS_ratio=2)
    row: dict = dict(scales={"zspan": 4}, active=active, inactive=inactive)

    factor, budget = shift_sensitivity._shifted_budget(row)
    assert factor == 5 and budget == 2

    row["inactive"]["live"] = False
    assert shift_sensitivity._shifted_budget(row) == (5, 0.25)


def _digits_source(root):
    """Stage hashed compressed digits and a deliberately reordered test split."""
    source = root / "source/configs"
    source.mkdir(parents=True)
    folder = root / "inputs/digits"
    folder.mkdir(parents=True)

    raw = b"0,16,1\n8,4,0\n16,0,1\n"
    packed = gzip.compress(raw)
    (folder / "digits.csv.gz").write_bytes(packed)
    item = {"path": "digits/digits.csv.gz"}
    item["packed_sha256"] = hashlib.sha256(packed).hexdigest()

    item["raw_sha256"] = hashlib.sha256(raw).hexdigest()
    config = source / "protocol-inputs.json"
    config.write_text(json.dumps({"digits": {"files": [item]}}))
    (source / "digits-split-v1.json").write_text(json.dumps({"test": [2, 0]}))
    return folder / "digits.csv.gz"


def test_full_test_preserves_registered_row_order_and_hashes(tmp_path):
    """Full-test loading preserves registered order and rejects altered raw data."""
    archive = _digits_source(tmp_path)
    x, y, ids = inputs.full_test(tmp_path, "digits")
    assert ids == [2, 0] and y.tolist() == [1, 1]
    assert torch.equal(x, torch.tensor([[1, 0], [0, 1]], dtype=torch.float64))

    archive.write_bytes(gzip.compress(b"0,16,0\n8,4,0\n16,0,1\n"))
    with pytest.raises(AssertionError):
        inputs.full_test(tmp_path, "digits")


def test_seed_authentication_precedes_tensor_deserialization(tmp_path, monkeypatch):
    """A bad probe hash fails before tensor deserialization."""
    base = tmp_path / "results/official/digits-1"
    base.mkdir(parents=True)
    manifest = {"binding_id": "binding", "files": {"probe.pt": "wrong"}}

    path = base / "manifest.json"
    path.write_text(json.dumps(manifest))

    receipt = tmp_path / "binding/accepted-v1/attempts/digits/1"
    receipt.mkdir(parents=True)
    complete = {"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (receipt / "completed.json").write_text(json.dumps(complete))
    (base / "probe.pt").write_bytes(b"not a tensor")

    def forbidden(*args, **kwargs):
        """Fail if unauthenticated probe bytes reach the tensor loader."""
        pytest.fail("deserialized an unauthenticated tensor")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(AssertionError, match="probe.pt"):
        inputs._seed_diagnostics(tmp_path, "digits", 1, "binding", (None, None, None))


def _synthetic_seed(root):
    """Stage one authenticated seed with mixed measurement and resolution states."""
    _digits_source(root)
    x, y, ids = inputs.full_test(root, "digits")

    base = root / "results/official/digits-1"
    (base / "endpoints").mkdir(parents=True)
    (base / "measurement").mkdir()

    torch.save(dict(ids=ids, x=x, y=y), base / "probe.pt")
    state = {key: torch.eye(2, 3, dtype=torch.float64) for key in ("U", "V", "A")}
    for step in (1, 2):
        torch.save(state, base / f"endpoints/{step}.pt")
    events = [_synthetic_event(i) for i in range(12)]

    journal = base / "measurement/events.jsonl"
    journal.write_text("".join(json.dumps(e) + "\n" for e in events))
    candidate = dict(geometry={"status": "eligible"}, segment={"example": 2})
    (base / "measurement/candidates.jsonl").write_text(json.dumps(candidate) + "\n")

    files = {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in base.rglob("*")
        if p.is_file()
    }

    manifest = dict(binding_id="synthetic", window=[1, 2], files=files)

    path = base / "manifest.json"
    path.write_text(json.dumps(manifest))
    receipt = root / "binding/accepted-v1/attempts/digits/1"
    receipt.mkdir(parents=True)

    (receipt / "completed.json").write_text(
        json.dumps({"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    )
    binding = dict(binding_id="synthetic", study={"slots": {"digits": [1]}})
    (root / "binding/accepted-v1/binding.json").write_text(json.dumps(binding))


def _synthetic_event(i):
    """Make a selected event with controlled block availability and error bounds."""
    error: dict = dict(matrix_status="checked_fp64", rank_counts=[1, 2])
    error.update(
        rank_radius=0.2, rank_cutoff=0.1, matrix_radius=0.05, matrix_cutoff=0.1
    )

    t1: dict = dict(e=error, rank_status="uncertain", plateau_status="resolved")
    t1.update(plateau_radius=0.3, plateau_cutoff=0.1)
    metrics = dict(t1=t1, alpha=0.5, t1_status="checked", t2_status="checked")

    metrics.update(eta_status="resolved" if i < 4 else "unresolved", eta_f=0.2)
    branches = dict(u_mask=[True, True], left_v=[False, True], right_v=[True, True])
    record = dict(
        branches=branches, event_id={"segment": {"example": 2 if i % 2 else 0}}
    )

    row = dict(record=record, metrics=metrics, event_key=str(i), label=1)
    row["blocks"] = {} if i < 6 else None
    return row


def test_audit_aggregates_selected_and_measured_units_separately(tmp_path):
    """Audit counts distinguish eligible, selected, measured and resolved units."""
    _synthetic_seed(tmp_path)
    out = tmp_path / "audit"
    inputs.audit(tmp_path, out)
    report = json.loads((out / "summary.json").read_bytes())["cohorts"]["digits"]

    seeds = json.loads((out / "endpoint-and-missing.json").read_bytes())

    assert report["unique_original_examples"] == dict(
        eligible=1, selected=2, measured=2
    )
    assert report["measured_per_seed"] == dict(min=6, median=6, max=6)

    assert report["full_selected_medians_definitely_above_thr"] == 0
    assert report["full_selected_medians_possibly_above_thr"] == 1
    assert seeds[0]["full_selected_median_completion_ceiling"] is None

    tags = report["t1_diagnostics_counts"]
    assert tags["matrix_checked_fp64"] == 6 and tags["rank_interval_nontrivial"] == 6
    assert tags["even_zero_cannot_be_excluded"] == 6
    assert tags["matrix_radius_above_cutoff"] == 0
    assert len((out / "digits-matrix-check.jsonl").read_bytes().splitlines()) == 6


def test_zero_skip_compares_signed_bytes_including_negative_zero(tmp_path):
    """Zero-skip replay distinguishes negative zero from positive zero in blocks."""
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()

    fields: tuple[str, ...] = ("h_active", "h_inactive", "g_active", "g_inactive")
    fields += ("delta_h", "delta_g", "residual")

    matrices = {key: torch.tensor([[-0.0, 1.0]], dtype=torch.float64) for key in fields}
    for folder in (old, new):
        torch.save(matrices, folder / "blocks.pt")

    state = dict(matrix_status="checked_fp64", eta_f=0.5, compact={"path": "blocks.pt"})
    events = []

    for i in range(12):
        row = dict(event_key=str(i), exact_time="1/2", event_id={}, selection_rank=i)
        row.update(v2=state, compact=state)
        events.append(row)

    text = "".join(json.dumps(e) + "\n" for e in events)
    (old / "events.jsonl").write_text(text)
    (new / "events.jsonl").write_text(text)

    def checked(rel):
        """Resolve an archived block name within the original measurement directory."""
        return old / Path(rel).name

    records, _, worst = zero_skip._compare_records(checked, new)
    assert len(records) == 12 and worst == 0

    matrices["residual"][0, 0] = 0.0
    torch.save(matrices, new / "blocks.pt")
    with pytest.raises(AssertionError):
        zero_skip._compare_records(checked, new)
