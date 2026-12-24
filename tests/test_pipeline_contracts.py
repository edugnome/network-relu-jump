"""Storage, identity, ranking and the fail-closed synthetic policy contracts."""

import hashlib
from pathlib import Path

import pytest
import torch

from relu_jump.archive import identity as report
from relu_jump.diagnostics import cases as cohorts
from relu_jump.events.schema import EventID, SegmentID

# isort: split
from relu_jump.diagnostics.smoke import main

ROOT = Path(__file__).resolve().parents[1]


def test_no_overwrite_directory_or_file(tmp_path):
    """Exclusive creation preserves existing directories and primary file bytes."""
    out = tmp_path / "out"
    report.new_directory(out)
    with pytest.raises(FileExistsError):
        report.new_directory(out)

    p = out / "primary"
    report.store_new(p, b"first")
    for value in (b"first", b"second"):
        with pytest.raises(FileExistsError):
            report.store_new(p, value)

    assert p.read_bytes() == b"first"


@pytest.mark.parametrize("salt,minority_first", [("test", False), ("test-2", True)])
def test_one_quota_per_seed_regardless_of_label_and_input_order(salt, minority_first):
    """Each seed has one label-blind quota independent of input order."""

    def eid(seed, example):
        """Build a geometric event ID for a given seed and example."""
        return EventID(
            SegmentID("synthetic", "controls", seed, example, 0, 1), 0.5, "V", 0
        )

    groups = [("cross_entropy", 1, eid(0, i)) for i in range(5)]
    groups += [("cross_entropy", 0, eid(0, 6)), ("cross_entropy", 1, eid(1, 7))]
    selected = cohorts.rank_groups(groups, salt=salt, limit=2)
    assert sum(row[2].key in selected for row in groups[:6]) == 2
    assert selected == cohorts.rank_groups(reversed(groups), salt=salt, limit=2)

    relabeled = [(loss, 1, event) for loss, _, event in groups]
    assert selected == cohorts.rank_groups(relabeled, salt=salt, limit=2)

    def hash_key(row):
        """Compute the salted digest used to order a group's geometric event ID."""
        return hashlib.sha256(
            salt.encode() + b"\0" + bytes.fromhex(row[2].key)
        ).digest()

    ordered = sorted(groups[:6], key=hash_key)

    assert (ordered[0][1] == 0) is minority_first
    assert selected == {ordered[0][2].key: 1, ordered[1][2].key: 2, groups[6][2].key: 1}
    with pytest.raises(ValueError, match="cross_entropy"):
        cohorts.rank_groups([*groups, ("mse", 1, eid(2, 8))], salt=salt, limit=2)


def test_all_endpoint_data_are_numeric_and_part_of_context_identity():
    """All six controls round-trip every numeric input and endpoint tensor."""
    cases = cohorts.smoke_cases()
    assert tuple(cases) == cohorts.CASES and len(cases) == 6
    names = ("x", "u0", "v0", "head0", "u1", "v1", "head1")

    for case in cases.values():
        data = case.primary()
        restored = cohorts.Case.from_primary(case.segment, data)
        for name in names:
            a, b = getattr(case, name), getattr(restored, name)

            assert cohorts.tensor_json(a) == cohorts.tensor_json(b)
        assert set(data) == {"example", "before", "after"}


def test_changing_head_changes_endpoint_identity():
    """Replacing the changing readout changes the serialized endpoint digest."""
    irr = cohorts.smoke_cases()["irrational_changing_head"]
    assert (irr.head0 != irr.head1).any()

    before = irr.primary()
    changed = before["after"].copy()
    changed["head"] = before["before"]["head"]

    assert report.digest(report.encode(changed)) != report.digest(
        report.encode(before["after"])
    )


@pytest.mark.parametrize("disguise", [False, True])
def test_confirm_config_is_rejected_by_content_before_any_new_output(
    tmp_path, disguise
):
    """Confirmation content is refused before output, even under a pilot label."""

    text = (ROOT / "tests/fixtures/confirm.toml").read_text()
    if disguise:
        text = text.replace('phase = "confirm"', 'phase = "pilot"')

    config = tmp_path / "smoke.toml"
    config.write_text(text)
    out = tmp_path / "results"
    assert main(["run", "--config", str(config), "--out", str(out)]) != 0
    assert not out.exists()


@pytest.mark.parametrize("value", ["0x0p+0", "inf", "nan"])
def test_primary_rejects_noncanonical_or_nonfinite_fp64(value):
    """Primary tensors reject noncanonical hexadecimal and nonfinite values."""
    case = cohorts.smoke_cases()["nonzero_residual"]
    data = case.primary()
    data["example"]["x"]["float64_hex"][0] = value

    with pytest.raises(ValueError, match="canonical finite FP64"):
        cohorts.Case.from_primary(case.segment, data)


def test_rank_rejects_duplicate_geometry_across_labels():
    """Ranking rejects duplicate geometric IDs across labels."""
    event = EventID(SegmentID("synthetic", "controls", 0, 1, 0, 1), 0.5, "V", 0)
    rows = [("cross_entropy", label, event) for label in (0, 1)]
    with pytest.raises(ValueError, match="duplicate geometric ID"):
        cohorts.rank_groups(rows, salt="duplicate", limit=5)


@pytest.mark.parametrize("kind", ["linear", "quadratic", "stationary"])
def test_range_control_keeps_full_axes_and_independent_decomposition(kind):
    """Range controls retain full operator axes and an exact residual difference."""
    from relu_jump.diagnostics.check_range import operators

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        full, gauss_newton, residual, second_layer = operators(2, kind)

    finally:
        torch.set_default_dtype(previous)
    assert full.shape == gauss_newton.shape == residual.shape == (9, 8)
    assert second_layer.shape == (2, 4)
    assert torch.equal(residual, full - gauss_newton)
