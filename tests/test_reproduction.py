"""Reproduce the article tables from a source checkout."""

import shutil
import subprocess
import sys

import pytest

from relu_jump.reporting import stability
from relu_jump.reporting import verify as verification
from relu_jump.reporting.verify import DATA, verify_hashes


def test_tables_without_installed_packages():
    """The standard library suffices to reproduce every row of all four tables."""
    command = [sys.executable, "-B", "-S", "-m", "relu_jump", "reproduce"]
    result = subprocess.run(
        command, cwd=DATA.parent, check=True, capture_output=True, text=True
    )

    sections = result.stdout.strip().split("\n\n")
    assert len(sections) == 4
    tables = [block.splitlines()[1:] for block in sections]

    assert [row.split() for row in tables[0]] == [
        ["A", "12", "8", "104", "нет"],
        ["B", "24", "16", "400", "нет"],
        ["C", "24", "16", "400", "есть"],
    ]

    expected = [
        ["A", "digits", "10.05", "3.29"],
        ["B", "digits", "11.18", "3.19"],
        ["C", "digits", "12.47", "4.07"],
    ]

    expected += [
        ["A", "Fashion-MNIST", "9.30", "4.66"],
        ["B", "Fashion-MNIST", "16.86", "9.81"],
        ["C", "Fashion-MNIST", "34.81", "20.07"],
    ]

    expected += [
        ["A", "KMNIST", "10.73", "7.07"],
        ["B", "KMNIST", "7.61", "5.50"],
        ["C", "KMNIST", "9.43", "5.69"],
    ]

    assert [row.split() for row in tables[1]] == expected
    controls = [
        ["sphere", "16384", "293", "27", "+9.29"],
        ["normal", "16384", "226", "26", "+3.04"],
    ]

    controls += [
        ["row", "16384", "144", "15", "+0.015"],
        ["other", "63", "180", "12", "-0.20"],
    ]
    assert [row.split() for row in tables[2]] == controls

    fractions = [["Сеть", "digits", "Fashion-MNIST", "KMNIST"]]

    fractions += [
        ["A", "3.57", "4.87", "2.10"],
        ["B", "2.45", "1.90", "1.15"],
        ["C", "2.96", "1.69", "1.20"],
    ]

    assert [row.split() for row in tables[3]] == fractions


def test_spectral_deviations_are_absolute_and_multiplicity_is_nonvacuous():
    """Spectral gaps use absolute units; multiplicity constrains only k > 2."""
    event = {"k": "3", "network": "A", "series": "3", "slice_size": "3"}
    spectrum: dict = {"rho": 1.0, "L": 2.0, "alpha": 2.0, "signed_error": 0.0}
    spectrum.update(residual_sv=[2.0, 2.0, 2.0] + [0.0] * 9)
    spectrum["slice_sv"] = [3.0, 2.0, 1.0]

    delta = 2.0**-30
    spectrum["residual_sv"][0] += delta
    errors = verification.check_spectrum(event, spectrum, spectrum)
    assert errors == (delta, 0.0, 0.0)

    spectrum["slice_sv"] = [3.0, 2.0 + 1e-4, 1.0]
    with pytest.raises(ValueError, match="multiplicity comparison"):
        verification.check_spectrum(event, spectrum, spectrum)

    event.update(k="2", slice_size="2")
    spectrum.update(residual_sv=[2.0, 2.0] + [0.0] * 10, slice_sv=[3.0, 1.0])
    assert verification.check_spectrum(event, spectrum, spectrum)[1] is None


def test_invalid_matrix_status_fails_before_optional_refusal_fields():
    """An unknown matrix status takes precedence over missing failure details."""
    events = verification.csv_rows(DATA, "events.csv")
    event = next(e for e in events if e["matrix_status"] == "ce_interval_fallback")
    event = dict(event, matrix_status="unexpected")

    archived = verification.indexed(DATA, "archived.jsonl")[event["event_key"]]
    archived = {k: v for k, v in archived.items() if k != "failed_tests"}

    labels = {(event["dataset"], int(event["example_id"])): int(event["label"])}
    stats: tuple = (verification.Counter(), verification.Counter(), {}, {}, [])
    with pytest.raises(ValueError, match="unexpected refusal"):
        verification._check_matrix(event, archived, "run", "cell", labels, {}, stats)


def test_independent_stability_populations_and_units():
    """Normalized errors use different counts for the two spectral checks."""
    result = stability.check()
    assert result["series"]["2"] == dict(runs=12, selected=144, residual=144, block=144)
    assert result["series"]["3"] == dict(runs=15, selected=180, residual=176, block=173)
    assert len(result["exceptions"]) == 4

    assert result["residual_over_L"]["count"] == 320
    assert result["slice_over_abs_alpha"]["count"] == 317
    assert 0 < result["residual_over_L"]["maximum"] < 1e-6
    assert 0 < result["slice_over_abs_alpha"]["maximum"] < 1e-6
    assert len(result["controls"]["row"]["flipped_runs"]) == 1

    assert result["controls"]["sphere"]["flipped_runs"] == []


def test_modified_measurements_and_manifest_are_rejected(tmp_path):
    """Both measurements and their index are checked for changes."""
    data = shutil.copytree(DATA, tmp_path / "data")
    (data / "events.csv").write_bytes(b"")
    with pytest.raises(ValueError, match="hash: events.csv"):
        verify_hashes(data)

    (data / "SHA256SUMS").write_bytes(b"")
    with pytest.raises(ValueError, match="manifest"):
        verify_hashes(data)


def test_training_help_does_not_require_torch():
    """Training help runs with site packages disabled."""
    command = [sys.executable, "-B", "-S", "-m", "relu_jump", "train", "--help"]
    result = subprocess.run(
        command, cwd=DATA.parent, check=True, capture_output=True, text=True
    )

    assert "--run" in result.stdout and "--output" in result.stdout


def test_invalid_training_input_fails_before_output(tmp_path):
    """Invalid runs or altered inputs leave no output directory."""
    from relu_jump.experiments.reproduce import repeat

    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Unknown or repeated"):
        repeat(tmp_path, output, selected=["unknown"])
    with pytest.raises(ValueError, match="outside the reference data"):
        repeat(tmp_path, DATA / "output", selected=["A-digits-11001"])

    (tmp_path / "digits").mkdir()
    (tmp_path / "digits/digits.csv.gz").write_bytes(b"not a dataset")
    with pytest.raises(ValueError, match="Packed SHA-256"):
        repeat(tmp_path, output, selected=["A-digits-11001"])
    assert not output.exists()


@pytest.mark.parametrize("folder", ["results", "data"])
def test_reports_and_training_protect_both_input_directories(folder):
    """Training and reporting protect both input directories from writes."""
    from relu_jump.experiments.reproduce import repeat
    from relu_jump.reporting import paper

    output = DATA.parent / folder / "new-report"
    with pytest.raises(ValueError, match="outside the reference data"):
        paper.reproduce(output)
    with pytest.raises(ValueError, match="outside the reference data"):
        repeat(DATA.parent, output, selected=["A-digits-11001"])
