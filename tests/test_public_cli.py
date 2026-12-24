"""User commands should work from the checkout without installing the project."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    """Run a checkout command without inherited Python or thread overrides."""
    threads = {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}
    excluded = threads | {"PYTHONPATH"}
    env = {k: v for k, v in os.environ.items() if k not in excluded}

    if args[0] != "make":
        env["PYTHONPATH"] = str(ROOT / "src")

    command = list(map(str, args))
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)


def cli(*args):
    """Invoke the package entry point using the current interpreter."""
    return run(sys.executable, "-B", "-m", "relu_jump", *args)


def test_help_and_default_make_target(tmp_path):
    """Help lists public commands and the default Make target creates no output."""
    help_text = cli("--help")
    assert help_text.returncode == 0

    commands = {"measure", "train", "reproduce", "grid", "tables", "smoke"}
    commands.update(["check-formulas", "archive", "verify-data", "check-responses"])
    commands.update(["diagnostic", "compare", "population", "check-population"])

    for command in commands:
        assert command in help_text.stdout

    result = run("make", "-s", f"OUT={tmp_path / 'unused'}")
    assert result.returncode == 0 and "make reproduce" in result.stdout
    assert not list(tmp_path.iterdir())


def test_measure_example_and_refuse_overwrite(tmp_path):
    """The boundary example saves signed blocks and refuses to overwrite them."""
    target = tmp_path / "space in output" / "block.json"
    args = ("measure", "--input", "data/boundary.json", "--output", target)
    first = cli(*args)
    assert first.returncode == 0, first.stderr

    saved = target.read_bytes()
    result = json.loads(saved)
    assert result["eta"] == pytest.approx((2 / 3) ** 0.5)
    assert result["M"][1::2] == [[0, -0.5, -0.5], [0, 0.5, 0]]
    assert result["E"][1::2] == [[0.5, 0, 0], [0, 0.5, 0]]

    assert cli(*args).returncode != 0
    assert target.read_bytes() == saved


@pytest.mark.parametrize("scale, expected", [(0.0, None), (1e-200, 1.0)])
def test_measure_distinguishes_small_and_zero_blocks(scale, expected):
    """Exact zero yields no ratio while a tiny nonzero residual retains its ratio."""
    from relu_jump.hessian.example import measure

    data = json.loads((ROOT / "data/boundary.json").read_bytes())
    # With zero second-layer weights the entire jump is the residual.
    data["V"] = [[0, 0, 0]]
    data["readout"][0][0] = scale

    result = measure(data)
    assert result["M"] == result["E"]
    assert result["M"][1][0] == scale / 2
    assert result["eta"] == expected


def test_reject_interior_point_before_writing(tmp_path):
    """An interior point fails cleanly before any result file is written."""
    data = json.loads((ROOT / "data/boundary.json").read_text())
    data["V"][0][-1] = 3
    src, dest = tmp_path / "input.json", tmp_path / "result.json"
    src.write_text(json.dumps(data))

    result = cli("measure", "--input", src, "--output", dest)
    assert result.returncode != 0 and not dest.exists()
    assert "Traceback" not in result.stderr


def test_make_reproduce_new_output_and_collision(tmp_path):
    """Make reproduction matches CLI tables and preserves an existing report."""
    output = tmp_path / "new report"
    args = ("make", "-s", "reproduce", f"PYTHON={sys.executable}", f"OUT={output}")
    result = run(*args)
    assert result.returncode == 0, result.stderr

    expected = cli("reproduce")
    assert expected.returncode == 0
    tables = output / "tables.txt"
    assert tables.read_text() == expected.stdout

    before = tables.read_bytes()
    assert run(*args).returncode != 0 and tables.read_bytes() == before


def test_preflight_missing_dataset(tmp_path):
    """Missing dataset inputs fail preflight before output creation."""
    dest = tmp_path / "not written"
    opts = [f"PYTHON={sys.executable}", f"OUT={dest}", f"INPUTS={tmp_path}"]
    result = run("make", "-s", "preflight", *opts)
    assert result.returncode != 0 and not dest.exists()


def test_readme_python_example_matches_json(capsys):
    """The README example prints the measured weight-column Hessian jump rows."""
    import re

    from relu_jump.hessian.example import measure

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (example,) = re.findall(r"```python\n(.*?)```", readme, re.S)
    exec(compile(example, "README.md", "exec"), {})

    rows = json.loads(capsys.readouterr().out)
    data = json.loads((ROOT / "data/boundary.json").read_bytes())
    assert rows == measure(data)["M"][1::2]


def test_quick_commands_use_standard_library_only():
    """Reproduction and data verification run without site-installed packages."""
    for key in ("reproduce", "verify-data"):
        result = run(sys.executable, "-S", "-B", "-m", "relu_jump", key)
        assert result.returncode == 0, result.stderr

        if key == "verify-data":
            summary = json.loads(result.stdout)
            assert len(summary["exceptions"]) == 4
            assert summary["residual_over_L"]["count"] == 320
            assert summary["slice_over_abs_alpha"]["count"] == 317

            counts = summary["population"]
            assert counts["all"]["n"] == 3909 and counts["all"]["R_lt_eta"] == 3468
            assert counts["selected"]["n"] == 324
            assert counts["all"]["R_lt_control"] == 2117
            assert counts["selected"]["R_lt_control"] == 180


def test_invalid_run_cannot_start_all_training(tmp_path):
    """The training command rejects an empty run selector."""
    dest = tmp_path / "not written"
    result = run("make", "-s", "train", f"OUT={dest}", "RUN=")
    assert result.returncode != 0 and not dest.exists()


def test_package_imports_leave_runtime_unchanged():
    """Importing diagnostic modules preserves RNG state, threads and default dtype."""
    script = (ROOT / "tests/import_probe.py").read_text()
    result = run(sys.executable, "-B", "-c", script)
    assert result.returncode == 0, result.stderr
    assert not result.stdout


@pytest.mark.skipif(
    not os.getenv("RELU_TRAIN_INPUTS"),
    reason="set RELU_TRAIN_INPUTS to opt into CPU training",
)
def test_public_training_from_original_digits(tmp_path):
    """Original digits training saves the selected candidate spectra in order."""

    source = Path(os.environ["RELU_TRAIN_INPUTS"]).resolve()
    dest = tmp_path / "saved run"

    result = cli(
        "train", "--inputs", source, "--output", dest, "--run", "A-digits-11001"
    )
    assert result.returncode == 0, result.stderr

    (output,) = dest.iterdir()
    assert output.name == "A-digits-11001.json"
    run_data = json.loads(output.read_bytes())
    assert len(run_data["candidates"]) == 76 and len(run_data["spectra"]) == 12

    assert [s["event_key"] for s in run_data["spectra"]] == [
        c[-1] for c in run_data["candidates"][:12]
    ]


def test_make_grid_does_not_replace_a_plan(tmp_path):
    """The nine-cell grid requires a fresh output path."""
    out = tmp_path / "new plan"
    args = ("make", "-s", "grid", f"OUT={out}", f"PYTHON={sys.executable}")
    assert run(*args).returncode == 0

    path = out / "plan.json"
    before = path.read_bytes()
    assert len(json.loads(before)["cells"]) == 9
    assert run(*args).returncode != 0 and path.read_bytes() == before
