"""Verify grid pairing, native architecture semantics, and fixed panel identities."""

import csv
import gzip
import hashlib
import json

# isort: split
import os
import struct
import subprocess
import sys
import tomllib

# isort: split
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest
import torch
from torch import nn

from relu_jump.experiments import grid

CONFIG = Path(__file__).resolve().parents[1] / "src/relu_jump/config/cells.toml"


DESIGNS = [
    ("2x2", "AB", ("digits", "fashion_mnist")),
    ("3x3", "ABC", ("digits", "fashion_mnist", "kmnist")),
]


@pytest.mark.parametrize(("design", "names", "datasets"), DESIGNS)
def test_crossed_slots_and_paired_seeds(design, names, datasets):
    """Crossed cells share dataset/phase seeds and reserve disjoint future slots."""

    plan = grid.compile_grid(CONFIG, design)
    assert plan["mode"] == "dry-run" and plan["status"] == "preflight_only"
    assert not plan["fit_enabled"] and not plan["panels"]
    assert plan["config_sha256"] == hashlib.sha256(CONFIG.read_bytes()).hexdigest()

    cells = plan["cells"]
    assert len(cells) == len(names) * len(datasets)
    assert {(c["architecture"], c["dataset"]) for c in cells} == set(
        product(names, datasets)
    )

    assert [c["id"] for c in cells if c["role"] == "primary_candidate"] == ["A/digits"]
    assert all(
        c["role"] == "replication_candidate" for c in cells if c["id"] != "A/digits"
    )

    slots = plan["slots"]
    assert len(slots) == len(cells) * 23 == len({s["id"] for s in slots})
    seen = set(range(101, 111)) | set(range(201, 211))

    for dataset in datasets:
        for phase, count in [("calibration", 3), ("confirmation_reservation", 20)]:
            paired = []

            for a in names:
                cell = next(c for c in cells if c["id"] == f"{a}/{dataset}")
                assert cell["panel_id"] == f"{dataset}/test"
                selected = [s for s in slots if s["cell_id"] == cell["id"]]
                selected = [s for s in selected if s["phase"] == phase]

                paired.append({(s["seed"], s["pair_id"]) for s in selected})
                assert len(selected) == count

            assert all(p == paired[0] for p in paired)

            seeds = {seed for seed, _ in paired[0]}
            assert len(seeds) == count and seen.isdisjoint(seeds)
            seen |= seeds

    models = tomllib.loads(CONFIG.read_text())["architectures"]

    for cell in cells:
        spec = models[cell["architecture"]]
        assert cell["widths"] == spec["widths"] and cell["has_skip"] == spec["has_skip"]

        d, m, n, q = cell["widths"]
        assert (d, q) == (64, 10)
        assert cell["uv_full_shape"] == [65 * m, n * (m + 1)]
        assert cell["uv_compact_shape"] == [m, n * (m + 1)]


@pytest.mark.parametrize(
    ("name", "m", "n"), [("A", 12, 8), ("B", 24, 16), ("C", 24, 16)]
)
def test_model_order_bias_shapes_and_rng(name, m, n):
    """Layer construction order, biases, logits, and caller RNG match the factory."""

    rng = torch.get_rng_state().clone()
    model = grid.make_model(name, seed=8721)
    assert torch.equal(rng, torch.get_rng_state())

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8721)
        shapes = [(64, m, True), (m, n, True), (n, 10, True)]
        shapes += [(64, 10, False)] if name == "C" else []

        layers = [
            nn.Linear(d, q, bias=bias, dtype=torch.float64, device="cpu")
            for d, q, bias in shapes
        ]

    for p, q in zip(
        model.parameters(), nn.ModuleList(layers).parameters(), strict=True
    ):
        assert p.dtype == torch.float64 and p.device.type == "cpu" and torch.equal(p, q)

    x = torch.arange(128, dtype=torch.float64).reshape(2, 64) / 128
    z = layers[2](layers[1](layers[0](x).relu()).relu())

    if name == "C":
        assert model.skip is not None and model.skip.bias is None
        z = z + layers[3](x)

    assert torch.equal(model(x), z)


def test_native_skip_equals_folded_exact_bias_at_fixed_x_moving_endpoints():
    """At fixed input, C's moving shortcut equals an exact readout-bias contribution."""

    # Dyadic coefficients admit an exact rational comparison of the two paths.
    model = grid.make_model("C", seed=7)
    assert model.skip is not None
    x = torch.zeros(64, dtype=torch.float64)
    x[0], x[1] = 2, -1

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        model.u.weight[0, 0] = 1
        model.v.weight[0, 0] = 1
        zero, quarter, one = Fraction(0), Fraction(1, 4), Fraction(1)

        points = [(zero, zero), (quarter, quarter), (one, one)]
        points.extend(((one, zero), (zero, one)))

        for t, s in points:
            for k in range(10):
                model.head.weight[k, 0] = float(1 + k * t)
                model.head.bias[k] = float(k - 2 * t)

                model.skip.weight[k, 0] = float(3 * s + k)
                model.skip.weight[k, 1] = float(1 - k * s)

            expected = [
                2 * (1 + k * t) + (k - 2 * t + 2 * (3 * s + k) - (1 - k * s))
                for k in range(10)
            ]

            logits = model(x)
            assert tuple(logits.shape) == (10,)
            assert [Fraction(v) for v in logits.tolist()] == expected


def test_synthetic_panel_is_balanced_namespace_specific_and_order_independent():
    """Panel ranking is class-balanced, namespace-bound, and input-order independent."""
    rows = {i: i % 10 for i in range(100)}
    ns = "synthetic-test/toy/test"
    panel = grid.rank_panel(rows, ns, "salt")
    assert panel == grid.rank_panel(dict(reversed(list(rows.items()))), ns, "salt")

    assert Counter(r["label"] for r in panel) == dict.fromkeys(range(10), 4)

    for r in panel:
        assert r["source_id"] == f"{ns}/{r['row']}"
        expected = hashlib.sha256(f"salt\0{r['source_id']}".encode()).hexdigest()
        assert r["rank_sha256"] == expected

    other = grid.rank_panel(rows, "synthetic-test/other/test", "salt")
    assert {r["source_id"] for r in other}.isdisjoint(r["source_id"] for r in panel)

    with pytest.raises(ValueError, match="class"):
        grid.rank_panel({i: 0 for i in range(40)}, ns, "salt")


def test_synthetic_idx_transform_is_fp64_pool_after_scaling():
    """IDX features scale in FP64 before averaging the overlapping spatial bins."""
    image = torch.arange(28 * 28).remainder(251).to(torch.uint8).reshape(1, 28, 28)
    actual = grid.idx_features(image)
    pixels = image.to(torch.float64).div(255)[0]

    bins = [slice(i * 28 // 8, ((i + 1) * 28 + 7) // 8) for i in range(8)]
    expected = [pixels[rows, cols].mean() for rows in bins for cols in bins]
    assert actual.shape == (1, 64) and actual.dtype == torch.float64
    torch.testing.assert_close(actual[0], torch.stack(expected), atol=3e-16, rtol=0)


@pytest.mark.parametrize("kind", ["old", "overlap", "repeated", "partial"])
def test_reject_invalid_design(tmp_path, kind):
    """Partial designs and reused, overlapping, or diagnostic seeds are rejected."""
    text = CONFIG.read_text()
    raw = tomllib.loads(text)
    first = raw["datasets"]["digits"]["calibration"][0]

    replacement = {
        "old": 201,
        "overlap": raw["datasets"]["digits"]["confirmation_reservation"][0],
        "repeated": raw["datasets"]["digits"]["calibration"][1],
    }

    if kind == "partial":
        text = text.replace('["A", "B"]', '["A"]', 1)
    else:
        text = text.replace(str(first), str(replacement[kind]), 1)

    cfg = tmp_path / "cells.toml"
    cfg.write_text(text)

    with pytest.raises(ValueError):
        grid.compile_grid(cfg)


def test_cli_no_overwrite_no_fake_panel_and_no_fit(tmp_path):
    """The CLI refuses overwrites, fabricated panels, and any fitting action."""
    dest = tmp_path / "plan.json"
    cmd = [sys.executable, "-m", "relu_jump.experiments.grid"]
    args = ["--config", str(CONFIG), "--out", str(dest)]
    env = {**os.environ, "PYTHONPATH": str(CONFIG.parents[2])}

    def run(*a):
        """Invoke the grid CLI in a temporary directory with the package on its path."""
        return subprocess.run(cmd + list(a), env=env, cwd=tmp_path, capture_output=True)

    assert run("dry-run", *args).returncode == 0
    saved = dest.read_bytes()
    assert len(json.loads(saved)["cells"]) == 4
    assert run("dry-run", *args).returncode != 0 and dest.read_bytes() == saved

    dest.unlink()
    digits = tmp_path / "digits"
    digits.mkdir()
    (digits / "digits.csv.gz").write_bytes(b"synthetic bytes")

    split_path = str(tmp_path / "split.json")
    source_args = ["--inputs", str(tmp_path), "--digits-split", split_path]
    failure = run("preflight", *args, *source_args)

    assert failure.returncode != 0 and b"SHA-256 mismatch" in failure.stderr
    assert not dest.exists()
    assert run("fit", *args).returncode != 0 and not dest.exists()


def _source_rows(inputs, panel, split_path):
    """Read original test labels and eligible IDs independently of panel builders."""
    folder = inputs / panel["input_directory"]
    if panel["dataset"] == "digits":
        split = json.loads(split_path.read_bytes())
        eligible = set(split["test"]) - set(split["probe_test_ids"])

        with gzip.open(folder / "digits.csv.gz", "rt", encoding="ascii") as f:
            digits = [list(map(int, row)) for row in csv.reader(f)]
        return [row[-1] for row in digits], eligible, digits, None

    labels = list(
        gzip.decompress((folder / "t10k-labels-idx1-ubyte.gz").read_bytes())[8:]
    )

    first = 32 if panel["dataset"] == "fashion_mnist" else 0
    eligible = set(range(first, 10_000))
    pixels = gzip.decompress((folder / "t10k-images-idx3-ubyte.gz").read_bytes())[16:]
    return labels, eligible, None, pixels


def _pool_raw_row(pixels, row):
    """Compute one row's scaled spatial averages directly from raw IDX pixels."""
    values = []

    for h in range(8):
        for w in range(8):
            value, count = 0.0, 0

            rows = range(h * 28 // 8, ((h + 1) * 28 + 7) // 8)
            cols = range(w * 28 // 8, ((w + 1) * 28 + 7) // 8)

            for y in rows:
                for x in cols:
                    value += pixels[row * 784 + y * 28 + x] / 255
                    count += 1

            values.append(value / count)
    return values


@pytest.mark.skipif(
    not os.environ.get("RELU_INPUTS"), reason="offline scientific inputs not supplied"
)
def test_real_panels_rank_original_rows_and_bind_transformed_features():
    """Real panels use the first four ranked eligible rows and bind exact features."""

    inputs = Path(os.environ["RELU_INPUTS"])
    split_path = Path(
        os.getenv("RELU_SPLIT", CONFIG.parents[3] / "data/digits-split.json")
    )

    plan = grid.compile_grid(CONFIG, "3x3", inputs=inputs, digits_split=split_path)
    salt = tomllib.loads(CONFIG.read_text())["panel_salt"]

    for panel_id, panel in plan["panels"].items():
        labels, eligible, digits, pixels = _source_rows(inputs, panel, split_path)
        assert len(panel["rows"]) == 40

        for label in range(10):
            candidates = [i for i in eligible if labels[i] == label]

            ranking = sorted(
                (hashlib.sha256(f"{salt}\0{panel_id}/{i}".encode()).hexdigest(), i)
                for i in candidates
            )

            chosen = [r for r in panel["rows"] if r["label"] == label]
            assert [(r["rank_sha256"], r["row"]) for r in chosen] == ranking[:4]
            for row in chosen:
                i = row["row"]
                assert row["source_id"] == f"{panel_id}/{i}"

                if panel["dataset"] == "digits":
                    x = [v / 16 for v in digits[i][:-1]]
                else:
                    x = _pool_raw_row(pixels, i)

                actual_hash = hashlib.sha256(struct.pack("<64d", *x)).hexdigest()
                assert actual_hash == row["x_sha256"]
