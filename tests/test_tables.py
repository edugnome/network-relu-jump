"""Recompute the CSV and TeX tables from the saved measurements."""

import csv
import hashlib
import io
import json
from statistics import median

# isort: split
import shutil
import subprocess
import sys
import tempfile
import unittest

# isort: split
from pathlib import Path

from relu_jump.reporting import details

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data/evidence"


def invoke(*args):
    """Run the source-only table command and capture its output without raising."""
    command = [sys.executable, "-S", "-B", "-m", "relu_jump", "tables", *map(str, args)]
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True)


class PublishedTables(unittest.TestCase):
    """End-to-end contracts for authenticated, deterministic CSV and TeX exports."""

    def setUp(self):
        """Allocate an isolated output directory with automatic cleanup per test."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_fresh_builds_and_idempotent_repeat(self):
        """Repeated exports preserve both file contents and checksums."""
        first = self.base / "a"
        second = self.base / "b"
        for d in (first, second, first):
            p = invoke("--out", d)

            self.assertEqual(p.returncode, 0, p.stderr)
        a = {p.name: p.read_bytes() for p in first.iterdir()}
        self.assertEqual(a, {p.name: p.read_bytes() for p in second.iterdir()})
        entries = a.pop("SHA256SUMS").decode().splitlines()
        sums = {name: h for h, name in (s.split("  ") for s in entries)}

        self.assertEqual(sums, {n: hashlib.sha256(b).hexdigest() for n, b in a.items()})
        for key in json.loads(a["captions.json"]):
            tex = a[key + ".tex"].decode().splitlines()
            rows = list(csv.DictReader(io.StringIO(a[key + ".csv"].decode())))
            self.assertEqual(sum(r.endswith(r"\\") for r in tex), len(rows) + 1)

            self.assertTrue(tex[0].startswith(r"\begin{tabular}"))
            self.assertEqual(tex[-1], r"\end{tabular}")
            self.assertEqual(len({r.count("&") for r in tex if r.endswith(r"\\")}), 1)

    def test_counts_missingness_and_denominators(self):
        """Missing medians leave each series with its own observation count."""
        f, _ = details.generate(details.Inputs(INPUTS))
        j = json.loads(f["counts.json"])

        self.assertEqual(
            j["input_manifest_sha256"],
            hashlib.sha256((INPUTS / "manifest.json").read_bytes()).hexdigest(),
        )
        d, fashion = j["c5"]

        self.assertEqual(
            (d["defined"], d["missing"], d["above"], d["t1_unresolved"]), (6, 4, 3, 109)
        )
        fields = ("defined", "missing", "above", "t2_unresolved")
        self.assertEqual(tuple(fashion[k] for k in fields), (5, 5, 3, 113))

        self.assertTrue(all(r["verdict"] == "insufficient_data" for r in j["c5"]))
        missing = [s for s in j["c5_seeds"] if not s["eta_resolved"]]
        self.assertEqual(len(missing), 9)

        absent = (
            s["above_threshold"] is None and s["median_eta"] is None for s in missing
        )
        self.assertTrue(all(absent))
        c2, c3, both = j["calibration_totals"]

        self.assertEqual(
            (c2["passed_cells"], c3["passed_cells"], both["passed_cells"]), (4, 4, None)
        )

        self.assertEqual(
            (both["selected"], both["resolved"], both["direct"], both["t2_nonvacuous"]),
            (324, 324, 320, 317),
        )

        self.assertEqual(
            sum(s["full_resolved"] for s in j["cells"] if s["batch"] == "CAL2"), 40
        )

        self.assertTrue(
            all(s["t1_pass"] is None for s in j["cells"] if s["batch"] == "CAL2")
        )
        cd = next(s for s in j["cells"] if s["cell"] == "C/digits")
        self.assertFalse(cd["pass_cell"])

        self.assertEqual(
            (cd["resolved"], cd["direct"], cd["passed_seeds"]), (36, 33, 2)
        )

        self.assertEqual(
            [(r["seed"], r["rank"]) for r in j["cal3_fallbacks"]],
            [(11002, 6), (11002, 11), (11003, 5), (12003, 10)],
        )

    def test_every_export_has_both_captions(self):
        """Every TeX table has a caption in both English and Russian."""
        files, _ = details.generate(details.Inputs(INPUTS))
        captions = json.loads(files["captions.json"])
        tables = {name[:-4] for name in files if name.endswith(".tex")}
        self.assertEqual(set(captions), tables)

        for table in tables:
            self.assertEqual(set(captions[table]), {"ru", "en"})
            for text in captions[table].values():
                self.assertTrue(text.strip())

    def test_exported_units_and_spectral_column_meanings(self):
        """TeX reports eta in percent and labels the two spectral checks separately."""
        files, _ = details.generate(details.Inputs(INPUTS))
        fields = ("median_eta", "median_min", "median_max")
        eta = details.csv_rows(files["eta.csv"])

        lines = files["eta.tex"].decode().splitlines()
        rows = [line.split(" & ") for line in lines if line.endswith(r" \\")][1:]

        for row, displayed in zip(eta, rows, strict=True):
            values = [float(value.rstrip(" \\")) for value in displayed[2:]]
            expected = [round(100 * float(row[field]), 2) for field in fields]
            self.assertEqual(values, expected)

        lines = files["spectra.tex"].decode().splitlines()
        header = next(line for line in lines if line.endswith(r" \\"))
        self.assertIn(r"\delta\sigma_{T1}", header)
        self.assertIn(r"\delta\sigma_{T2}", header)
        self.assertNotIn(r"\delta\sigma_2", header)

    def test_direction_ranges_are_ranges_of_run_medians(self):
        """The reported range spans the three run medians."""
        data = details.Inputs(INPUTS)
        files, _ = details.generate(data)
        rows = details.csv_rows(files["direction.csv"])
        events = data.rows("direction/events.csv")

        for row in rows:
            selected = [e for e in events if e["cell"] == row["cell"]]
            seeds = sorted({e["seed"] for e in selected})

            medians = [
                median(float(e["fraction"]) for e in selected if e["seed"] == seed)
                for seed in seeds
            ]
            self.assertEqual(float(row["all_fraction_median_of3"]), median(medians))

            self.assertEqual(float(row["slot_fraction_min"]), min(medians))
            self.assertEqual(float(row["slot_fraction_max"]), max(medians))
            self.assertGreater(
                min(medians), min(float(e["fraction"]) for e in selected)
            )

            self.assertLess(max(medians), max(float(e["fraction"]) for e in selected))

    def test_input_hash_and_untrusted_manifest(self):
        """The trusted digest detects edits to both the measurements and their index."""
        root = self.base / "inputs"
        shutil.copytree(INPUTS, root)
        p = root / "spectral/seeds.csv"
        p.write_bytes(p.read_bytes() + b"\n")

        out = self.base / "out"
        r = invoke("--inputs", root, "--out", out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("CAL3/seeds.csv", r.stderr)
        self.assertFalse(out.exists())

        mp = root / "manifest.json"
        m = json.loads(mp.read_bytes())
        m["files"]["CAL3/seeds.csv"]["sha256"] = hashlib.sha256(
            p.read_bytes()
        ).hexdigest()

        mp.write_text(json.dumps(m))
        r = invoke("--inputs", root, "--out", out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("reporting manifest SHA-256", r.stderr)
        self.assertFalse(out.exists())

    def test_reject_changed_run_summary(self):
        """A changed run summary fails the manifest check before any export."""
        root = self.base / "inputs"
        shutil.copytree(INPUTS, root)
        path = root / "paired/summaries.json"
        rows = json.loads(path.read_bytes())

        rows["A-digits-11001"]["seed"] = 11002
        path.write_bytes(details.encode(rows))
        with self.assertRaisesRegex(ValueError, "A-digits-11001/summary"):
            details.Inputs(root)

    def test_cross_checks_not_only_input_checksums(self):
        """Cross-checks catch inconsistent decisions and event identities."""
        data = details.Inputs(INPUTS)
        a = data.doc("CAL3/decision.json")
        a["cells"]["C/digits"]["calibration_pass"] = True
        data.files["CAL3/decision.json"] = json.dumps(a).encode()

        with self.assertRaisesRegex(ValueError, "C/digits"):
            details.cal_tables(data)
        data = details.Inputs(INPUTS)
        rows = [json.loads(r) for r in data.files["C5/digits.jsonl"].splitlines()]
        rows[1]["key"] = rows[0]["key"]

        data.files["C5/digits.jsonl"] = b"\n".join(json.dumps(r).encode() for r in rows)
        with self.assertRaisesRegex(ValueError, "duplicate event"):
            details.c5_tables(data)

    def test_outputs_refuse_collisions_and_symlinks(self):
        """Output collisions leave links and unrelated files untouched."""
        out = self.base / "out"
        out.mkdir()
        victim = self.base / "victim"
        victim.write_bytes(b"unchanged")

        p = out / "cells.tex"
        p.symlink_to(victim)
        for target in (out, self.base / "link"):
            if target != out:
                target.symlink_to(out, target_is_directory=True)

            result = invoke("--out", target)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unsafe path", result.stderr)
        p.unlink()
        p.write_text("manual")

        result = invoke("--out", out)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to overwrite", result.stderr)
        self.assertEqual(list(out.iterdir()), [p])
        self.assertEqual(p.read_text(), "manual")

        self.assertEqual(victim.read_bytes(), b"unchanged")

    def test_real_direction_release_and_event_identity(self):
        """Each directional record belongs to the expected set of selected events."""
        data = details.Inputs(INPUTS)
        cells, _, _ = details.cal_tables(data)
        rows, seeds, audit = details.direction(data, cells)
        counts = (audit["n_selected"], audit["n_direct"], audit["n_fallback"])

        self.assertEqual((len(rows), len(seeds), *counts), (9, 27, 324, 320, 4))
        self.assertEqual(
            audit["sign_by_source"]["ce_interval_fallback"],
            {"negative": 1, "positive": 3},
        )

        fashion = next(r for r in rows if r["cell"] == "C/fashion_mnist")
        self.assertEqual(
            (fashion["all_fraction_median_of3"], fashion["direct_fraction_median_of3"]),
            (0.016867469155650856, 0.015592049751400154),
        )

        base = data.rows("CAL2/events.csv")
        base[0]["event_key"] = base[1]["event_key"]
        data.files["CAL2/events.csv"] = details.csv_bytes(base)
        with self.assertRaisesRegex(ValueError, "A/digits"):
            details.direction(data, cells)
