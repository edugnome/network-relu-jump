"""Validate archived observations before aggregating and rendering their tables.

Event identities, run summaries and cohort decisions are cross-checked against
independent records. The diagnostic and calibration sampling gates stay distinct.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

# isort: split
import csv
import io
import tomllib

# isort: split
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import median

from relu_jump.archive.files import encode, read_index

from . import formats
from .formats import csv_bytes, table

MANIFEST_SHA = "5f6a3f3256247b3f5acf660804ac6ec35ac2c5948121956b1045dc76a78d2f56"
ORIGINAL_SHA = "91adcf7a4540f43659295e51cfab110d0ca489d6f4f3aa8d96705277616d4c3d"
ROOT = Path(__file__).resolve().parents[3]


def require(ok, message):
    """Reject a violated archive or aggregation invariant."""
    if not ok:
        raise ValueError(message)


def equal(actual, expected, where):
    """Require exact agreement and include both values in the failure message."""
    require(actual == expected, f"{where}: {actual!r} != {expected!r}")


def sha(raw):
    """Compute the SHA-256 identity of archived or rendered bytes."""
    return hashlib.sha256(raw).hexdigest()


def clean(path):
    """Reject traversal components and symlinks in a reporting path."""
    path = path.absolute()

    require(
        ".." not in path.parts
        and not any(p.is_symlink() for p in (path, *path.parents)),
        f"unsafe path: {path}",
    )

    return path


def read(path):
    """Read a regular file only after validating its entire path."""
    p = clean(path)
    require(p.is_file(), f"not a regular file: {p}")
    return p.read_bytes()


def publish(out, files):
    """Reuse identical outputs and detect conflicts before writing any file."""
    out = clean(out)
    absent = []
    for name, raw in files.items():
        p = clean(out / name)

        if p.exists():
            require(read(p) == raw, f"refusing to overwrite different contents: {p}")
        else:
            absent.append((p, raw))
    out.mkdir(parents=True, exist_ok=True)

    for p, raw in absent:
        with p.open("xb") as f:
            f.write(raw)


def csv_rows(raw):
    """Decode UTF-8 CSV bytes into rows keyed by column names."""
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


def json_bytes(obj):
    """Encode deterministic indented UTF-8 JSON with a final newline."""
    return (
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        + "\n"
    ).encode()


SERIES = {"C5": "diagnostic", "CAL2": "paired", "CAL3": "spectral"}


def _records(root, files):
    """Recreate the registered paths and bytes for comparison to the original index."""
    if not (root / "diagnostic").exists():
        return {name: read(root / name) for name in files}

    records = {}

    for key, folder in SERIES.items():
        for file, leaf in (("manifests", "manifest"), ("summaries", "summary")):
            index = read_index(read(root / folder / f"{file}.json"))
            for run, row in index.items():
                records[f"{key}/primary/{run}/{leaf}.json"] = encode(row)

    for name in files:
        batch, suffix = name.split("/", 1)
        if not suffix.startswith("primary/"):
            records[name] = read(root / SERIES.get(batch, batch) / suffix)

    equal(set(records), set(files), "run inventory")
    return records


class Inputs:
    """Authenticated archive bytes, binding metadata, and primary run summaries."""

    def __init__(self, root, originals=None):
        """Authenticate the manifest, indexed files, and optional original sources."""
        raw = read(root / "manifest.json")
        self.manifest_sha = sha(raw)
        original = self.manifest_sha == ORIGINAL_SHA

        require(
            original or self.manifest_sha == MANIFEST_SHA, "reporting manifest SHA-256"
        )
        if originals is not None and not original:
            raise ValueError("--verify-originals requires the full input manifest")

        manifest = json.loads(raw)
        self.bindings = manifest["bindings"]
        self.files = _records(root, manifest["files"])
        self.bodies = {}

        for name, entry in manifest["files"].items():
            equal(sha(self.files[name]), entry["sha256"], name)

            if originals is not None:
                original_sha = sha(read(originals / entry["source"]))
                equal(original_sha, entry["sha256"], entry["source"])

        for batch, bid in self.bindings.items():
            doc = self.doc(f"{batch}/binding.json")
            equal(doc["binding_id"], bid, batch)

            # Extracts are authenticated by the file index; full records by their ID.
            if not original:
                self.bodies[batch] = doc["fields"]
                continue
            body = doc["study" if batch == "C5" else "body"]

            canonical = (
                json.dumps(body, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode()
            equal(sha(canonical), bid, f"{batch} binding body")
            self.bodies[batch] = body

    def doc(self, name):
        """Decode one already authenticated JSON document."""
        return json.loads(self.files[name])

    def rows(self, name):
        """Parse rows from one already authenticated CSV document."""
        return csv_rows(self.files[name])

    def primary(self, batch, label, seed, index):
        """Cross-check one primary summary against its manifest and bound run slot."""
        tag = f"{label.replace('/', '-')}-{seed}"
        prefix = f"{batch}/primary/{tag}/"
        equal(sha(self.files[prefix + "manifest.json"]), index[tag], tag)
        manifest = self.doc(prefix + "manifest.json")

        identity = manifest.get("identity", manifest)
        equal(identity["binding_id"], self.bindings[batch], tag)
        equal(identity["seed"], seed, tag)
        if batch == "C5":
            equal(identity["cohort"], label, tag)

        else:
            equal(identity["slot"]["cell_id"], label, tag)

        equal(
            sha(self.files[prefix + "summary.json"]),
            manifest["files"]["measurement/summary.json"],
            tag,
        )

        primary = self.doc(prefix + "summary.json")
        equal(primary["seed"], seed, tag)
        return primary


def index_by(rows, key):
    """Index rows by a caller-supplied identity and reject duplicate keys."""
    out = {key(r): r for r in rows}
    equal(len(out), len(rows), "unique row identifiers")
    return out


def event_groups(rows, column, key, cap):
    """Group unique event keys by run and require consecutive capped ranks."""
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        slot = row[column], int(row["seed"])

        token = row[key]
        require(
            re.fullmatch("[0-9a-f]{64}", token) and (slot, token) not in seen,
            "invalid or duplicate event key",
        )

        seen.add((slot, token))
        groups[slot].append(row)

    for slot, group in groups.items():
        ranks = [int(r["rank"]) for r in group]
        expected = list(range(1, min(cap, len(group)) + 1))
        equal(ranks, expected, f"{slot} selection ranks")

    return groups


def counts(rows, field, states):
    """Count allowed states while rejecting unknown status labels."""
    c = Counter(r[field] for r in rows)
    require(set(c) <= set(states), f"unrecognized {field}: {c}")
    return {k: c[k] for k in states}


def total(rows, key):
    """Sum one numeric field over already validated rows."""
    return sum(r[key] for r in rows)


def _c5_sources(data):
    """Authenticate diagnostic design, law audits, and the complete seed roster."""
    batch = "C5"
    body = data.bodies[batch]
    cfg_raw = data.files["C5/confirm.toml"]
    equal(sha(cfg_raw), body["science"]["configs/confirm.toml"], "fixed-panel design")

    cfg = tomllib.loads(cfg_raw.decode())
    h1 = cfg["h1"]

    verified, law, official = (
        data.doc("C5/" + p + ".json")
        for p in ("verified", "official-law-audit", "official-h1-summary")
    )

    for bid in [verified["binding"], law["binding_id"], official["binding_id"]]:
        equal(bid, data.bindings[batch], batch)

    equal(
        official["law_audit_sha256"],
        sha(data.files["C5/official-law-audit.json"]),
        "spectral verification",
    )

    equal(official["science"], body["science_id"], "threshold protocol")
    require(
        law["all_20_complete"] and not law["robust_failure_ids"],
        "incomplete/changed C5 law audit",
    )

    seed_audit = index_by(
        data.rows("C5/seeds.csv"), lambda r: (r["dataset"], int(r["seed"]))
    )
    expected = {(d, s) for d, ss in body["slots"].items() for s in ss}
    equal(set(seed_audit), expected, "C5 slots")

    return body, cfg, h1, verified, law, official, seed_audit


def _c5_run(data, ds, s, group, a, verified, h1, h1rows, scan):
    """Reconcile diagnostic counts and exact-ratio medians for one run."""
    batch = "C5"
    key = ds, s
    p = data.primary("C5", ds, s, verified["seed_manifests"])
    equal((p["dataset"], p["namespace"]), (ds, data.bindings[batch]), str(key))

    ns = {k: int(a[k]) for k in ("scanned", "eligible", "selected", "measured")}
    equal(ns, p["counts"], str(key))
    scan.update(p["scan_status"])
    equal(ns["selected"], len(group), str(key))
    equal(ns["measured"], sum(r["measured"] for r in group), str(key))

    row = dict(dataset=ds, seed=s, **ns)

    laws = [
        ("t1", ("pass", "fail", "unresolved")),
        ("t2", ("pass", "fail", "unresolved")),
    ]
    laws += [("eta", ("resolved", "undefined", "unresolved"))]

    for fld, states in laws:
        cc = counts(group, fld if fld != "eta" else "eta_status", states)

        equal(cc, p[fld + "_status"], str(key))
        row.update({fld + "_" + k: n for k, n in cc.items()})
        if fld != "eta":
            for k in ("pass", "unresolved"):
                equal(cc[k], int(a[fld + "_" + k]), str(key))

    # Compare exact fractions to the registered threshold before display rounding.
    vals = [Fraction(r["eta_f"]) for r in group if r["eta_status"] == "resolved"]

    require(
        all((r["eta_f"] is not None) == (r["eta_status"] == "resolved") for r in group),
        str(key),
    )
    m = median(vals) if vals else None

    above = m > Fraction(h1["threshold"]) if m is not None else None
    row.update(median_eta=float(m) if m is not None else None, above_threshold=above)

    equal(
        row["median_eta"],
        float(a["median_eta"]) if a["median_eta"] else None,
        str(key),
    )

    equal(len(vals), int(a["eta_measurable"]), str(key))
    check = h1rows[s]

    equal(
        [check[k] for k in ("median", "above_threshold", "measurable", "selected")],
        [row["median_eta"], above, len(vals), len(group)],
        str(key),
    )

    return row


def _c5_cohort(ds, seeds, cfg, grouped, obs, la, ver, primary_h1, scan, reasons, h1):
    """Total the diagnostic counts and retain missing medians for empty runs."""
    equal(dict(scan), la["scan_status"], ds)
    equal(dict(reasons), la["reason_counts"], ds)
    row = dict(dataset=ds, role=cfg["cohorts"][ds]["role"], seeds=len(seeds))
    identifiers = ("dataset", "seed", "median_eta", "above_threshold")

    row.update({k: total(grouped, k) for k in grouped[0] if k not in identifiers})
    for k, n in la["counts"].items():
        equal(row[k], n, ds)
    for k, n in ver["counts"].items():
        equal(row[k], n, ds)

    for k in ("t1", "t2"):
        for state in ("pass", "fail", "unresolved"):
            equal(row[k + "_" + state], la[k].get(state, 0), ds)
    meds = [r["median_eta"] for r in grouped if r["median_eta"] is not None]
    events = [r["eta_f"] for r in obs if r["eta_status"] == "resolved"]

    row.update(defined=len(meds), missing=len(seeds) - len(meds))
    row.update(
        above=sum(r["above_threshold"] is True for r in grouped),
        threshold=h1["threshold"],
    )

    row.update(median_min=min(meds), median_max=max(meds))
    row.update(eta_event_min=min(events), eta_event_max=max(events))
    if row["missing"]:
        row["verdict"] = h1["missing_seed_median"]

    else:
        positive = row["above"] >= h1["minimum_positive_seeds"]
        row["verdict"] = "positive" if positive else "negative"

    equal(
        [row["above"], row["verdict"]],
        [primary_h1["positive_seeds"], primary_h1["status"]],
        ds,
    )

    recorded = [
        ver["defined_seed_medians"],
        ver["above_threshold_seed_medians"],
        ver["verdict"],
    ]

    equal([row["defined"], row["above"], row["verdict"]], recorded, ds)
    equal([min(events), max(events)], ver["eta_range_resolved_only"], ds)
    row.update(nonmeasurement_reasons=dict(reasons), scan_status=dict(scan))
    return row


def c5_tables(data):
    """Compare each run's exact median with the diagnostic threshold.

    The threshold count uses runs with a defined median. Check the totals against
    the independent summaries.
    """
    body, cfg, h1, verified, law, official, seed_audit = _c5_sources(data)
    seed_rows, cohorts = [], []
    for ds, seeds in sorted(body["slots"].items()):
        equal(seeds, cfg["cohorts"][ds]["seeds"], ds)

        obs = [
            json.loads(line) for line in data.files["C5/" + ds + ".jsonl"].splitlines()
        ]
        groups = event_groups(obs, "dataset", "key", cfg["selection"]["max_per_seed"])
        equal(set(groups), {(ds, s) for s in seeds}, ds)

        la, ver = law["cohorts"][ds], verified["cohorts"][ds]
        primary_h1 = official["cohorts"][ds]["primary"]
        h1rows = index_by(primary_h1["seeds"], lambda r: r["seed"])
        grouped = []
        scan: Counter[str] = Counter()

        reasons: Counter[str] = Counter()
        for s in seeds:
            group = groups[ds, s]

            row = _c5_run(
                data, ds, s, group, seed_audit[ds, s], verified, h1, h1rows, scan
            )
            grouped.append(row)
            reasons.update(r["reason"] for r in group if not r["measured"])

        row = _c5_cohort(
            ds, seeds, cfg, grouped, obs, la, ver, primary_h1, scan, reasons, h1
        )
        seed_rows.extend(grouped)
        cohorts.append(row)

    return cohorts, seed_rows


# Field names in the unmodified measurement records of the paired comparison.
PAIRED = {"v1_resolved": "full_resolved", "new_only": "compact_only"}
PAIRED.update(old_only="full_only", v2_resolved="resolved")
ARCHIVED = {v: k for k, v in PAIRED.items()}


def _historical_design(data, prefix, decision, design, body, bid, batch):
    """Verify the paired calibration grid, completion decisions, and event cap."""
    verified = data.doc(prefix + "verified.json")
    index = verified["seed_manifest_sha256"]
    spectra = data.doc(prefix + "spectra.json")
    equal(verified["binding"], bid, batch)

    require(decision["complete"] and decision["no_overlap_disputes"], batch)
    require(verified["complete"] and not verified["failures"], batch)

    slots: set[tuple[str, int]] = set()
    for a in design["architectures"]:
        for ds, seeds in design["calibration_seeds"].items():
            slots.update((f"{a}/{ds}", seed) for seed in seeds)

    equal(
        set(body["slots"]),
        {f"grid-v2/{c}/calibration/{s}" for c, s in slots},
        batch,
    )

    cap = design["event_cap"]
    return index, spectra, slots, cap


def _extension_design(data, decision, design, body, batch):
    """Verify the spectral extension's parent binding and registered run slots."""
    equal(design["parent_cal2_binding"], data.bindings["CAL2"], batch)

    equal(
        design["parent_decision_sha256"],
        sha(data.files["CAL2/decision.json"]),
        batch,
    )

    equal(design["fit_slots"], body["slots"], batch)
    slots = {(r["cell_id"], r["seed"]) for r in design["fit_slots"]}
    cap = design["cap"]
    index = decision["manifest_sha256"]

    require(not decision["missing"] and not decision["replay_missing"], batch)
    require(
        not decision["direct_violations"] and decision["confirmation_fits"] == 0, batch
    )

    return index, {}, slots, cap


def _read_series(data, grid, batch):
    """Authenticate one calibration design and reconcile all run inventories."""
    hist = batch == "CAL2"
    prefix = batch + "/"
    decision = data.doc(prefix + "decision.json")
    design = data.doc(prefix + "design.json")

    body, bid = data.bodies[batch], data.bindings[batch]
    equal(sha(data.files[prefix + "design.json"]), body["design_sha256"], batch)
    equal(decision["id" if hist else "binding"], bid, batch)
    equal(grid["historical_binding" if hist else "extension_binding"], bid, batch)

    if hist:
        index, spectra, slots, cap = _historical_design(
            data, prefix, decision, design, body, bid, batch
        )

    else:
        index, spectra, slots, cap = _extension_design(
            data, decision, design, body, batch
        )

    audits = index_by(
        data.rows(prefix + "seeds.csv"), lambda r: (r["cell"], int(r["seed"]))
    )
    groups = event_groups(data.rows(prefix + "events.csv"), "cell", "event_key", cap)
    equal(set(audits), slots, batch)

    equal(set(groups), slots, batch)
    equal(set(index), {f"{c.replace('/', '-')}-{s}" for c, s in slots}, batch)
    return decision, design, cap, slots, index, spectra, audits, groups


def _run_metrics(batch, key, rows, a, p, bid):
    """Compute calibration medians from the stored binary64 estimates of eta.

    Include resolved interval midpoints. The dimensionless ratio eta = ||E||F /
    ||M||F can exceed one.
    """
    cell, s = key
    hist = batch == "CAL2"

    equal(
        (p["binding_id"], p["architecture"] + "/" + p["dataset"]),
        (bid, cell),
        str(key),
    )

    ns = {k: int(a[k]) for k in ("scanned", "eligible", "selected")}
    equal(ns, p["counts"], str(key))
    equal(ns["selected"], len(rows), str(key))

    etas = counts(
        rows,
        "v2_eta_status" if hist else "eta_status",
        ("resolved", "undefined", "unresolved"),
    )

    equal(etas, p["eta_status"], str(key))

    matrix = counts(
        rows,
        "matrix_status" if hist else "matrix",
        ("checked_fp64", "ce_interval_fallback", "unresolved"),
    )

    equal(matrix, p["matrix_status"], str(key))
    etacol = "eta_f_descriptive" if hist else "eta"
    vals = [float(r[etacol]) for r in rows if r[etacol]]
    equal(len(vals), etas["resolved"], str(key))
    require(all(math.isfinite(x) and x >= 0 for x in vals), str(key))

    med = median(vals)
    equal(med, p["descriptive_eta_median"], str(key))

    equal(
        med,
        float(a["descriptive_eta_median" if hist else "median_eta"]),
        str(key),
    )

    sr = dict(batch=batch, cell=cell, seed=s, **ns)

    sr.update(
        resolved=etas["resolved"],
        eta_undefined=etas["undefined"],
        eta_unresolved=etas["unresolved"],
    )

    sr.update(direct=matrix["checked_fp64"], fallback=matrix["ce_interval_fallback"])
    sr.update(matrix_unresolved=matrix["unresolved"], median_eta=med)
    return sr


def _paired_coverage(sr, key, rows, p, design, cap):
    """Count paired resolution outcomes and apply the compact-coverage gate."""
    sr["full_resolved"] = sum(r["v1_eta_status"] == "resolved" for r in rows)
    sr["both"] = sum(
        r["v1_eta_status"] == r["v2_eta_status"] == "resolved" for r in rows
    )

    sr["full_only"] = sr["full_resolved"] - sr["both"]
    sr["compact_only"] = sr["resolved"] - sr["both"]
    sr["neither"] = len(rows) - sr["both"] - sr["full_only"] - sr["compact_only"]

    equal(
        {k: sr[PAIRED.get(k, k)] for k in p["contingency"]},
        p["contingency"],
        str(key),
    )

    passed = len(rows) == cap and sr["resolved"] >= design["coverage_min"]
    return passed


def _direct_coverage(sr, key, rows, a, p, design, cap, all_events):
    """Validate direct spectral coverage and retain interval-fallback identities."""
    cell, s = key
    direct = [r for r in rows if r["matrix"] == "checked_fp64"]
    ks = [int(r["k"]) for r in direct]

    untested = (
        (r["spectrum"] == "not_tested") == (r["matrix"] != "checked_fp64") for r in rows
    )
    require(all(untested), str(key))

    sr.update(
        t1_checked=len(direct), t1_pass=sum(r["spectrum"] == "pass" for r in direct)
    )
    sr.update(t2_nonvacuous=sum(k > 2 for k in ks), k_min=min(ks), k_max=max(ks))

    equal(
        [sr[k] for k in ("t1_pass", "t2_nonvacuous", "k_min", "k_max")],
        [int(a[k]) for k in ("direct_pass", "t2_nonvacuous", "k_min", "k_max")],
        str(key),
    )

    equal(
        [sr["t1_pass"], sr["t2_nonvacuous"]],
        [p["t1_status"]["pass"], p["t2_status"]["pass"]],
        str(key),
    )

    for field in ("signed_error_max", "sv_error_max", "t2_error_max"):
        sr[field] = float(a[field])

    passed = (
        len(rows) == cap
        and sr["resolved"] >= design["minimum_resolved"]
        and sr["direct"] >= design["minimum_direct"]
    )

    for r in rows:
        if r["matrix"] == "ce_interval_fallback":
            all_events[cell, s, int(r["rank"])] = r
    return passed


def _check_coverage(sr, key, rows, a, p, design, cap, all_events):
    """Reconcile a run's series-specific coverage gate with both audit records."""
    hist = sr["batch"] == "CAL2"
    if hist:
        passed = _paired_coverage(sr, key, rows, p, design, cap)

    else:
        passed = _direct_coverage(sr, key, rows, a, p, design, cap, all_events)

    sr["coverage_pass"] = passed
    equal(passed, p["coverage_gate"], str(key))
    equal(str(passed), a["coverage_pass"], str(key))
    fields: tuple[str, ...] = ("direct", "fallback", "full_resolved", "both")
    fields += ("compact_only", "full_only", "neither")

    for fld in fields:
        if fld in sr:
            field = ARCHIVED.get(fld, fld) if hist else fld
            equal(sr[fld], int(a[field]), str(key))

    equal(
        sr["resolved"],
        int(a["v2_resolved" if hist else "resolved"]),
        str(key),
    )


def _historical_cell(row, cell, spectra, dec):
    """Add the retrospective spectral comparison for paired measurements."""
    sp = spectra[cell]
    equal(sp["direct_count"], row["direct"], cell)
    equal(sp["skipped_not_direct"], row["selected"] - row["direct"], cell)

    row.update(
        gate="eta_coverage",
        pass_cell=row["passed_seeds"] == row["seeds"],
        spectrum_scope="post_run_descriptive",
    )

    row.update(
        t1_checked=sp["direct_count"], t1_pass=None, t2_nonvacuous=sp["nonvacuous_T2"]
    )
    row.update(k_min=sp["smallest_k"], k_max=sp["largest_k"])

    row.update(
        signed_error_max=sp["largest_signed_residual_F"],
        sv_error_max=sp["largest_t1_sigma_abs_deviation"],
        t2_error_max=sp["largest_guaranteed_t2_sigma_abs_deviation"],
    )

    fields = [("pass_cell", "all_three_coverage"), ("full_resolved", "v1_covered")]
    fields += [("resolved", "v2_covered"), ("eligible", "eligible")]
    fields += [("selected", "selected"), ("distinct_examples", "distinct_objects")]
    for f, g in fields:
        equal(row[f], dec[g], cell)


def _registered_cell(row, cell, ss, design, dec):
    """Combine registered direct-law checks and apply the cell-level gate."""
    row.update(gate="eta_direct_laws", spectrum_scope="registered_direct")
    row.update(t1_checked=total(ss, "t1_checked"), t1_pass=total(ss, "t1_pass"))

    row.update(
        t2_nonvacuous=total(ss, "t2_nonvacuous"),
        k_min=min(r["k_min"] for r in ss),
        k_max=max(r["k_max"] for r in ss),
    )

    row["pass_cell"] = (
        row["passed_seeds"] == row["seeds"]
        and row["direct"] == row["t1_pass"]
        and row["t2_nonvacuous"] >= design["minimum_nonvacuous_t2_per_cell"]
    )

    for f in ("signed_error_max", "sv_error_max", "t2_error_max"):
        row[f] = max(r[f] for r in ss)
    fields: tuple[str, ...] = ("scanned", "selected", "eligible")
    fields += ("direct", "fallback", "resolved")
    fields += ("distinct_examples", "t2_nonvacuous")

    for f in fields:
        equal(row[f], dec[f], cell)
    equal(row["pass_cell"], dec["calibration_pass"], cell)
    equal(row["t1_pass"], dec["direct_pass"], cell)


def _cell_metrics(batch, cell, ss, ee, spectra, design, dec):
    """Weight run medians equally and retain the series-specific spectral gate."""
    hist = batch == "CAL2"
    medians = [r["median_eta"] for r in ss]

    row = dict(
        batch=batch, cell=cell, seeds=len(ss), passed_seeds=total(ss, "coverage_pass")
    )
    fields: tuple[str, ...] = ("scanned", "eligible", "selected", "resolved")
    fields += ("eta_undefined", "eta_unresolved")

    fields += ("direct", "fallback", "matrix_unresolved", "full_resolved")
    fields += ("both", "compact_only", "full_only", "neither")
    for fld in fields:
        row[fld] = total(ss, fld) if fld in ss[0] else None

    row.update(
        median_eta=median(medians), median_min=min(medians), median_max=max(medians)
    )
    row.update(distinct_examples=len({r["example"] for r in ee}))

    if hist:
        _historical_cell(row, cell, spectra, dec)
    else:
        _registered_cell(row, cell, ss, design, dec)

    return row


def _fallback_events(data, all_events):
    """Join fallback causes to selected events and verify tolerance exceedance."""
    fallback = []
    audit = data.doc("CAL3/fallback.json")
    equal(audit["binding"], data.bindings["CAL3"], "fallback binding")
    causes = index_by(audit["events"], lambda r: (r["cell"], r["seed"], r["rank"]))

    equal(set(causes), set(all_events), "fallback IDs")
    for key, r in sorted(causes.items()):
        e = all_events[key]

        equal(
            [r["event_key"], r["k"], r["eta"]],
            [e["event_key"], int(e["k"]), float(e["eta"])],
            str(key),
        )

        equal(r["abs_eta_difference"], abs(r["eta"] - r["candidate_eta"]), str(key))
        require(
            r["relative_signed_error"] > audit["registered_relative_tolerance"],
            str(key),
        )

        enriched = dict(
            **r,
            cause=audit["matrix_mismatch"],
            rtol=audit["registered_relative_tolerance"],
        )

        fallback.append(enriched)
    return fallback


def _cal_cell(data, batch, cell, series, grid, all_events):
    """Reconcile one cell's run-first summaries with decision and grid records."""
    decision, design, cap, slots, index, spectra, audits, groups = series
    ss = []
    ee = []
    dec = decision["cells"][cell]

    for _, s in sorted(k for k in slots if k[0] == cell):
        key = cell, s
        rows = groups[key]
        ee.extend(rows)
        a = audits[key]

        p = data.primary(batch, cell, s, index)
        sr = _run_metrics(batch, key, rows, a, p, data.bindings[batch])
        _check_coverage(sr, key, rows, a, p, design, cap, all_events)
        ss.append(sr)
    row = _cell_metrics(batch, cell, ss, ee, spectra, design, dec)

    equal(
        [row["median_min"], row["median_max"]],
        dec["range_seed_eta_medians" if batch == "CAL2" else "range_seed_medians"],
        cell,
    )

    median_field = (
        "median_of_3_seed_medians" if batch == "CAL2" else "median_of_seed_medians"
    )
    equal(row["median_eta"], dec[median_field], cell)
    g = grid["cells"][cell]

    counts = ("eligible", "selected", "resolved", "direct")
    fields: tuple[str, ...] = ("batch", "seeds", *counts, "median_eta")
    recorded = ("batch", "seeds_completed", *counts, "median_of_seed_medians")
    equal([row[k] for k in fields], [g[k] for k in recorded], cell)
    equal([row["median_min"], row["median_max"]], g["range_seed_medians"], cell)

    return row, ss


def cal_tables(data):
    """Aggregate run medians, retaining each series' own coverage gate.

    CAL2 compares full and compact coordinates retrospectively; CAL3 also
    requires directly verified matrices and nonvacuous multiplicity checks.
    """
    grid = data.doc("CAL3/grid.json")
    cells, seeds = [], []
    all_events: dict[tuple[str, int, int], dict] = {}

    for batch in ("CAL2", "CAL3"):
        hist = batch == "CAL2"
        series = _read_series(data, grid, batch)
        decision, slots = series[0], series[3]

        for cell in sorted({k[0] for k in slots}):
            row, ss = _cal_cell(data, batch, cell, series, grid, all_events)
            seeds.extend(ss)
            cells.append(row)

        selected = [r for r in cells if r["batch"] == batch]

        equal(
            all(r["pass_cell"] for r in selected),
            decision["coverage_gate_pass" if hist else "all_five_pass"],
            batch,
        )

        if hist:
            for f, n in decision["counts"].items():
                equal(total(selected, PAIRED.get(f, f)), n, batch + " " + f)

    equal({r["cell"] for r in cells}, set(grid["cells"]), "3x3 grid")
    fallback = _fallback_events(data, all_events)
    return sorted(cells, key=lambda r: r["cell"]), seeds, fallback


def _direction_sources(data):
    """Authenticate directional audit files against their fixed release digest."""
    anchor = "9c2be437c12622891af856d1c215f5da83e4c5fbf5d0ced43261e3261b911076"
    release = data.files["direction/SHA256SUMS"]
    equal(sha(release), anchor, "direction release")

    hashes = {
        name: h
        for h, name in (line.split("  ") for line in release.decode().splitlines())
    }

    for file in ("audit.json", "events.csv", "seeds.csv", "cells.csv"):
        equal(sha(data.files["direction/" + file]), hashes["release/" + file], file)

    return anchor


def _direction_key(row):
    """Identify a selected event by cell, seed, and within-run rank."""
    return row["cell"], int(row["seed"]), int(row["rank"])


def _direction_events(data):
    """Match directional projections to the selected events by their keys."""
    base = {}
    for batch in ("CAL2", "CAL3"):
        matrix = "matrix_status" if batch == "CAL2" else "matrix"

        for r in data.rows(batch + "/events.csv"):
            identity = (batch, r["event_key"], r["example"], r["label"])
            base[_direction_key(r)] = (*identity, r[matrix])
    events = data.rows("direction/events.csv")
    idx = index_by(events, _direction_key)

    equal(set(base), set(idx), "direction selected events")

    values = []
    signs: defaultdict[str, Counter[str]] = defaultdict(Counter)
    by_slot = defaultdict(list)
    for k, r in idx.items():
        fields = ("series", "event_key", "example", "label", "matrix_status")

        equal(tuple(r[n] for n in fields), base[k], str(k))
        require(r["fraction_status"] == "resolved", "direction fraction")
        fraction = float(r["fraction"])
        require(math.isfinite(fraction) and 0 <= fraction <= 1, "direction fraction")

        values.append(fraction)

        signs[r["matrix_status"]][r["e_sign"]] += 1
        by_slot[k[:2]].append(r)
    return events, values, signs, by_slot


def _direction_seed(slot, rr, audit):
    """Compute all-event and direct-only fraction medians within one run."""
    direct = [r for r in rr if r["matrix_status"] == "checked_fp64"]
    row = dict(cell=slot[0], seed=slot[1], n=len(rr), n_direct=len(direct))
    row.update(n_fallback=len(rr) - len(direct), n_defined_fraction=len(rr))

    for sign in ("positive", "negative", "exact_zero", "indeterminate"):
        row["e_" + sign] = sum(r["e_sign"] == sign for r in rr)
    for k in row.keys() - {"cell", "seed"}:
        equal(row[k], int(audit[k]), str(slot))

    for subset, group in [("all", rr), ("direct", direct)]:
        fld = subset + "_fraction_median"

        row[fld] = median(float(r["fraction"]) for r in group)
        equal(row[fld], float(audit[fld]), str(slot))
    return row


def _direction_cell(basecell, seeds, ca):
    """Aggregate fraction run medians equally and retain their extrema."""
    c = basecell["cell"]
    ss = [s for s in seeds if s["cell"] == c]
    a = ca[c]
    row = dict(cell=c, batch=basecell["batch"], slots=len(ss), n=total(ss, "n"))

    row.update(n_direct=total(ss, "n_direct"), n_fallback=total(ss, "n_fallback"))

    equal(
        [row[k] for k in ("slots", "n", "n_direct", "n_fallback")],
        [basecell[k] for k in ("seeds", "selected", "direct", "fallback")],
        c,
    )

    for k in ("slots", "n", "n_direct", "n_fallback"):
        equal(row[k], int(a[k]), c)
    mids = [s["all_fraction_median"] for s in ss]

    row.update(
        all_fraction_median_of3=median(mids),
        direct_fraction_median_of3=median(s["direct_fraction_median"] for s in ss),
    )
    row.update(slot_fraction_min=min(mids), slot_fraction_max=max(mids))

    fields: tuple[str, ...] = ("all_fraction_median_of3", "direct_fraction_median_of3")
    fields += ("slot_fraction_min", "slot_fraction_max")
    for k in fields:
        equal(row[k], float(a[k]), c)

    for k in ("e_positive", "e_negative", "e_exact_zero", "e_indeterminate"):
        row[k] = total(ss, k)
    return row


def direction(data, cells):
    """Summarize the normalized projection f within each run and across runs.

    Divide |dUᵀ E dVq| by the operator norm of E and both step lengths to obtain
    f in [0, 1]. Each cell reports the median and range of three run medians. A
    separate calculation uses the checked FP64 matrices.
    """
    anchor = _direction_sources(data)
    events, values, signs, by_slot = _direction_events(data)

    sa = index_by(
        data.rows("direction/seeds.csv"), lambda r: (r["cell"], int(r["seed"]))
    )

    ca = index_by(data.rows("direction/cells.csv"), lambda r: r["cell"])
    equal(set(by_slot), set(sa), "direction seed identities")
    equal(set(ca), {r["cell"] for r in cells}, "direction cell identities")

    seeds = [
        _direction_seed(slot, rr, sa[slot]) for slot, rr in sorted(by_slot.items())
    ]
    out = [_direction_cell(basecell, seeds, ca) for basecell in cells]

    audit = data.doc("direction/audit.json")
    summary = dict(release_sha256=anchor, n_selected=len(events))
    summary.update(n_direct=total(out, "n_direct"), n_fallback=total(out, "n_fallback"))
    summary.update(fraction_min=min(values), fraction_max=max(values))

    summary.update(
        fraction_status=dict(Counter(r["fraction_status"] for r in events)),
        sign_by_source={s: dict(c) for s, c in signs.items()},
    )

    for k in summary.keys() - {"release_sha256"}:
        equal(summary[k], audit[k], "direction " + k)
    return out, seeds, summary


def _calibration_totals(cells):
    """Sum the event counts across series and retain each series' coverage status."""
    totals = []
    for batch in ("CAL2", "CAL3", "combined"):
        rr = [c for c in cells if c["batch"] == batch or batch == "combined"]
        t: dict[str, Any] = dict(batch=batch, cells=len(rr))

        fields: tuple[str, ...] = ("seeds", "scanned", "eligible")
        fields += ("selected", "resolved")
        fields += ("direct", "fallback", "matrix_unresolved")
        fields += ("t1_checked", "t2_nonvacuous")

        for k in fields:
            t[k] = total(rr, k)

        # The two series define separate gates; combined totals are descriptive.
        t.update(
            passed_seeds=None if batch == "combined" else total(rr, "passed_seeds"),
            passed_cells=None if batch == "combined" else total(rr, "pass_cell"),
            t2_vacuous=t["t1_checked"] - t["t2_nonvacuous"],
        )

        totals.append(t)
    return totals


def generate(data):
    """Return the detailed CSV and TeX reports plus the validated cell summaries."""
    cohorts, c5seeds = c5_tables(data)
    cells, seeds, fall = cal_tables(data)
    directional, dir_seeds, dir_summary = direction(data, cells)
    totals = _calibration_totals(cells)

    counts_doc = dict(
        format="hesse-relu.base-tables/1",
        input_manifest_sha256=data.manifest_sha,
        bindings=data.bindings,
    )

    counts_doc.update(c5=cohorts, c5_seeds=c5seeds, cells=cells)

    counts_doc.update(
        calibration_seeds=seeds, calibration_totals=totals, cal3_fallbacks=fall
    )

    counts_doc.update(
        direction_cells=directional,
        direction_seeds=dir_seeds,
        direction_summary=dir_summary,
    )

    counts_doc["scope"] = (
        "Diagnostic and balanced panels; retrospective comparison of directions."
    )
    files = {"counts.json": json_bytes(counts_doc)}
    captions = {}

    def emit(key, en, ru, rows, head, tex):
        """Register matching CSV, TeX, and bilingual captions for one table."""
        files[key + ".csv"] = csv_bytes(rows)
        files[key + ".tex"] = table(head, tex)
        captions[key] = {"en": en, "ru": ru}

    formats._emit_diagnostic(emit, cohorts)
    formats._emit_coverage(emit, cells)
    formats._emit_spectra(emit, cells)
    formats._emit_directions(emit, fall, directional)
    files["direction-seeds.csv"] = csv_bytes(dir_seeds)

    files["captions.json"] = json_bytes(captions)
    files["c5-seeds.csv"] = csv_bytes(c5seeds)

    files["calibration-seeds.csv"] = csv_bytes(seeds)
    files["calibration-totals.csv"] = csv_bytes(totals)
    return files, cells


def main(argv=None):
    """Validate the measurements and export the detailed tables."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump tables", description=__doc__
    )
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/evidence")

    parser.add_argument("--out", type=Path, default=ROOT / "runs/tables")
    parser.add_argument("--verify-originals", type=Path, metavar="PROJECT_ROOT")
    args = parser.parse_args(argv)
    files, _ = generate(Inputs(args.inputs, args.verify_originals))

    files["SHA256SUMS"] = "".join(
        f"{sha(raw)}  {name}\n" for name, raw in sorted(files.items())
    ).encode()
    publish(args.out, files)
    print(f"Verified base tables: {len(files)} files; {args.out}")


if __name__ == "__main__":
    main()
