"""Independently verify event selection and summaries from authenticated records.

Spectral tolerances use absolute deviations at each matrix's own scale; cell
statistics first aggregate within runs. All checks use the standard library.
"""

import csv
import hashlib
import json
from pathlib import Path

# isort: split
import math
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import median

from relu_jump.directions import control_summary, response
from relu_jump.reporting import series

DATA = Path(__file__).resolve().parents[3] / "results"
DATA_MANIFEST = "d2a8554a1d8a071cab6bc7543e0714abdff554cac2835e89b5cf357750ecdca7"


def require(value, message):
    """Reject an inconsistent authenticated-record or measurement invariant."""
    if not value:
        raise ValueError(message)


def sha(data):
    """Compute the SHA-256 digest of a record or manifest byte sequence."""
    return hashlib.sha256(data).hexdigest()


def verify_hashes(root):
    """Authenticate the exact file inventory against the fixed manifest digest."""
    manifest = (root / "SHA256SUMS").read_bytes()
    require(sha(manifest) == DATA_MANIFEST, "unexpected data manifest")
    expected = {}

    for line in manifest.decode("ascii").splitlines():
        digest, name = line.split("  ")
        file = root / name
        message = "unsafe name: " + name
        require(name not in expected and file.resolve() == file, message)

        require(root in file.parents and ".." not in Path(name).parts, message)
        require(not Path(name).is_absolute(), message)
        expected[name] = digest

    candidates = (
        p for p in root.rglob("*") if p.is_file() and p != root / "SHA256SUMS"
    )

    files = {
        p.relative_to(root).as_posix()
        for p in candidates
        if "__pycache__" not in p.parts
    }

    require(files == set(expected), "unexpected or missing files")
    for name, digest in expected.items():
        require(sha((root / name).read_bytes()) == digest, "hash: " + name)


def csv_rows(root, name):
    """Read UTF-8 CSV records while preserving their stored textual fields."""
    with (root / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def indexed(root, name, field="event_key"):
    """Index CSV or JSON-lines records and reject duplicate event identities."""
    if name.endswith(".csv"):
        rows = csv_rows(root, name)
    else:
        lines = (root / name).read_text(encoding="utf-8").splitlines()

        rows = [json.loads(v) for v in lines]
    result = {x[field]: x for x in rows}
    require(len(result) == len(rows), "duplicate key: " + name)
    return result


def run_name(r):
    """Form the network-dataset-seed run identifier used by archived windows."""
    return "-".join(r[k] for k in ("network", "dataset", "seed"))


def check_panels(root, protocol):
    """Verify input splits and ordered, balanced, disjoint evaluation panels."""
    raw = (root.parent / "data/digits-split.json").read_bytes()
    inputs = protocol["input_digest_by_dataset"]["digits/test"]
    # The split has a single digest, the compressed input a pair of digests.
    (split_digest,) = (v for v in inputs.values() if isinstance(v, str))
    require(sha(raw) == split_digest, "digits split hash")

    split = json.loads(raw)
    train, test = set(split["train"]), set(split["test"])
    require(len(train) == len(split["train"]) == 1347, "digits partition")
    require(len(test) == len(split["test"]) == 450, "digits partition")
    require(train | test == set(range(1797)), "digits partition")

    groups: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    labels = {}
    for p in csv_rows(root, "panels.csv"):
        ds = p["dataset"]

        k = p["panel"], ds
        i = int(p["example_id"])

        require(
            int(p["position"]) == len(groups[k]) + 1 and i not in groups[k],
            "panel order",
        )
        require(i in test if ds == "digits" else 0 <= i < 10000, "test row")

        groups[k].append(i)
        if p["panel"] == "2-3":
            ns = ds + "/test"
            salt = protocol["panel_salts"][ns]

            require(
                sha(f"{salt}\0{ns}/{i}".encode()) == p["panel_hash"], "panel ID hash"
            )
            labels[ds, i] = int(p["label"])

    require(
        groups["1", "digits"] == split["test"][:32]
        and groups["1", "fashion_mnist"] == list(range(32)),
        "initial panels",
    )

    for ds in ("digits", "fashion_mnist", "kmnist"):
        ids = groups["2-3", ds]

        require(
            not (set(ids) & set(groups.get(("1", ds), [])))
            and Counter(labels[ds, i] for i in ids) == {y: 4 for y in range(10)},
            "balanced disjoint panels",
        )

    require(sum(map(len, groups.values())) == 184, "panel size")
    return groups, labels


def identity(e, run, panels, protocol):
    """Verify candidate coordinates and recover its salted selection-order hash."""
    ds = run["dataset"]
    ss = run["series"]
    i = int(e["example_id"])
    n = int(e["neuron"])

    step = int(e["step_before"])
    t = float.fromhex(e["root_f64_hex"])

    require(
        i in panels["1" if ss == "1" else "2-3", ds]
        and int(run["first_step"]) <= step < int(run["last_step"]),
        "outside panel/window",
    )

    width = 8 if run["network"] == "A" else 16
    require(
        0 <= n < width and 0 < t < 1 and t.hex() == e["root_f64_hex"], "neuron or time"
    )

    seg = dict(dataset=ds, split="test", seed=int(run["seed"]), example=i)
    seg.update(step_before=step, step_after=step + 1)
    doc = dict(fraction=t.hex(), layer="V", neuron=n, segment=seg)

    key = sha(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )
    require(key == e["event_key"], "event key: " + key)
    return sha(protocol["event_salts"][ss].encode() + b"\0" + bytes.fromhex(key)), key


def check_root(e):
    """Verify exact quadratic time rounds to the stored binary64 coordinate."""
    # All selected roots have the form c +/- sqrt(r). Compare exactly
    # with the midpoints to the next binary64 numbers, without evaluating sqrt.
    c = Fraction(e["root_center"])
    r = Fraction(e["root_radical"])
    s = int(e["root_side"])
    t = float.fromhex(e["root_f64_hex"])

    require(
        s in (-1, 1) and r > 0 and int(e["step_after"]) == int(e["step_before"]) + 1,
        "quadratic root or steps",
    )

    def greater(v):
        """Compare the quadratic root strictly to a rational midpoint."""
        d = v - c
        return (d < 0 or r > d * d) if s == 1 else (d < 0 and r < d * d)

    require(
        greater((Fraction(math.nextafter(t, 0.0)) + Fraction(t)) / 2)
        and not greater((Fraction(t) + Fraction(math.nextafter(t, 1.0))) / 2),
        "exact root to binary64",
    )


def check_fraction(e):
    """Validate the dimensionless bilinear fraction and its outward error bound."""
    # Recover the original binary64 values before converting to exact fractions.
    point, lo, hi, error = (
        Fraction(float(e[n])) for n in ("f", "f_lo", "f_hi", "f_error_bound")
    )

    # The interval encloses the analytical value. The distance to the farther
    # endpoint bounds the error of the computed estimate.
    message = "f_error_bound: " + e["event_key"]
    require(0 <= lo <= hi <= 1 and 0 <= point <= 1, message)
    require(max(abs(point - lo), abs(point - hi)) <= error, message)

    estimate = abs(float(e["E_action"])) / (
        float(e["E_opnorm"]) * float(e["dU_norm"]) * float(e["dVq_norm"])
    )
    require(estimate == float(point), "physical fraction")


def check_spectrum(e, s, archived):
    """Authenticate the recorded series 3 spectrum and check both predictions."""
    if e["series"] == "3":
        for field in ("alpha", "rho", "residual_sv", "slice_sv"):
            require(s[field] == archived[field], "archived series 3: " + field)
    return spectral_errors(e, s)


def spectral_errors(e, s):
    """Check absolute spectral deviations from the predicted levels.

    The slice uses full axes in series 2 and active axes in series 3. T2 checks
    the k-2 nearest singular values to |alpha| and is vacuous for k <= 2.
    """
    k = int(e["k"])
    m = 12 if e["network"] == "A" else 24
    ss = e["series"]
    rho = s["rho"]

    level = s["L"]
    alpha = abs(s["alpha"])

    require(
        1 <= rho <= math.sqrt(65) and math.isclose(alpha * rho, level, rel_tol=4e-16),
        "spectral level",
    )
    require(level > 2.6e-5 if ss == "2" else level > 1e-9, "nonzero level")

    for field, n in (("residual_sv", m), ("slice_sv", m if ss == "2" else k)):
        values = s[field]
        ordered = len(values) == n and values == sorted(values, reverse=True)
        finite = ordered and all(0 <= v and math.isfinite(v) for v in values)
        require(finite, "spectrum size or order")

    require(len(s["slice_sv"]) == int(e["slice_size"]), "slice size")
    e1 = max(abs(v - (level if i < k else 0)) for i, v in enumerate(s["residual_sv"]))
    e2 = sorted(abs(v - alpha) for v in s["slice_sv"])[k - 3] if k > 2 else None

    # Retrospective comparison in series 2; pre-specified only in series 3.
    require(
        0 <= s["signed_error"] <= 1e-9 + 1e-7 * math.sqrt(k) * level
        and e1 <= 1e-9 + 1e-7 * level,
        "residual comparison",
    )

    require(e2 is None or e2 <= 1e-9 + 1e-7 * alpha, "multiplicity comparison")
    return e1, e2, s["signed_error"]


def _inventory(root, runs, panels, protocol):
    """Reconcile eligible candidates, selected events, and direct-only spectra."""
    inventory = defaultdict(list)
    seen = set()
    for e in csv_rows(root, "candidates.csv"):
        name = e["run"]

        pair = name, e["example_id"], e["step_before"]
        require(pair not in seen, "multiple candidates for one example/segment")
        seen.add(pair)
        inventory[name].append(identity(e, runs[name], panels, protocol))
    groups = defaultdict(list)

    archive = indexed(root, "archived.jsonl")
    spectra = indexed(root, "spectra.jsonl")
    for e in csv_rows(root, "events.csv"):
        groups[run_name(e)].append(e)
    keys = [e["event_key"] for g in groups.values() for e in g]

    require(len(keys) == len(set(keys)) == 564, "selected events")
    require(set(keys) == set(archive) and set(groups) == set(runs), "selected events")

    selected = (e for g in groups.values() for e in g)
    direct_keys = {
        e["event_key"] for e in selected if e["matrix_status"] == "checked_fp64"
    }

    require(set(spectra) == direct_keys, "spectral coverage")
    return inventory, groups, archive, spectra


def _check_window(name, r, window, entries, g, protocol):
    """Verify scan denominators and the first twelve hash-ranked eligible events."""
    ss = r["series"]

    require(
        len(window["states"]) == 65
        and int(r["last_step"]) - int(r["first_step"]) == 64,
        "window size",
    )

    scanned = int(r["scanned"])
    require(
        scanned == sum(window["scan"].values()) == 64 * (32 if ss == "1" else 40),
        "scan count",
    )

    require(
        window["replayed"] == (name in protocol["replays"].get(ss, [])),
        "repeat status",
    )

    require(
        window["scan"]["eligible"] == len(entries) == int(r["eligible"])
        and entries == sorted(set(entries)),
        "candidate count/order",
    )

    require(
        len(g) == int(r["selected"]) == 12
        and [int(e["selection_rank"]) for e in g] == list(range(1, 13)),
        "selection rank",
    )

    require(
        [(v["order_hash"], v["event_key"]) for v in g] == entries[:12],
        "not the first 12: " + name,
    )


def _check_matrix(e, a, name, cell, labels, spectra, stats):
    """Validate one matrix observation and update direct/fallback populations."""
    ss, ds, event = e["series"], e["dataset"], e["event_key"]
    counts, direct_count, errors, bounds, fallback = stats
    require(labels[ds, int(e["example_id"])] == int(e["label"]), "event class")
    low, high, val = (float(e[n]) for n in ("eta_lo", "eta_hi", "eta"))

    require(0 < low <= val <= high, "eta interval")
    require(
        val == low + (high - low) * 0.5 and high - low <= 1e-12 * low, "eta interval"
    )

    direct = e["matrix_status"] == "checked_fp64"
    check_fraction(e)
    active = int(e["k"]) > 2
    counts["selected"] += 1

    counts["direct"] += direct
    counts["all_k_gt_2"] += active
    counts["direct_k_gt_2"] += direct and active
    require(len(a["arrays"]) == 28 and len(a["block_status"]) == 7, "control record")

    if direct:
        require(not a["failed_tests"] and a["matrix_reason"] is None, "accepted block")
        require(set(a["block_status"].values()) == {"agree"}, "accepted block")

        direct_count[name] += 1
        errors[cell].append(check_spectrum(e, spectra[event], a))
        if active:
            bound = float(e["delta_h_max_entry_error"]) * int(e["slice_size"])

            require(bound >= 0, "delta")
            bounds[ss].append(bound)

    else:
        # Only the signed residual norm exceeded its tolerance in these four events.
        problem = "unexpected refusal"
        require(e["matrix_status"] == "ce_interval_fallback", problem)
        require(a["failed_tests"] == {"residual": ["signed_frobenius_ok"]}, problem)
        require(a["matrix_reason"] == "residual: mismatch", problem)

        status = a["block_status"]
        require(status.get("residual") == "mismatch", problem)
        require(
            all(v == "agree" for k, v in status.items() if k != "residual"), problem
        )

        fallback.append(float(e["f_error_bound"]))


def _check_coverage(
    eligibility, early_count, first, paired, counts, fallback, direct_count, runs
):
    """Reconcile series-specific coverage, missingness, and fallback denominators."""
    require(eligibility == {"1": 2323, "2": 1588, "3": 2321}, "scan totals")
    require(early_count == {"digits": 38, "fashion_mnist": 7}, "series 1 availability")

    for ds, v in sorted(first.items()):
        valid = [x for x in v if x is not None]
        n = sum(x > 0.1 for x in valid)
        expected = {"digits": 6, "fashion_mnist": 5}[ds]
        require(len(v) == 10 and len(valid) == expected and n == 3, "initial decision")

    require(
        len(paired) == 40 and f"{max(paired):.2e}" == "6.60e-14", "paired comparison"
    )

    totals = dict(selected=324, direct=320, all_k_gt_2=321, direct_k_gt_2=317)
    require(counts == totals, "later populations")
    require(len(fallback) == 4 and max(fallback) < 5.56e-17, "later populations")

    require(
        sum(direct_count[n] >= 11 for n, r in runs.items() if r["series"] == "3") == 14,
        "coverage by run",
    )

    require(
        [direct_count["C-digits-" + str(v)] for v in (11001, 11002, 11003)]
        == [12, 10, 11],
        "coverage C/digits",
    )


def _summarize_cells(root, cells, groups, runs, spectra, errors, responses):
    """Compare run-first percentage summaries and absolute spectral maxima."""
    table = {}
    summary = indexed(root, "spectral-summary.csv", "cell")
    require(set(summary) == set(cells) and len(cells) == 9, "spectral cells")

    for cell, g in sorted(cells.items()):
        require(len(g) == 3, "runs per cell")
        eta, f, direct, lo, hi, fl, fh = [100 * median(v) for v in zip(*g, strict=True)]

        require(
            round(eta, 2) == round(lo, 2) == round(hi, 2)
            and round(f, 2) == round(fl, 2) == round(fh, 2),
            "reported precision",
        )

        if cell == "C/fashion_mnist":
            require(f"{direct:.2f}" == "1.56", "direct median")
        later_runs = (n for n in groups if runs[n]["series"] != "1")

        cell_runs = (
            n
            for n in later_runs
            if runs[n]["network"] + "/" + runs[n]["dataset"] == cell
        )

        rows = [e for n in cell_runs for e in groups[n]]
        sr = summary[cell]
        group_id = rows[0]["series"]

        expected_scope = (
            "post_run_descriptive" if group_id == "2" else "registered_direct"
        )
        message = "spectrum provenance: " + cell
        require(all(v["series"] == group_id for v in rows), message)

        require(sr["batch"] == "CAL" + group_id, message)
        require(sr["spectrum_scope"] == expected_scope, message)
        require(sr["t1_pass"] == ("" if group_id == "2" else sr["t1_checked"]), message)

        ks = [int(e["k"]) for e in rows if e["event_key"] in spectra]
        counts = len(ks), sum(k > 2 for k in ks), min(ks), max(ks)
        fields: tuple[str, ...] = ("t1_checked", "t2_nonvacuous", "k_min", "k_max")
        require(counts == tuple(int(sr[i]) for i in fields), "spectral counts")

        maxima = [
            max(z for z in col if z is not None)
            for col in zip(*errors[cell], strict=True)
        ]
        fields = ("sv_error_max", "t2_error_max", "signed_error_max")

        require(maxima == [float(sr[v]) for v in fields], "spectral maxima: " + cell)
        table[cell] = (f"{eta:.2f}", responses[cell], f"{f:.2f}")
    return table


def _check_original_measurement(e, a):
    """Match the full-coordinate result or its recorded reason for failure."""
    resolved = a["old_eta"] is not None

    require(
        e["old_eta_status"] == ("resolved" if resolved else "unresolved"),
        "full-coordinate status",
    )

    reason = (
        None
        if resolved
        else "backward contraction spacing exceeds absolute path budget"
    )

    require(a["old_reason"] == reason, "refusal reason")
    return resolved


def _run_medians(g):
    """Compute fractional run medians, including a separate direct-only f median."""

    def med(field, only_checked=False):
        """Take a stored field's median over all or directly verified run events."""
        selected = (
            v for v in g if not only_checked or v["matrix_status"] == "checked_fp64"
        )

        return median(float(v[field]) for v in selected)

    point_medians = (med("eta"), med("f"), med("f", True))
    intervals = (med("eta_lo"), med("eta_hi"), med("f_lo"), med("f_hi"))
    return (*point_medians, *intervals)


def _check_run(r, g, archive, selection, measurements, history):
    """Verify selection and roots before checking each run's measurement policy."""
    name, panels, protocol = selection
    labels, spectra, stats = measurements
    early_count, paired = history
    ss, ds = r["series"], r["dataset"]

    cell = r["network"] + "/" + ds

    for e in g:
        valid = (
            e["series"] == ss and identity(e, r, panels, protocol)[0] == e["order_hash"]
        )
        require(valid, "selection identity")

        check_root(e)
        a = archive[e["event_key"]]
        if ss != "3":
            resolved = _check_original_measurement(e, a)

            if ss == "1":
                require(
                    (float(e["eta"]) if e["eta"] else None) == a["old_eta"],
                    "initial eta",
                )

                early_count[ds] += resolved

                continue
            if resolved:
                paired.append(abs(a["old_eta"] - float(e["eta"])))
        _check_matrix(e, a, name, cell, labels, spectra, stats)


def verify(root=DATA):
    """Verify archived selections, spectra and medians using the standard library.

    Each run contributes its first twelve ranked events from 64 training steps.
    Cell summaries weight the three run medians equally. The diagnostic series
    retains its original admission decisions independently of later analyses.
    """
    root = root.resolve()
    verify_hashes(root)
    protocol = json.loads((root / "protocol.json").read_bytes())
    require(protocol["response"]["scope"] == "retrospective", "response scope")

    panels, labels = check_panels(root, protocol)

    runs = {run_name(r): r for r in csv_rows(root, "runs.csv")}
    windows = json.loads((root / "windows.json").read_bytes())
    require(set(windows) == set(runs) and len(runs) == 47, "runs")
    inventory, groups, archive, spectra = _inventory(root, runs, panels, protocol)
    events = [e for g in groups.values() for e in g]

    response_rows = indexed(root, "response.csv")
    controls = indexed(root, "controls.jsonl")
    responses = response.verify(events, response_rows)
    totals = control_summary.verify(events, response_rows, controls, protocol)
    first = defaultdict(list)

    cells = defaultdict(list)
    errors: defaultdict[str, list[tuple]] = defaultdict(list)
    bounds: defaultdict[str, list[float]] = defaultdict(list)
    paired: list[float] = []
    fallback: list[float] = []

    counts: Counter[str] = Counter()
    direct_count: Counter[str] = Counter()
    early_count: Counter[str] = Counter()
    eligibility: Counter[str] = Counter()
    stats = counts, direct_count, errors, bounds, fallback

    for name, r in runs.items():
        ss, ds = r["series"], r["dataset"]
        cell = r["network"] + "/" + ds
        g, entries = groups[name], inventory[name]
        _check_window(name, r, windows[name], entries, g, protocol)

        eligibility[ss] += len(entries)
        selection = name, panels, protocol
        measurements = labels, spectra, stats
        _check_run(r, g, archive, selection, measurements, (early_count, paired))

        if ss == "1":
            values = [float(v["eta"]) for v in g if v["eta"]]
            first[ds].append(median(values) if values else None)
        else:
            cells[cell].append(_run_medians(g))

    _check_coverage(
        eligibility, early_count, first, paired, counts, fallback, direct_count, runs
    )
    table = _summarize_cells(root, cells, groups, runs, spectra, errors, responses)

    require(sum(map(len, bounds.values())) == 317, "slice perturbation")
    require(max(bounds["2"]) <= 1.3763e-12, "slice perturbation")
    require(max(bounds["3"]) <= 1.1802e-13, "slice perturbation")

    require(
        protocol["series1_diagnostic"]["scope"] == "post_hoc"
        and protocol["series1_diagnostic"]["replaces_original"] is False,
        "series 1 scope",
    )

    series.first_series(
        events, archive, indexed(root, "diagnostic/series1.jsonl", "key")
    )
    series.reported_precision(events, spectra, response_rows, controls)
    return table, totals
