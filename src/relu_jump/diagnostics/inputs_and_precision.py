"""Relate input coverage and numerical precision to test accuracy.

Evaluate the full test sets at the first and last checkpoints. Bound the median
over twelve selected events by allowing each missing eta to take any nonnegative
value.
"""

import collections
import hashlib
import json
import statistics
import sys

# isort: split
import csv
import gzip
import io
import struct
from pathlib import Path

import torch
from torch.nn import functional as F


def digest(raw):
    """Hash raw or compressed input bytes for source verification."""
    return hashlib.sha256(raw).hexdigest()


def file_sha(p):
    """Compute the SHA-256 digest of a saved input."""
    with p.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def read(p):
    """Decode JSON metadata for the diagnostic archive."""
    return json.loads(p.read_bytes())


def med(a):
    """Return the ordinary sample median, or None for an empty sample."""
    return statistics.median(a) if a else None


def _test_sources(run, name):
    """Authenticate packed and decompressed test-source bytes against the registry."""
    src = run / "source"
    inp = run / "inputs"
    reg = read(src / "configs/protocol-inputs.json")[name]
    byname = {}

    for item in reg["files"]:
        if name != "digits" and "t10k" not in item["path"]:
            continue

        packed = (inp / item["path"]).read_bytes()
        raw = gzip.decompress(packed)

        assert (
            digest(packed) == item["packed_sha256"]
            and digest(raw) == item["raw_sha256"]
        )
        byname[item["path"]] = raw

    return byname


def full_test(run, name):
    """Reconstruct test features, labels and original row numbers."""
    byname = _test_sources(run, name)

    if name == "digits":
        text = io.StringIO(byname["digits/digits.csv.gz"].decode("ascii"))
        a = [[int(v) for v in row] for row in csv.reader(text)]
        ids = read(run / "source/configs/digits-split-v1.json")["test"]

        x = torch.tensor([a[i][:-1] for i in ids], dtype=torch.float64) / 16
        y = torch.tensor([a[i][-1] for i in ids])
        return x, y, ids

    xbody = byname["fashion/t10k-images-idx3-ubyte.gz"]
    ybody = byname["fashion/t10k-labels-idx1-ubyte.gz"]

    shape = 2051, 10000, 28, 28
    assert struct.unpack_from(">4I", xbody) == shape and struct.unpack_from(
        ">2I", ybody
    ) == (2049, 10000)

    imgs = torch.frombuffer(bytearray(xbody[16:]), dtype=torch.uint8).reshape(
        10000, 1, 28, 28
    )

    # Pool each original image before flattening, preserving the registered 64 features.
    pieces = [
        F.adaptive_avg_pool2d(part.double() / 255, (8, 8)).reshape(-1, 64)
        for part in imgs.split(512)
    ]

    x = torch.cat(pieces)
    y = torch.frombuffer(bytearray(ybody[8:]), dtype=torch.uint8).long()
    return x, y, list(range(10000))


def acc(state, x, y):
    """Score bias-last U,V,A endpoints and describe their top-two logit gaps."""
    for i, g in enumerate(["U", "V", "A"]):
        p = state[g]
        x = F.linear(x, p[:, :-1], p[:, -1])
        x = x.relu() if i < 2 else x

    n = len(x)
    top = x.topk(2).values
    result = {"accuracy": float((x.argmax(1) == y).sum()) / n}
    result["ce"] = float(F.cross_entropy(x, y))
    result["gap_median"] = med((top[:, 0] - top[:, 1]).tolist())

    return result


def bounds(values, missing):
    """Bound the median over all nonnegative completions of the sample.

    None denotes an unbounded upper endpoint.
    """
    n = len(values) + missing
    assert n == 12

    def midpoint(xs):
        """Average the two central values of an ordered twelve-event completion."""
        return (xs[n // 2 - 1] + xs[n // 2]) / 2

    v = sorted(values)
    lo = midpoint([0.0] * missing + v)
    up = midpoint(v + [float("inf")] * missing)
    return lo, up if up < float("inf") else None


def _measured_diagnostics(e, seed, k, live, tags):
    """Compare each numerical uncertainty with its own tolerance.

    The stored t1 fields describe the residual spectrum and t2 describes the
    bias–weight slice. Matrix, rank and multiplicity checks use separate cutoffs.
    """
    m = e["metrics"]
    ecomp = m["t1"]["e"]

    tags["matrix_" + ecomp["matrix_status"]] += 1
    tags["rank_" + m["t1"]["rank_status"]] += 1
    tags["plateau_" + m["t1"]["plateau_status"]] += 1

    counts = ecomp["rank_counts"]
    tags["rank_interval_nontrivial"] += int(counts[0] != counts[-1])
    tags["even_zero_cannot_be_excluded"] += int(
        ecomp["rank_radius"] > ecomp["rank_cutoff"]
    )

    tags["matrix_radius_above_cutoff"] += int(
        ecomp["matrix_radius"] > ecomp["matrix_cutoff"]
    )

    tags["plateau_radius_above_cutoff"] += int(
        m["t1"]["plateau_radius"] > m["t1"]["plateau_cutoff"]
    )

    row = dict(seed=seed, id=e["event_key"], k=k, L=live, alpha=m["alpha"])
    row["ratio_radius_to_rank_threshold"] = ecomp["rank_radius"] / ecomp["rank_cutoff"]
    row["ratio_radius_to_matrix_threshold"] = (
        ecomp["matrix_radius"] / ecomp["matrix_cutoff"]
    )

    row.update(rank_counts=ecomp["rank_counts"], T1=m["t1_status"], T2=m["t2_status"])
    return row


def _selected_diagnostics(events, seed):
    """Summarize selected versus measured coverage and unresolved-median completions."""
    tags: collections.Counter[str] = collections.Counter()
    chosen_ids, measured_ids = set(), set()
    features, cases, rows, resolved, ones = [], [], [], [], []
    measured_count = 0

    for e in events:
        rec, m = e["record"], e["metrics"]
        eid = rec["event_id"]["segment"]["example"]
        chosen_ids.add(eid)
        branches = rec["branches"]

        k = sum(branches["u_mask"])
        live = max(sum(branches["left_v"]), sum(branches["right_v"]))
        measured = e["blocks"] is not None
        measured_count += int(measured)
        features.append((int(measured), k, live))

        cases.append((eid, e["label"], int(measured)))
        ones.append(eid)
        if measured:
            measured_ids.add(eid)
            rows.append(_measured_diagnostics(e, seed, k, live, tags))

        if m["eta_status"] == "resolved":
            resolved.append(m["eta_f"])

    lo, hi = bounds(resolved, len(events) - len(resolved))
    result: dict = dict(tags=tags, chosen_ids=chosen_ids, measured_ids=measured_ids)
    result.update(features=features, cases=cases, rows=rows, measured=measured_count)
    result.update(unique=len(set(ones)), floor=lo, ceiling=hi)
    return result


def _seed_diagnostics(run, ds, seed, bid, test):
    """Join a seed archive to full-test scores and selected-event counts."""
    x, y, ids = test
    base = run / "results/official" / f"{ds}-{seed}"
    manifest = read(base / "manifest.json")

    completed = read(
        run / "binding/accepted-v1/attempts" / ds / str(seed) / "completed.json"
    )

    assert (
        completed["manifest_sha256"] == file_sha(base / "manifest.json")
        and manifest["binding_id"] == bid
    )

    def chk(rel):
        """Resolve a manifest-listed artifact only after checking its checksum."""
        path = base / rel
        assert file_sha(path) == manifest["files"][rel], rel
        return path

    probe = torch.load(chk("probe.pt"), weights_only=True, map_location="cpu")

    assert (
        list(probe["ids"]) == ids[:32]
        and torch.equal(probe["x"], x[:32])
        and torch.equal(probe["y"], y[:32])
    )

    first, last = manifest["window"]
    before = torch.load(
        chk(f"endpoints/{first}.pt"), weights_only=True, map_location="cpu"
    )

    after = torch.load(
        chk(f"endpoints/{last}.pt"), weights_only=True, map_location="cpu"
    )

    scores = {}
    for s, mdl in [("first", before), ("last", after)]:
        scores[s] = acc(mdl, x, y)
        scores[s]["accuracy_probe32"] = acc(mdl, x[:32], y[:32])["accuracy"]

    events = [
        json.loads(line)
        for line in chk("measurement/events.jsonl").read_bytes().splitlines()
    ]

    candidates = [
        json.loads(line)
        for line in chk("measurement/candidates.jsonl").read_bytes().splitlines()
    ]

    eligible = [c for c in candidates if c["geometry"]["status"] == "eligible"]
    eligible_ids = {r["segment"]["example"] for r in eligible}
    assert len(events) == 12

    selected = _selected_diagnostics(events, seed)
    report = dict(
        cohort=ds, seed=seed, window=manifest["window"], eligible=len(eligible)
    )
    report.update(selected=len(events), measured=selected["measured"])

    report["selected_unique_examples"] = selected["unique"]
    report["full_selected_median_completion_floor"] = selected["floor"]

    report["full_selected_median_completion_ceiling"] = selected["ceiling"]
    report["endpoint_tests"] = scores
    return report, selected, eligible_ids


def _dist(a):
    """Describe a nonempty scalar sample by its minimum, median and maximum."""
    return {"min": min(a), "median": med(a), "max": max(a)}


def _cohort_summary(test, reports, diagnostics, eligible_ids):
    """Separate original-example coverage, seed distributions and matrix uncertainty."""
    _, y, ids = test
    pfull = collections.Counter(y.tolist())
    p32 = collections.Counter(y[:32].tolist())

    chosen_ids, measured_ids = set(), set()
    features, cases = [], []

    tags: collections.Counter[str] = collections.Counter()

    for item in diagnostics:
        chosen_ids.update(item["chosen_ids"])
        measured_ids.update(item["measured_ids"])
        features.extend(item["features"])
        cases.extend(item["cases"])

        tags.update(item["tags"])

    summary: dict = dict(
        test_size=len(ids), fixed_test_class_counts=dict(sorted(p32.items()))
    )
    summary["full_test_class_counts"] = dict(sorted(pfull.items()))

    coverage = dict(
        eligible=len(eligible_ids), selected=len(chosen_ids), measured=len(measured_ids)
    )
    summary["unique_original_examples"] = coverage

    summary["per_seed_unique_selected"] = _dist(
        [s["selected_unique_examples"] for s in reports]
    )
    summary["eligible_per_seed"] = _dist([s["eligible"] for s in reports])
    summary["measured_per_seed"] = _dist([s["measured"] for s in reports])

    summary["t1_diagnostics_counts"] = dict(tags)

    first = [s["endpoint_tests"]["first"] for s in reports]
    last = [s["endpoint_tests"]["last"] for s in reports]
    summary["first_endpoint_accuracy_full_test"] = _dist([s["accuracy"] for s in first])
    summary["last_endpoint_accuracy_full_test"] = _dist([s["accuracy"] for s in last])

    summary["first_endpoint_accuracy_fixed32"] = _dist(
        [s["accuracy_probe32"] for s in first]
    )
    summary["first_endpoint_ce_full_test"] = _dist([s["ce"] for s in first])

    low = [s["full_selected_median_completion_floor"] for s in reports]
    high = [s["full_selected_median_completion_ceiling"] for s in reports]

    summary["full_selected_medians_definitely_above_thr"] = sum(lo > 0.1 for lo in low)
    summary["full_selected_medians_possibly_above_thr"] = sum(
        hi is None or hi > 0.1 for hi in high
    )

    summary["per_event_structure"] = {}
    for i, st in [(1, "measured"), (0, "unmeasured")]:
        kdist = _dist([k for flag, k, live in features if flag == i])
        ldist = _dist([live for flag, k, live in features if flag == i])
        summary["per_event_structure"][st] = {"k": kdist, "L": ldist}

    summary["by_class_selected_measured"] = {}
    for c in sorted(pfull):
        selected = sum(1 for _, cl, _ in cases if cl == c)
        measured = sum(flag for _, cl, flag in cases if cl == c)
        summary["by_class_selected_measured"][str(c)] = [selected, measured]

    return summary


def _cohort_diagnostics(run, ds, seeds, bid):
    """Aggregate seed reports while unioning original example IDs across runs."""
    test = full_test(run, ds)
    reports, diagnostics = [], []
    eligible_ids: set[int] = set()

    for seed in seeds:
        report, selected, eligible = _seed_diagnostics(run, ds, seed, bid, test)

        reports.append(report)
        diagnostics.append(selected)
        eligible_ids.update(eligible)

    summary = _cohort_summary(test, reports, diagnostics, eligible_ids)
    rows = [row for item in diagnostics for row in item["rows"]]
    return summary, reports, rows


def audit(run, dest):
    """Export descriptive endpoint, coverage and missing-value diagnostics by cohort."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    torch.set_num_threads(1)
    dest.mkdir(exist_ok=False, parents=True)
    binding = read(run / "binding/accepted-v1/binding.json")
    bid = binding["binding_id"]
    output = {}

    seed_rows = []
    for ds, seeds in binding["study"]["slots"].items():
        summary, reports, rows = _cohort_diagnostics(run, ds, seeds, bid)
        seed_rows.extend(reports)
        output[ds] = summary

        with (dest / f"{ds}-matrix-check.jsonl").open("x") as f:
            for row in rows:
                f.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")

    summary = {"binding": bid, "post_hoc": True, "cohorts": output}
    outputs = [("endpoint-and-missing.json", seed_rows), ("summary.json", summary)]

    for fn, obj in outputs:
        with (dest / fn).open("x") as f:
            json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")

    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
