"""Compare full mixed Hessians with an orthogonal reduction of the first layer.

For a fixed example each first-layer row acts along the augmented input. Lifting
the reduced blocks preserves their Frobenius norms and nonzero singular values. A
separate calculation measures cancellation in FP64.
"""

import argparse
import csv
import json
from pathlib import Path

# isort: split
import dataclasses
from collections import Counter
from fractions import Fraction
from statistics import median
from time import perf_counter

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from relu_jump.archive.identity import encode
from relu_jump.archive.storage import file_sha, verify_blocks
from relu_jump.events.algebraic import coefficient, compare, root_value
from relu_jump.events.detection import scan_segment

# isort: split
from relu_jump.events import schema
from relu_jump.events.schema import arrays_sha

# isort: split
from relu_jump.archive.integrity import Study
from relu_jump.hessian import bridge, geometry
from relu_jump.hessian.numeric import affine_value
from relu_jump.hessian.reference import parameter_cross_hessian

LABEL = "диагностика post hoc"
FROZEN_SHA = "6575e8412dcae3a9713362c038b91ee99526281eb5e1aafad340e6cc8fd86e2f"
SIDES = ("h_active", "h_inactive", "g_active", "g_inactive")
NAMES = (*SIDES, "delta_h", "delta_g", "residual")


def read(p):
    """Decode JSON metadata for the fixed projected-AD replay."""
    return json.loads(p.read_bytes())


def lines(p):
    """Read the event journal in its stored order."""
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def dump(p, data):
    """Create a new JSON result file and reject nonfinite values."""
    with p.open("x") as f:
        json.dump(
            data, f, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False
        )

        f.write("\n")


def write_lines(p, rows):
    """Write finite records in order to a new JSON-lines file."""
    with p.open("x") as f:
        for row in rows:
            text = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)

            f.write(text + "\n")


def load(p):
    """Load weights-only tensor data on CPU from an already verified artifact."""
    return torch.load(p, map_location="cpu", weights_only=True)


@dataclasses.dataclass
class Point:
    """Store common-root coefficients and masks for physical mixed differentiation."""

    x: Tensor
    h: Tensor

    w: Tensor
    a: Tensor
    z: Tensor

    d: Tensor
    mask_base: Tensor
    j: int
    target: Tensor

    def basis(self):
        """Return the unit augmented input and the first-layer offset scale."""
        aug = torch.cat((self.x, self.x.new_ones(1)))
        scale = torch.linalg.vector_norm(aug)
        return aug / scale, scale


def at_event(x, left, right, rec, label):
    """Round physical coefficients only after exact evaluation in Q(t*).

    Exact gate signs select the two smooth branches at one shared root; a
    forward pass at the rounded root can lose both the zero gate and its masks.
    """

    t = root_value(rec.exact_time)
    u, v, a = (geometry.at(left[k], right[k], t) for k in ("U", "V", "A"))

    first = geometry.affine(u, [Fraction(s) for s in x.tolist()])
    h = geometry.relu(first)
    second = geometry.affine(v, h)
    logits = geometry.affine(a, geometry.relu(second))

    s1 = [compare(s, Fraction(0)) for s in first]
    s2 = [compare(s, Fraction(0)) for s in second]
    j = rec.event_id.neuron

    assert 0 not in s1 and tuple(s > 0 for s in s1) == rec.branches.u_mask

    assert s2[j] == 0 and s2.count(0) == 1

    assert all(
        (s > 0) == rec.branches.left_v[i] == rec.branches.right_v[i]
        for i, s in enumerate(s2)
        if i != j
    )

    f = x.new_tensor([coefficient(s, "U preactivation") for s in first])
    s = x.new_tensor([coefficient(q, "V preactivation") for q in second])

    h = f.relu()
    w = bridge._weights(v, "V weights", x)
    head = bridge._weights(a, "head weights", x)

    z = x.new_tensor([coefficient(q, "common logits") for q in logits])
    d, mask = f > 0, s > 0
    target = torch.tensor([label], dtype=torch.long)
    return Point(x, h, w, head, z, d, mask, j, target)


def operators(p, mode="projected_transposed"):
    """Differentiate both physical branches and subtract active minus inactive.

    Projected modes use one offset xi per first-layer row, scaled by ||xbar||.
    Full mode retains all bias-last coordinates for a matched timing control.
    Each Hessian and Gauss--Newton block is obtained by AD of the branch graph.
    """

    assert mode in ("full_columns", "projected_columns", "projected_transposed")
    compressed = mode != "full_columns"
    _, scale = p.basis()

    u = p.x.new_zeros((p.h.numel(), 1 if compressed else p.x.numel() + 1))
    v = p.x.new_zeros((p.w.size(0), p.h.numel() + 1))

    def loss(z):
        """Evaluate fixed-label CE on the common branch logits."""
        return cross_entropy(z.unsqueeze(0), p.target)

    def side(on):
        """Differentiate one forced switch branch in the requested coordinate mode."""
        mask_v = p.mask_base.clone()
        mask_v[p.j] = on

        def logits(du, dv):
            """Retain bilinear U,V terms in full or projected coordinates."""
            # Along P xi the first-layer preactivation has increment ||xbar|| xi.
            dh = p.d * (du[:, 0] * scale if compressed else affine_value(du, p.x))
            ds = p.w @ dh + affine_value(dv, p.h) + dv[:, :-1] @ dh
            return p.z + p.a @ (mask_v * ds)

        z = logits(u, v)
        assert torch.equal(z, p.z)

        if mode == "projected_transposed":
            h = parameter_cross_hessian(lambda dv, xi: loss(logits(xi, dv)), v, u)
            h = h.T.contiguous()
        else:
            h = parameter_cross_hessian(lambda du, dv: loss(logits(du, dv)), u, v)

        k = torch.autograd.functional.hessian(loss, z.detach())

        ju, jv = torch.func.jacrev(logits, argnums=(0, 1))(u, v)
        g = ju.reshape(z.numel(), -1).T @ k @ jv.reshape(z.numel(), -1)
        return h.detach(), g.detach()

    hp, gp = side(True)
    hm, gm = side(False)
    dh, dg = hp - hm, gp - gm
    blocks = dict(zip(NAMES, (hp, hm, gp, gm, dh, dg, dh - dg), strict=True))

    assert all(
        t.dtype == torch.float64 and t.device.type == "cpu" and torch.isfinite(t).all()
        for t in blocks.values()
    )

    return blocks


def fro(a):
    """Return the Euclidean vectorization norm, equal to the matrix Frobenius norm."""
    return torch.linalg.vector_norm(a).item()


def peak(a):
    """Return the largest absolute tensor entry as a scalar."""
    return a.abs().max().item()


def signed_entry(a):
    """Locate a largest-magnitude matrix entry while retaining its sign and indices."""
    i, j = divmod(int(a.abs().argmax()), a.size(1))
    return {"i": i, "j": j, "value": a[i, j].item()}


def lift(a, basis):
    """Restore bias-last U axes with an isometry, preserving norm and spectrum."""

    return (a[:, None, :] * basis[None, :, None]).flatten(0, 1)


def genuine_comparison(compact, base, row, point):
    """Compare lifted blocks, norms and unthresholded spectra with the archive."""
    b = row["blocks"]
    verify_blocks(base / "measurement", row["event_key"], b)
    full = load(base / "measurement" / b["path"])

    assert torch.equal(full["h_active"] - full["h_inactive"], full["delta_h"])
    assert torch.equal(full["g_active"] - full["g_inactive"], full["delta_g"])
    assert torch.equal(full["delta_h"] - full["delta_g"], full["residual"])

    basis, _ = point.basis()

    comp = {}

    for field in NAMES:
        a = compact[field]
        af = lift(a, basis)
        orig = full[field]

        assert orig.shape == af.shape

        diff = af - orig

        ns, nf, nl = fro(a), fro(orig), fro(af)
        # Pad the reduced spectrum with zeros to compare the full rectangular
        # blocks.

        sp = torch.linalg.svdvals(a)
        sf = torch.linalg.svdvals(orig)
        sl = torch.linalg.svdvals(af)
        padded = torch.cat((sp, sp.new_zeros(sf.numel() - sp.numel())))

        comp[field] = dict(
            max_abs_element_error=peak(diff), signed_error_f=fro(diff), archive_f=nf
        )

        comp[field].update(compact_f=ns, lifted_f=nl, lifted_f_abs_error=abs(nl - nf))

        comp[field].update(
            compact_f_abs_error=abs(ns - nf),
            full_vs_compact_svd_linf=peak(sf - padded),
            full_vs_lifted_svd_linf=peak(sf - sl),
        )

        comp[field].update(full_svd_tail_max=peak(sf[sp.numel() :]))

    return comp


def cancellation_control():
    """Expose cancellation in FP64 against exact binary-CE branch polynomials.

    At x=0 the projected coordinate is the U bias. Equal logits give p=1/2
    and curvature 1/4; permuting cancelling V paths changes only rounding.
    """
    cases: list[dict] = []

    def tensor(a):
        """Construct binary64 arrays for the exact-polynomial cancellation control."""
        return torch.tensor(a, dtype=torch.float64)

    for n in (32, 2**58):
        for order in ((0, 1, 2), (1, 2, 0)):
            w = [8, n, -n]
            j = order.index(0)

            x, hidden = tensor([0]), tensor([1])
            weights = tensor([[w[i]] for i in order])
            head = tensor([[1, 1, 1], [0, 0, 0]])

            z, d = tensor([0, 0]), tensor([1]) > 0
            mask = tensor([i != 0 for i in order]) > 0
            target = torch.tensor([1])
            p = Point(x, hidden, weights, head, z, d, mask, j, target)

            want = {}

            for name, on in [("active", True), ("inactive", False)]:
                active = [i != 0 or on for i in order]
                du = sum(w[i] * m for i, m in zip(order, active, strict=True))
                g = tensor([[du * 0.25 * m for m in active for _ in range(2)]])

                h = g.clone()
                h[0, ::2] += tensor([0.5 * m for m in active])

                want[f"h_{name}"], want[f"g_{name}"] = h, g

            dh = want["h_active"] - want["h_inactive"]
            dg = want["g_active"] - want["g_inactive"]
            want.update(delta_h=dh, delta_g=dg, residual=dh - dg)

            measured = operators(p)
            exact = fro(want["residual"]) / fro(want["delta_h"])
            assert abs(exact - 105**-0.5) < 1e-15

            actual = fro(measured["residual"]) / fro(measured["delta_h"])

            entry = dict(label=LABEL, N=n, order=order)

            entry.update(
                eta_exact=exact,
                eta_projected=actual,
                exact_active_G=want["g_active"].tolist(),
            )

            entry.update(
                projected_active_G=measured["g_active"].tolist(),
                signed_error_f={k: fro(measured[k] - want[k]) for k in NAMES},
            )

            cases.append(entry)

    assert all(max(r["signed_error_f"].values()) < 1e-12 for r in cases if r["N"] == 32)

    assert any(
        abs(r["eta_projected"] - r["eta_exact"]) > 0.01 for r in cases if r["N"] > 32
    )

    return cases


def benchmark(point, event_key):
    """Time warmed branch differentiation modes in seconds at identical coefficients."""
    modes = ("full_columns", "projected_columns", "projected_transposed")
    # Rotate warmed modes at fixed coefficients to compare differentiation cost.
    # Geometry, admission, spectral comparisons and I/O lie outside timed regions.

    ops = {mode: operators(point, mode) for mode in modes}

    basis = point.basis()[0]

    err = {}
    for mode in modes[1:]:
        diffs = (lift(ops[mode][k], basis) - ops["full_columns"][k] for k in NAMES)
        err[mode] = max(peak(diff) for diff in diffs)

    samples: dict[str, list[float]] = {mode: [] for mode in modes}

    for i in range(6):
        order = modes[i % 3 :] + modes[: i % 3]

        for mode in order:
            start = perf_counter()
            op = operators(point, mode)
            elapsed = perf_counter() - start

            samples[mode].append(elapsed)
            del op

    result = dict(label=LABEL, event_key=event_key, unit="seconds")

    result.update(
        threads=torch.get_num_threads(),
        scope="Both branches and H/G jumps: one warmup and six timed runs per mode",
        samples=samples,
    )

    result.update(median={k: median(v) for k, v in samples.items()})
    result["max_element_error_vs_full_columns"] = err

    result["coefficient_bytes_per_block"] = {
        mode: ops[mode]["h_active"].numel() * 8 for mode in modes
    }

    return result


def cached_endpoint(step, endpoints, base, m, scope_states, ident):
    """Cache an endpoint after matching its identity, checkpoint and array digests."""
    if step not in endpoints:
        rel = m["outputs"]["endpoints"][str(step)]
        s = load(base / rel)

        assert s["identity"] == ident and s["step"] == step
        assert scope_states[step]["checkpoint_sha256"] == m["files"][rel]

        assert (
            arrays_sha(s["U"], s["V"], s["A"]) == scope_states[step]["uv_head_sha256"]
        )

        endpoints[step] = s

    return endpoints[step]


@dataclasses.dataclass
class _Seed:
    """Bundle one authenticated seed, its frozen strata and a lazy endpoint cache."""

    base: Path
    manifest: dict
    manifest_sha: str

    scope: dict
    states: dict
    probe: dict

    rows: list
    selected: list
    identity: dict

    endpoints: dict = dataclasses.field(default_factory=dict)

    def endpoint(self, step):
        """Recover an authenticated endpoint through the seed-local cache."""
        archive = self.base, self.manifest, self.states
        return cached_endpoint(step, self.endpoints, *archive, self.identity)


@dataclasses.dataclass
class _Results:
    """Accumulate replay events, archive comparisons and per-seed audit records."""

    events: list = dataclasses.field(default_factory=list)
    audit: list = dataclasses.field(default_factory=list)

    comparisons: list = dataclasses.field(default_factory=list)
    summaries: list = dataclasses.field(default_factory=list)


def _verify_run(root, frozen):
    """Match bound sources and seed-manifest membership to the frozen selection."""
    stage = root / "binding/accepted-v1"
    binding = read(stage / "binding.json")
    study = Study({}, binding["study"])

    assert binding["binding_id"] == study.binding_id == frozen["binding"]
    from relu_jump.archive import integrity

    source = Path(integrity.__file__).resolve().parents[3]
    integrity.verify_sources(source)

    for name, expected in {**study.body["executable"], **study.body["science"]}.items():
        assert file_sha(root / "source" / name) == expected

    assert set(frozen["seed_manifests"]) == {
        f"{ds}-{n}" for ds, seeds in study.body["slots"].items() for n in seeds
    }

    selected = frozen["events"]
    assert len({e["event_key"] for e in selected}) == len(selected)

    return study


def _seed_inputs(root, study, frozen, slot):
    """Authenticate a seed and reproduce its frozen measured/rejected strata."""
    ds, seed = slot
    stage = root / "binding/accepted-v1"

    selected = frozen["events"]

    name = f"{ds}-{seed}"
    base = root / "results/official" / name
    m = read(base / "manifest.json")

    msha = file_sha(base / "manifest.json")
    complete = read(stage / "attempts" / ds / str(seed) / "completed.json")
    assert msha == complete["manifest_sha256"] == frozen["seed_manifests"][name]

    ident = dict(binding_id=study.binding_id, cohort=ds, seed=seed)
    assert all(m[k] == complete[k] == v for k, v in ident.items())
    assert m["provenance"] == study.provenance(ds)

    assert (
        complete["counts"]
        == m["counts"]
        == dict(candidate_rows=2048, saved_states=65, selected_rows=12)
    )

    for rel, h in m["files"].items():
        path = base / rel

        assert (
            not path.is_symlink()
            and path.resolve().is_relative_to(base.resolve())
            and file_sha(path) == h
        )

    scope_rel = m["outputs"]["scope"]
    scope = read(base / scope_rel)
    assert scope["provenance"] == study.provenance(ds)

    scope_states = {s["step"]: s for s in scope["states"]}

    probe = load(base / m["outputs"]["probe"])
    assert probe["identity"] == ident

    all_rows = lines(base / m["outputs"]["events"])
    law = lines(base / m["outputs"]["law"])

    frozen_seed = [e for e in selected if (e["cohort"], e["seed"]) == (ds, seed)]

    counts: Counter[str] = Counter()

    select = []

    for i, r in enumerate(law, 1):
        assert r["selection_rank"] == i

        group = "measured" if r["reference_admitted"] else "rejected"
        counts[group] += 1
        if counts[group] <= 2:
            entry = dict(cohort=ds, seed=seed, group=group)

            entry.update(event_key=r["event_key"], selection_rank=i)

            select.append(entry)

    assert select == frozen_seed

    return _Seed(base, m, msha, scope, scope_states, probe, all_rows, select, ident)


def _rebuild_event(source, pick):
    """Rescan an archived event and recover its exact-root physical coefficients."""
    ds, seed = source.identity["cohort"], source.identity["seed"]

    key = pick["event_key"]
    row = source.rows[pick["selection_rank"] - 1]
    rec = row["record"]

    assert (
        row["event_key"] == rec["event_key"] == key
        and row["selection_rank"] == pick["selection_rank"]
    )

    assert (
        row["scope_sha256"]
        == source.manifest["files"][source.manifest["outputs"]["scope"]]
        and row["loss"] == "cross_entropy"
    )

    assert (row["blocks"] is not None) == (pick["group"] == "measured")

    seg = schema.SegmentID(**rec["event_id"]["segment"])
    i = list(source.probe["ids"]).index(seg.example)

    assert seg.seed == seed and seg.dataset == ds and seg.split == "test"

    x = source.probe["x"][i]
    label = int(source.probe["y"][i])

    assert x.dtype == torch.float64

    assert source.scope["probe"][i] == dict(
        example=seg.example, label=label, x_sha256=arrays_sha(x)
    )

    assert row["label"] == label

    left, right = (source.endpoint(step) for step in (seg.step_before, seg.step_after))
    args = (x, left["U"], left["V"], right["U"], right["V"])

    scan = scan_segment(
        *args, tolerances=schema.SearchTolerances(**source.scope["search"])
    )

    prov = schema.Provenance(
        **{k: v for k, v in source.manifest["provenance"].items() if k != "namespace"},
        snapshot_before_sha256=source.states[seg.step_before]["checkpoint_sha256"],
        snapshot_after_sha256=source.states[seg.step_after]["checkpoint_sha256"],
    )

    tolerance = schema.MeasurementTolerances(**source.scope["measurement"])
    fresh = scan.to_record(seg, provenance=prov, phase="confirm", measurement=tolerance)
    fresh.verify_arrays(*args)

    assert encode(fresh.to_dict()) == encode(rec)

    point = at_event(x, left, right, fresh, label)
    return row, fresh, point


def _event_result(out, pick, row, fresh, point, compact):
    """Save projected blocks and the ratio of denominator to cutoff."""
    key, rec = pick["event_key"], row["record"]
    basis, scale = point.basis()
    assert abs(fro(basis) - 1) < 1e-14

    e, dh = compact["residual"], compact["delta_h"]
    n, d = fro(e), fro(dh)
    assert d > 0

    eta = n / d

    tol = fresh.measurement

    cut = tol.denominator_atol + tol.denominator_rtol * max(
        fro(compact["h_active"]), fro(compact["h_inactive"])
    )

    dest = out / "blocks" / f"{key}.pt"

    with dest.open("xb") as f:
        torch.save(compact, f)

    event = dict(label=LABEL, **pick, event_id=rec["event_id"])

    event.update(
        orientation=fresh.orientation,
        exact_time=rec["exact_time"],
        direction=fresh.direction,
    )

    event.update(
        compact_shape=list(e.shape),
        archive_group_reason=row["reason"],
        block_file_sha256=file_sha(dest),
    )

    event.update(xbar_norm=scale.item(), residual_f=n, delta_h_f=d)

    event.update(
        eta=eta,
        residual_peak_entry=signed_entry(e),
        delta_h_peak_entry=signed_entry(dh),
    )

    event.update(denominator_cutoff=cut, denominator_over_cutoff=d / cut)

    return event


def _process_seed(out, source, records):
    """Replay each selected event and compare with its full block when available."""
    for pick in source.selected:
        row, fresh, point = _rebuild_event(source, pick)

        if pick["group"] == "measured":
            seg = fresh.event_id.segment
            left, right = (
                source.endpoints[s] for s in (seg.step_before, seg.step_after)
            )

            assert row["diagnostics"]["head_arrays_sha256"] == arrays_sha(
                left["A"], right["A"]
            )

            assert row["diagnostics"]["common_logits"] == point.z.tolist()

        compact = operators(point)
        event = _event_result(out, pick, row, fresh, point, compact)
        if pick["group"] == "measured":
            comparison = genuine_comparison(compact, source.base, row, point)

            orig_eta = row["metrics"]["eta_f"]
            assert orig_eta is not None
            event["archived_eta"] = orig_eta
            event["eta_abs_diff"] = abs(event["eta"] - orig_eta)

            comparison_row = dict(label=LABEL, **pick)

            comparison_row.update(
                archive_file_sha256=row["blocks"]["file_sha256"],
                archive_content_sha256=row["blocks"]["content_sha256"],
                fields=comparison,
            )

            records.comparisons.append(comparison_row)
            if len(records.comparisons) == 1:
                dump(out / "benchmark.json", benchmark(point, pick["event_key"]))

        records.events.append(event)

    ds, seed = source.identity["cohort"], source.identity["seed"]
    entry = dict(label=LABEL, cohort=ds, seed=seed)

    entry.update(
        manifest_sha256=source.manifest_sha,
        files_hash_checked=len(source.manifest["files"]),
        hashed_endpoints=len(source.states),
    )

    entry.update(
        endpoints_reopened_and_arrays_checked=len(source.endpoints),
        selected_count=len(source.selected),
    )

    records.audit.append(entry)

    entry = dict(label=LABEL, cohort=ds, seed=seed)

    strata = {}

    for group in ("measured", "rejected"):
        selected = (
            r for r in records.events if r["seed"] == seed and r["group"] == group
        )
        strata[group] = [dict(rank=r["selection_rank"], eta=r["eta"]) for r in selected]

    entry["strata"] = strata

    records.summaries.append(entry)
    print(
        f"{ds}-{seed}: {len(source.selected)} exact-root projected AD events complete",
        flush=True,
    )


def _write_results(out, study, frozen, records):
    """Export ordered projected results with source and selection provenance."""
    results, comparisons = records.events, records.comparisons
    selected, audit_rows, summaries = frozen["events"], records.audit, records.summaries

    assert [r["event_key"] for r in results] == [r["event_key"] for r in selected]
    write_lines(out / "events.jsonl", results)
    write_lines(out / "archive-comparison.jsonl", comparisons)
    write_lines(out / "seed-summary.jsonl", summaries)

    columns: tuple[str, ...] = ("label", "cohort", "seed")
    columns += ("selection_rank", "group", "event_key")
    columns += ("residual_f", "delta_h_f", "eta", "denominator_over_cutoff")

    with (out / "projected-eta.csv").open("x", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    audit = dict(
        label=LABEL, binding=study.binding_id, science_id=study.body["science_id"]
    )

    audit.update(code_sha256=file_sha(Path(__file__)), selection_sha256=FROZEN_SHA)
    audit.update(torch_version=torch.__version__, seeds=audit_rows)
    dump(out / "input-audit.json", audit)


def _cohort_summary(ds, seed_count, records):
    """Summarize eta for rejected events and the largest errors on stored blocks."""
    results, comparisons = records.events, records.comparisons
    part = [r for r in results if r["cohort"] == ds]

    cc = [c for c in comparisons if c["cohort"] == ds]

    fields: tuple[str, ...] = (
        "max_abs_element_error",
        "signed_error_f",
        "lifted_f_abs_error",
    )

    fields += ("compact_f_abs_error", "full_vs_compact_svd_linf")
    fields += ("full_vs_lifted_svd_linf", "full_svd_tail_max")

    stats = {
        k: max(c["fields"][field][k] for c in cc for field in NAMES) for k in fields
    }

    rejected = [r["eta"] for r in part if r["group"] == "rejected"]

    result = dict(n_seeds=seed_count, n_events=len(part), n_genuine_archives=len(cc))

    result.update(
        n_rejected=len(rejected),
        rejected_eta_range=[min(rejected), max(rejected)],
        min_denominator_over_cutoff=min((r["denominator_over_cutoff"] for r in part)),
    )

    result["max_eta_diff_vs_archive"] = max(
        r["eta_abs_diff"] for r in part if "eta_abs_diff" in r
    )
    result["maxima_over_archives_and_seven_matrices"] = stats

    return result


def replay(root, out, frozen):
    """Repeat the projection for the measured and unresolved event groups.

    Recover each exact root before differentiation. For the measured group,
    compare the lifted results with the archived full blocks.
    """
    study = _verify_run(root, frozen)

    records = _Results()

    for ds, seeds in study.body["slots"].items():
        for seed in seeds:
            source = _seed_inputs(root, study, frozen, (ds, seed))
            _process_seed(out, source, records)
    _write_results(out, study, frozen, records)

    overview = {}

    for ds in study.body["slots"]:
        overview[ds] = _cohort_summary(ds, len(study.body["slots"][ds]), records)

    result = dict(label=LABEL, cohorts=overview)
    result["interpretation"] = "FP64 discrepancies for the selected diagnostic events"

    dump(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)

    opt = parser.parse_args()
    if not __debug__ or opt.out.resolve().is_relative_to(opt.run.resolve()):
        raise ValueError("Use a separate output directory without -O")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    selection = Path(__file__).resolve().parents[3] / "data/evidence/projection.json"
    assert file_sha(selection) == FROZEN_SHA

    opt.out.mkdir(exist_ok=False)
    (opt.out / "blocks").mkdir()

    dump(opt.out / "negative-control.json", cancellation_control())
    replay(opt.run.resolve(), opt.out, read(selection))
