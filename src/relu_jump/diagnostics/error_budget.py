"""Identify the active paths that dominate the roundoff estimate.

Divide the estimated rounding scale of one entry by its absolute tolerance.
Ratios up to one pass the check. Vary this tolerance on the same recorded events
to measure how many additional results would pass.
"""

import json
import os
import platform
import sys
from collections import Counter

# isort: split
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path

import torch

from relu_jump.archive import checkpoints
from relu_jump.archive.files import encode
from relu_jump.archive.files import file_sha as sha
from relu_jump.events import detection as events
from relu_jump.events import schema

# isort: split
from relu_jump.hessian import bridge, numeric

BID = "a2d563c47e9297ac9ddc7885bbf89f2b4bbf543e0928316064d39d709de25075"
VERIFIED = "282c967a98f102b242a89ffc0f13cf6edcbcbe271d5f67a0ba09d9a48525e96a"

OBS = {
    "digits": "5e9c0f8deaaf67f1d4887a9860d3e4a22c3d967dc520d013141b0cc12c65bc6d",
    "fashion_mnist": "9a483341bc4ab1050d806f19d6c1492f5dc0371fa4d7578c05cf45665c991143",
}

MSG = "backward contraction spacing exceeds absolute path budget"
MULT = (1, 2, 5, 10, 100)


def read(p):
    """Decode archived JSON metadata from its stored bytes."""
    return json.loads(p.read_bytes())


def jsonl(p):
    """Read an ordered journal of per-event JSON records."""
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def snapshot(branch, z, p, K):
    """Record the exact ratio used for admission before exporting rounded terms."""
    reason: str | None

    try:
        budget = branch.check(z, p, K)
    except numeric.NumericalUnresolved as exc:
        if exc.budget is None:
            raise

        budget = exc.budget
        reason = str(exc)
    else:
        reason = None

    if budget is None:
        empty: dict = dict(live=0, reason=None, dominant="empty", ratio=0.0, M=0.0)
        empty["pass"] = list(MULT)
        return empty, F(0)

    row = _budget_row(budget)
    ratio = budget.ratio
    row["pass"] = [m for m in MULT if ratio <= m]
    row["reason"] = reason
    return row, ratio


def _budget_row(budget: numeric.BackwardBudget) -> dict:
    """Decompose the maximum path mass before rounding exact ratios for export."""
    u, v = budget.u, budget.v
    p = budget.remainder
    c = budget.curvature if budget.curvature is not None else F(0)

    paths = budget.paths
    z = paths.zscale
    pa = paths.xmax * paths.amax

    sensitivity = {"PA": pa}
    if budget.curvature is not None:
        sensitivity["UV"] = u * v
    scale = max(sensitivity.values())
    runner = max(u, v, p + c)

    terms = dict(U=u, V=v, PC=p + c, ZS=z * scale)
    assert budget.mass == max(terms.values())

    fields = dict(X=paths.xmax, B=paths.hmax, Z=z, P=p, C=c, **terms)
    fields.update(PA=pa, UV=u * v, S=scale, M=budget.mass, gamma=budget.gamma)
    fields.update(Amax=paths.amax, Wmax=paths.wmax, ratio=budget.ratio)

    # Compare removing the entire sensitivity term with removing only its logit scale.
    factor = budget.gamma / numeric.ENTRY_LIMIT
    fields["non_ZS_ratio"] = factor * runner
    fields["no_Z_ratio"] = factor * max(runner, scale)
    fields["PC_ratio"] = factor * (p + c)
    fields["ZS_over_runner"] = z * scale / runner if runner else F(0)

    result: dict = {key: float(value) for key, value in fields.items()}
    result.update(live=len(budget.live), d=budget.length)
    result["dominant"] = "+".join(k for k, val in terms.items() if val == budget.mass)
    result["S_source"] = "+".join(k for k, val in sensitivity.items() if val == scale)
    return result


def _scales(z, p, curvature):
    """Describe logit, loss-gradient and curvature scales at a shared boundary point."""
    values = dict(zmax=float(z.abs().max()), zspan=float(z.max() - z.min()))
    values["zmean"] = float(z.mean())
    values.update(pmax=float(p.abs().max()), Kmax=float(curvature.abs().max()))
    return values


def spectrum_filter(record, x, lo, hi, target, saved_z):
    """Evaluate branch budgets at zero offsets without parameter Hessians.

    After an active-branch refusal, the remaining ratios describe what the
    other checks would have returned at that same point.
    """
    local, _ = bridge.prepare_point(x, lo[:3], hi[:3], record)
    j = record.event_id.neuron
    du, dv = torch.zeros_like(lo[0]), torch.zeros_like(lo[1])
    info, ratios = {}, {}

    def loss(z):
        """Evaluate the fixed-label CE loss for branch-budget differentiation."""
        return torch.nn.functional.cross_entropy(z.unsqueeze(0), target)

    for name in ("active", "inactive"):
        forward, branch = bridge.branch_graph(x, local, j, name == "active")
        assert bool(branch.active[j]) == (name == "active")
        z = forward(du, dv)
        assert torch.isfinite(z).all() and torch.equal(z, local.logits)

        if saved_z is not None:
            assert z.tolist() == saved_z
        curvature = torch.autograd.functional.hessian(loss, z.detach())
        p = torch.autograd.functional.jacobian(loss, z.detach())
        info[name], ratios[name] = snapshot(branch, z, p, curvature)

        if name == "active":
            fg = torch.func.grad(loss)
            pred, ratios["predictor"] = snapshot(
                branch, z, fg(z), torch.func.jacrev(fg)(z)
            )

            info["predictor"] = {k: pred[k] for k in ("ratio", "pass", "reason")}
            info["scales"] = _scales(z, p, curvature)

    assert ratios["active"] >= ratios["inactive"]
    order = ("active", "inactive", "predictor")
    info["first_failure"] = next((s for s in order if info[s]["reason"]), None)
    info["pass"] = [m for m in MULT if max(ratios.values()) <= m]
    return info


def init():
    """Limit worker threads and require deterministic tensor operations."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def _manifest(root, name, seed, expected):
    """Verify completion, identity, manifest contents and expected output location."""
    path = root / "results/official" / f"{name}-{seed}"
    ident = {"cohort": name, "seed": seed, "binding_id": BID}
    bound = root / "binding/accepted-v1"
    slot = bound / "attempts" / name / str(seed)

    manifest = path / "manifest.json"
    m = read(manifest)
    comp = read(slot / "completed.json")
    assert all(m[k] == comp[k] == v for k, v in ident.items())
    assert expected == sha(manifest) == comp["manifest_sha256"]

    assert (bound / comp["output"]).resolve() == path
    assert not (slot / "failure.json").exists()
    assert m["files"] == checkpoints.index(path, "manifest.json")
    return path, ident, m


def _panel(path, ident, manifest, scope):
    """Validate the probe rows against the scope, runtime and manifest provenance."""
    prov = scope["provenance"]
    assert prov == manifest["provenance"] and prov["namespace"] == BID
    assert prov["python_version"] == platform.python_version()
    assert prov["torch_version"] == torch.__version__

    points = checkpoints.load(path / manifest["outputs"]["probe"])
    assert points["identity"] == ident
    pos = {i: j for j, i in enumerate(points["ids"])}
    assert list(pos) == [t["example"] for t in scope["probe"]] and len(pos) == 32

    for sample in scope["probe"]:
        i = pos[sample["example"]]
        assert schema.arrays_sha(points["x"][i]) == sample["x_sha256"]
        assert points["y"][i].item() == sample["label"]
    return points, pos


def _steps(scope, manifest):
    """Match each of the 65 endpoint steps to its recorded checkpoint digest."""
    steps = {s["step"]: s for s in scope["states"]}
    paths = manifest["outputs"]["endpoints"]
    assert len(steps) == len(paths) == 65

    for i, step in steps.items():
        assert manifest["files"][paths[str(i)]] == step["checkpoint_sha256"]
    return steps


def _record(segment, data, scope, steps, x, lo, hi):
    """Rescan endpoint geometry and require byte-equivalent event-record encoding."""
    prov = data["provenance"]
    before, after = steps[segment.step_before], steps[segment.step_after]

    assert prov["snapshot_before_sha256"] == before["checkpoint_sha256"]
    assert prov["snapshot_after_sha256"] == after["checkpoint_sha256"]
    assert all(prov[k] == v for k, v in scope["provenance"].items() if k != "namespace")

    search = schema.SearchTolerances(**data["search"])
    scan = events.scan_segment(x, *lo[:2], *hi[:2], tolerances=search)
    measurement = schema.MeasurementTolerances(**data["measurement"])
    origin = schema.Provenance(**prov)

    record = scan.to_record(
        segment, provenance=origin, phase=data["phase"], measurement=measurement
    )
    assert encode(record.to_dict()) == encode(data)
    return record


def _decision(audit, row, ref, record):
    """Reconcile the original admission outcome with the unmodified budget cutoff."""
    passed = 1 in audit["pass"]
    assert (row["blocks"] is not None) == ref["measured"] == passed
    assert row["reason"] == ref["reason"] == (None if passed else MSG)

    result = ("measured", "complete") if passed else ("unresolved", "measure_event")
    assert (row["status"], row["stage"]) == result
    assert row["metrics"]["k"] == sum(record.branches.u_mask)
    return passed


def _event(record, row, ref, x, target, lo, hi):
    """Attach the cause of the numerical failure to the selected event."""
    assert row["label"] == target.item() and row["loss"] == "cross_entropy"
    saved = row["diagnostics"]
    if saved:
        assert saved["head_arrays_sha256"] == schema.arrays_sha(lo[2], hi[2])

    logits = None if saved is None else saved["common_logits"]
    audit = spectrum_filter(record, x, lo, hi, target, logits)
    passed = _decision(audit, row, ref, record)
    segment = record.event_id.segment
    widths = [lo[0].shape[1] - 1, lo[0].shape[0], lo[1].shape[0], lo[2].shape[0]]

    entry = dict(dataset=segment.dataset, seed=segment.seed, rank=row["selection_rank"])
    entry.update(key=row["event_key"], k=row["metrics"]["k"], widths=widths)
    entry.update(step=segment.step_before, example=segment.example)
    entry.update(j=record.event_id.neuron, direction=record.direction)
    return dict(**entry, official_pass=passed, official_reason=row["reason"], **audit)


def seed_work(arg):
    """Rebuild one seed's records and reproduce all twelve budget decisions."""
    root, name, seed, expected, official = arg
    path, ident, manifest = _manifest(root, name, seed, expected)
    outputs = manifest["outputs"]
    scope = read(path / outputs["scope"])

    scope_sha = manifest["files"][outputs["scope"]]
    points, pos = _panel(path, ident, manifest, scope)
    steps = _steps(scope, manifest)
    states = {}

    def get(i):
        """Cache an endpoint after its identity and array digest match the scope."""
        if i not in states:
            ck = checkpoints.load(path / outputs["endpoints"][str(i)])
            assert ck["step"] == i and ck["identity"] == ident

            states[i] = tuple(ck[k] for k in ("U", "V", "A"))
            assert schema.arrays_sha(*states[i]) == steps[i]["uv_head_sha256"]
        return states[i]

    rows = jsonl(path / outputs["events"])
    assert len(rows) == len(official) == 12
    result = []

    for rank, (row, ref) in enumerate(zip(rows, official, strict=True), 1):
        data = row["record"]
        assert row["event_key"] == ref["key"] == data["event_key"]
        assert rank == ref["rank"] == row["selection_rank"]
        assert row["scope_sha256"] == scope_sha

        segment = schema.SegmentID(**data["event_id"]["segment"])
        assert (segment.dataset, segment.seed, segment.split) == (name, seed, "test")
        lo, hi = get(segment.step_before), get(segment.step_after)

        i = pos[segment.example]
        x = points["x"][i]
        record = _record(segment, data, scope, steps, x, lo, hi)
        target = points["y"][i : i + 1]
        result.append(_event(record, row, ref, x, target, lo, hi))

    summary = dict(seed=seed, dataset=name, seed_manifest_sha256=expected)
    summary["file_count"] = len(manifest["files"]) + 1
    summary["checked_endpoint_files"] = len(steps)
    summary.update(checked_endpoint_tensor_pairs=len(states), selected_keys=len(rows))
    return result, summary


def _inputs(root):
    """Verify bound source artifacts and return the fixed diagnostic slots."""
    from relu_jump.archive import integrity

    source = Path(integrity.__file__).resolve().parents[3]
    integrity.verify_sources(source)

    bound = root / "binding/accepted-v1/binding.json"
    assert (
        sha(bound) == "6f519bd39a24bb3bed5c4329a4790d92230b060b8766b53778950bbd14ab8c81"
    )

    bind = read(bound)
    assert bind["binding_id"] == BID

    for key, expected in bind["study"]["executable"].items():
        assert sha(root / "source" / key) == expected

    audit = root / "build/verified-c5"
    assert sha(audit / "verified.json") == VERIFIED
    verified = read(audit / "verified.json")
    assert verified["binding"] == BID
    return bind["study"]["slots"], audit, verified


def _jobs(root, slots, audit, verified):
    """Group all verified observations by seed for parallel evaluation."""
    for name, digest in OBS.items():
        file = audit / f"{name}-observations.jsonl"
        assert sha(file) == digest
        rows = jsonl(file)

        for seed in slots[name]:
            expected = verified["seed_manifests"][f"{name}-{seed}"]
            selected = [r for r in rows if r["seed"] == seed]
            yield root, name, seed, expected, selected


def _export(out, results, verified):
    """Export the fixed 240-event budget decomposition with its input provenance."""
    rows = [r for group, _ in results for r in group]
    assert len(rows) == len({r["key"] for r in rows}) == 240
    admissions = Counter(r["dataset"] for r in rows if r["official_pass"])
    assert admissions == {"digits": 38, "fashion_mnist": 7}

    assert Counter(r["first_failure"] for r in rows) == {None: 45, "active": 195}
    assert sum(p["file_count"] for _, p in results) == verified["verified_files"]
    out.mkdir(mode=0o700)
    (out / "events.jsonl").write_bytes(b"".join(encode(r) for r in rows))

    meta: dict = dict(project="post hoc; filter only", binding=BID)
    meta["verified_sha256"] = VERIFIED
    meta.update(diagnostic_sha256=sha(Path(__file__)), export_sha256=OBS)
    meta.update(events_sha256=sha(out / "events.jsonl"), seeds=[p for _, p in results])
    (out / "provenance.json").write_bytes(encode(meta))

    print(
        f"Reproduced admission decisions for {len(rows)} events in {len(results)} runs."
    )


def main():
    """Run the post-hoc budget audit in isolated deterministic CPU workers."""
    if not __debug__:
        raise ValueError("assertions required")
    root, out = (Path(arg).resolve() for arg in sys.argv[1:])
    assert not out.is_relative_to(root) and not out.exists()

    threads = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    assert sys.dont_write_bytecode and all(os.environ[k] == "1" for k in threads)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    slots, audit, verified = _inputs(root)
    args = list(_jobs(root, slots, audit, verified))
    assert len(args) == 20
    with ProcessPoolExecutor(max_workers=3, initializer=init) as pool:
        results = list(pool.map(seed_work, args))

    _export(out, results, verified)


if __name__ == "__main__":
    main()
