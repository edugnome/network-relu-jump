"""Repeat the recorded training runs and compare their selected measurements.

Each run supplies 65 states spanning 64 steps. The first 12 eligible events in
hash order form the sample. The 20 diagnostic runs use 32 test examples per
dataset. The article covers 27 runs with 40 examples per dataset.
"""

import gzip
import json
import math
import platform
import struct

# isort: split
from collections import Counter
from dataclasses import asdict
from decimal import Decimal as D
from decimal import localcontext

# isort: split
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path

import torch
from torch.nn import functional as F

from relu_jump.directions import comparisons as control
from relu_jump.directions import projection as direction
from relu_jump.directions import response
from relu_jump.events import detection as events

# isort: split
from relu_jump.events.schema import (
    MeasurementTolerances,
    Provenance,
    SearchTolerances,
)

# isort: split
from relu_jump.events.schema import SegmentID, arrays_sha
from relu_jump.hessian import bridge, compact, meter, metrics
from relu_jump.hessian.numeric import NumericalUnresolved

# isort: split
from relu_jump.reporting.verify import DATA, csv_rows, indexed, require, run_name, sha

from . import grid, training

type State = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]

PROTOCOL = json.loads((DATA / "protocol.json").read_bytes())
WINDOWS = json.loads((DATA / "windows.json").read_bytes())
ARCHIVE = indexed(DATA, "archived.jsonl")

with (DATA / "diagnostic/series1.jsonl").open(encoding="utf-8") as f:
    DIAGNOSTIC = {r["key"]: D(r["eta100"]) for r in map(json.loads, f)}
require(len(DIAGNOSTIC) == 240, "series 1 diagnostic coverage")

PANELS = csv_rows(DATA, "panels.csv")
SELECTED = csv_rows(DATA, "events.csv")
RESPONSES = {row["event_key"]: row for row in csv_rows(DATA, "response.csv")}
CONTROLS = indexed(DATA, "controls.jsonl")

require(
    len(RESPONSES) == 324 and RESPONSES.keys() == CONTROLS.keys(),
    "response and control coverage",
)


def setup():
    """Configure one-thread deterministic numerical workers before replay."""
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def read_source(inputs, ds, file):
    """Authenticate both compressed and decompressed dataset-source bytes."""
    folder = inputs / ("fashion" if ds == "fashion_mnist" else ds)
    packed, plain = PROTOCOL["input_digest_by_dataset"][ds + "/test"][file]
    data = (folder / file).read_bytes()
    require(sha(data) == packed, "Packed SHA-256: " + str(folder / file))

    raw = gzip.decompress(data)
    require(sha(raw) == plain, "Raw SHA-256: " + str(folder / file))
    return raw


def preflight(inputs, runs):
    """Authenticate every source inventory required by the requested runs."""
    for ds in sorted({r["dataset"] for r in runs}):
        for file, digests in PROTOCOL["input_digest_by_dataset"][ds + "/test"].items():
            if ds == "digits" and isinstance(digests, str):
                actual = sha((DATA.parent / "data/digits-split.json").read_bytes())

                require(actual == digests, "digits split")

            else:
                read_source(inputs, ds, file)


def _images(read, tag, n):
    """Decode the registered IDX axes and scale pixels before spatial averaging."""
    images = read(tag + "-images-idx3-ubyte.gz")
    labs = read(tag + "-labels-idx1-ubyte.gz")
    headers = struct.unpack(">4I", images[:16]) == (2051, n, 28, 28)
    require(headers and struct.unpack(">2I", labs[:8]) == (2049, n), "IDX headers")

    pixels = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8).reshape(
        n, 1, 28, 28
    )

    batches = [
        F.adaptive_avg_pool2d(b.double() / 255, (8, 8)).reshape(-1, 64)
        for b in pixels.split(512)
    ]

    x = torch.cat(batches)
    return x, torch.tensor(list(labs[8:]))


@lru_cache(maxsize=1)
def dataset(inputs, ds):
    """Reconstruct training rows and both fixed test panels in registered order."""
    ns = ds + "/test"

    def read(file):
        """Read one authenticated source from this dataset's fixed input inventory."""
        return read_source(inputs, ds, file)

    if ds == "digits":
        raw = read("digits.csv.gz")

        rows = [
            list(map(int, line.split(","))) for line in raw.decode("ascii").splitlines()
        ]
        table = torch.tensor(rows)

        split = json.loads((DATA.parent / "data/digits-split.json").read_bytes())
        test = split["test"]
        x, y = table[:, :64].double() / 16, table[:, 64]
        train_x, train_y = x[split["train"]], y[split["train"]]

    else:
        train_x, train_y = _images(read, "train", 60000)
        x, y = _images(read, "t10k", 10000)
        test = list(range(10000))

    first = test[:32] if ds != "kmnist" else []
    salt = PROTOCOL["panel_salts"][ns]

    def rank(i):
        """Rank test IDs by salted namespace hashes, breaking ties by ID."""
        return (sha(f"{salt}\0{ns}/{i}".encode()), i)

    pool = set(test) - set(first)
    labels = y.tolist()

    second = [
        i
        for label in range(10)
        for i in sorted((q for q in pool if labels[q] == label), key=rank)[:4]
    ]

    for key, ids in [("1", first), ("2-3", second)]:
        expected = [r for r in PANELS if r["panel"] == key and r["dataset"] == ds]
        require(ids == [int(r["example_id"]) for r in expected], ds + ": panel order")

        pairs = zip(ids, expected, strict=True)
        matching = all(not r["label"] or labels[i] == int(r["label"]) for i, r in pairs)
        require(matching, ds + ": panel labels")

    return train_x, train_y, x, y, first, second


def augmented(layer: torch.nn.Module) -> torch.Tensor:
    """Copy an affine layer into a weight matrix with its bias in the last column."""
    if not isinstance(layer, torch.nn.Linear) or layer.bias is None:
        raise ValueError("Expected an affine layer with bias")
    return torch.cat((layer.weight.detach(), layer.bias.detach().unsqueeze(1)), dim=1)


def train(r, x, y, *, strict: bool = True) -> list[State]:
    """Train all epochs; strict replay checks each snapshot as it is recorded."""
    seed = int(r["seed"])
    arch = r["network"]
    cfg = PROTOCOL["training"]

    g = torch.Generator().manual_seed(seed)
    model = grid.make_model(arch, seed=seed)
    optimizer = training.adam(model.parameters(), cfg)

    step = 0
    states: list[State] = []

    for _ in range(cfg["epochs"]):
        for ii in torch.randperm(len(y), generator=g).split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            inp = x[ii]
            z = model(inp)

            F.cross_entropy(z, y[ii]).backward()

            optimizer.step()
            step += 1

            if int(r["first_step"]) <= step <= int(r["last_step"]):
                state = _window_state(model)
                if strict:
                    _check_window_state(r, state, len(states), step)
                states.append(state)

    require(len(states) == 65, run_name(r) + ": window length")
    return states


def _window_state(model):
    """Copy augmented main weights and the separate bias-free shortcut if present."""
    u, v, head = map(augmented, (model.u, model.v, model.head))
    skip = model.skip.weight.detach().clone() if model.skip is not None else None
    return u, v, head, skip


def state_hash(state: State) -> str:
    """Fingerprint each affine map in order, followed by C's shortcut."""
    return arrays_sha(*(layer for layer in state if layer is not None))


def _check_window_state(r, state, offset, step):
    """Require each native state to match its recorded window-array fingerprint."""
    matches = state_hash(state) == WINDOWS[run_name(r)]["states"][offset]

    hint = "Check runtime, dataset order and CPU."
    if r["series"] in ("2", "3"):
        hint += " For numerical reproduction use compare --inputs."
    require(matches, f"{run_name(r)}: weights differ at step {step}. {hint}")


def _provenance(r, inputs_sha, state_hashes, protocol_sha, source_sha, env_sha):
    """Bind a segment to inputs, endpoint identities, protocol, sources, and runtime."""
    run_sha = sha(json.dumps(r).encode())
    runtime = platform.python_version(), str(torch.__version__)
    before, after = state_hashes

    return Provenance(
        inputs_sha, before, after, protocol_sha, run_sha, source_sha, env_sha, *runtime
    )


def scan_window(r, states, ids, x, stamp, env_sha):
    """Scan each example–step pair using the identities of the supplied states."""

    accepted = {}
    counts: Counter[str] = Counter()
    ds = r["dataset"]

    params = SearchTolerances(**PROTOCOL["search"])
    first = int(r["first_step"])

    protocol_sha = sha((DATA / "protocol.json").read_bytes())
    source_sha = sha(Path(__file__).read_bytes())

    inputs_sha = sha(
        json.dumps(PROTOCOL["input_digest_by_dataset"][ds + "/test"]).encode()
    )

    for offset, (left, right) in enumerate(pairwise(states)):
        step = first + offset
        state_hashes = stamp[offset], stamp[offset + 1]

        provenance = _provenance(
            r, inputs_sha, state_hashes, protocol_sha, source_sha, env_sha
        )

        for i in ids:
            segment = events.scan_segment(
                x[i], *left[:2], *right[:2], tolerances=params
            )
            counts[segment.status] += 1

            if segment.status != "eligible":
                continue

            event = _event_record(segment, ds, r, i, step, provenance)
            require(event.event_id not in accepted, "Duplicate event")
            accepted[event.event_id] = event

    return accepted, counts


def select(r, states, ids, x):
    """Recreate the recorded hash order on a bitwise verified trajectory."""
    slot = run_name(r)
    stamp = WINDOWS[slot]["states"]
    env_sha = sha(json.dumps(PROTOCOL["runtime"], sort_keys=True).encode())
    accepted, counts = scan_window(r, states, ids, x, stamp, env_sha)

    require(counts == WINDOWS[slot]["scan"], slot + ": scan dispositions")
    candidates, ordered = rank_candidates(r, accepted)
    return candidates, ordered[:12]


def _event_record(segment, ds, r, i, step, provenance):
    """Attach exact detector geometry and measurement tolerances to an event ID."""
    segment_id = SegmentID(ds, "test", int(r["seed"]), i, step, step + 1)
    measurement = MeasurementTolerances()

    return segment.to_record(
        segment_id, provenance=provenance, phase="pilot", measurement=measurement
    )


def _candidate(eid):
    """Encode an event's example, step, neuron, rounded root, and stable identity."""
    segment = eid.segment
    location = [segment.example, segment.step_before, eid.neuron]
    return location + [eid.fraction.hex(), eid.key]


def rank_candidates(r, accepted):
    """Order detector records and their serialized coordinates by the same rank."""
    ordered = events.rank_for_seed(
        accepted, salt=PROTOCOL["event_salts"][r["series"]], limit=len(accepted)
    )

    candidates = [_candidate(eid) for eid in ordered]
    return candidates, [accepted[eid] for eid in ordered]


def full_coordinate_eta(x, left: State, right: State, rec, label):
    """Compute full-coordinate eta, retaining a direct reference if prediction fails."""
    target = torch.tensor([label])

    def loss(z):
        """Evaluate one selected example's cross-entropy from its class logits."""
        return F.cross_entropy(z.unsqueeze(0), target)

    try:
        pair = bridge.measure_event(x, *left[:3], *right[:3], rec, loss)
        h, p = pair.reference, pair.prediction

    except bridge.PredictionUnresolved as exc:
        h, p = exc.reference, None
    except NumericalUnresolved as exc:
        return None, str(exc)

    active = sum(rec.branches.u_mask)
    du, dv = right[0] - left[0], right[1] - left[1]
    result = metrics.event_metrics(h, p, active, du, dv, rec.measurement, x=x)
    return result["eta_f"], result["eta"].get("reason")


def reference(x, left, right, rec, label, series):
    """100-digit logits and cross-entropy contrast, independent of measured matrices."""

    def dec(q):
        """Convert an exact rational under the 100-digit reference context."""
        return D(q.numerator) / D(q.denominator)

    def dot(u, v):
        """Sum coordinate products in Decimal with strict matching dimensions."""
        return sum((a * b for a, b in zip(u, v, strict=True)), D(0))

    def affine(matrix, v):
        """Apply a Decimal affine map whose last column contains biases."""
        return [row[-1] + dot(row[:-1], v) for row in matrix]

    with localcontext() as ctx:
        ctx.prec = 100
        root = rec.exact_time

        if isinstance(root, Fraction):
            t = dec(root)
        else:
            mid = dec(root.center)
            radius = dec(root.radical).sqrt()

            # The conjugate expression avoids cancellation for small series-3 roots.
            if series == "3" and root.center * root.side < 0:
                t = dec(root.center**2 - root.radical) / (mid - root.side * radius)
            else:
                t = mid + root.side * radius

        def interpolate(idx):
            """Interpolate one native matrix at the Decimal root."""
            pairs = zip(left[idx].tolist(), right[idx].tolist(), strict=True)

            return [
                [D(a) + (D(b) - D(a)) * t for a, b in zip(row, other, strict=True)]
                for row, other in pairs
            ]

        xx = list(map(D, x.tolist()))
        j = rec.event_id.neuron
        u, v, head = map(interpolate, range(3))
        h = [max(D(0), q) for q in affine(u, xx)]
        require(tuple(q > 0 for q in h) == rec.branches.u_mask, "First-layer mask")

        s = affine(v, h)
        require(abs(s[j]) < D("1e-70"), "Reference boundary")
        s[j] = D(0)
        logits = affine(head, [max(D(0), q) for q in s])

        if left[3] is not None:
            logits = [
                a + dot(row, xx) for a, row in zip(logits, interpolate(3), strict=True)
            ]

        weights = [(a - max(logits)).exp() for a in logits]
        alpha = sum(
            w * (row[j] - head[label][j]) for w, row in zip(weights, head, strict=True)
        ) / sum(weights)

        rho = (1 + dot(xx, xx)).sqrt()
        # Series 2 rounds each factor first; series 3 rounds the decimal product.
        level = float(alpha) * float(rho) if series == "2" else float(alpha * rho)
        return float(alpha), float(rho), level


def check_admission(checks, base):
    """Require matrix-admission statuses and failed criteria to match the recording."""
    flags = ("entries_ok", "signed_frobenius_ok", "range_ok", "norm_ok")
    status = {k: v["status"] for k, v in checks.items()}
    failed = {k: [f for f in flags if not v[f]] for k, v in checks.items()}

    require(
        status == base["block_status"]
        and {k: v for k, v in failed.items() if v} == base["failed_tests"],
        base["event_key"] + ": admission criteria",
    )


def _check_event_identity(rec, row, label):
    """Match label, branch direction, active count, and exact root to the event row."""
    key = rec.event_id.key
    k = sum(rec.branches.u_mask)

    matches = key == row["event_key"] and label == int(row["label"])
    matches = matches and k == int(row["k"]) and rec.direction == row["direction"]
    require(matches, key + ": event")

    actual_root = rec.to_dict()["exact_time"]

    root = dict(
        center=row["root_center"],
        radical=row["root_radical"],
        side=int(row["root_side"]),
    )

    require(actual_root == root, key + ": exact root")


def _measure_blocks(point, base, row, key):
    """Recompute admitted blocks, signed archives, and the recorded eta interval."""
    result = meter.measure(point)
    check_admission(result["block_checks"], base)
    arr = block_arrays(result)

    require(
        {n: arrays_sha(a) for n, a in arr.items()} == base["arrays"],
        key + ": signed arrays",
    )

    require(
        result["matrix_status"] == row["matrix_status"]
        and result["matrix_reason"] == base["matrix_reason"],
        key + ": admission",
    )

    require(
        result["eta_interval"] == (float(row["eta_lo"]), float(row["eta_hi"]))
        and result["eta_f"] == float(row["eta"]),
        key + ": eta",
    )

    return result, arr


def block_arrays(result):
    """Collect measured blocks, interval endpoints and direct AD candidates."""
    arr = dict(result["matrices"])

    for field, (lo, hi) in result["matrix_intervals"].items():
        arr["ce_lo." + field] = lo
        arr["ce_hi." + field] = hi
    raw = result["ad_candidate"] or {}
    arr.update({"raw_ad." + n: v for n, v in raw.items()})

    return arr


def project_step(x, left, right, rec, label, arr):
    """Compute the residual projection using the new event's own root and masks."""

    def mapping(state):
        """Map native U, V, readout A, and optional R to analysis keys."""
        return dict(zip(("U", "V", "A", "R"), state, strict=True))

    masks = json.loads(json.dumps(asdict(rec.branches)))
    left_map, right_map = mapping(left), mapping(right)
    tm = rec.to_dict()["exact_time"]

    return direction.analyze(
        x, left_map, right_map, tm, masks, rec.event_id.neuron, label, arr
    )


def _check_directional_responses(x, left, right, rec, label, arr, row):
    """Check the projection and normalization against the exact record."""
    key = rec.event_id.key
    f = project_step(x, left, right, rec, label, arr)

    fields = [("f", "fraction"), ("f_lo", "fraction_lo"), ("f_hi", "fraction_hi")]
    fields += [("f_error_bound", "fraction_abs_error_bound"), ("E_action", "e")]
    fields += [("E_opnorm", "op"), ("dU_norm", "du_f"), ("dVq_norm", "dv_f")]
    for field, source in fields:
        require(float(row[field]) == f[source], key + ": " + field)


def _check_vector_responses(left, right, result, row, offset, states, steps, point):
    """Recompute gradient responses and the stored directional comparison record."""
    key = row["event_key"]
    norms = response.compute(left[1], right[1], result["matrix_intervals"])
    observed = response.fields(norms)
    require(observed == response.values(RESPONSES[key]), key + ": gradient response")

    control_record = control.compute(
        row, offset, states, steps, point, result, RESPONSES[key]
    )
    require(control_record == CONTROLS[key], key + ": directional comparison")


def spectra_at(x, left, right, rec, label, ss, arr):
    """Observe residual and physical bias/weight spectra using the forward reference."""
    key = rec.event_id.key
    alpha, rho, level = reference(x, left, right, rec, label, ss)

    e = arr["residual"]
    m = e.shape[0]
    block = rec.event_id.neuron * (m + 1)

    active = [i for i, on in enumerate(rec.branches.u_mask) if on]
    target = torch.zeros_like(e)
    target[active, [block + i for i in active]] = level

    # Series 3 uses active input and output axes; series 2 keeps the full slice.
    sub = arr["delta_h"][:, block : block + m]
    if ss == "3":
        sub = sub[active, :][:, active]

    residual_sv = torch.linalg.svdvals(e).tolist()
    slice_sv = torch.linalg.svdvals(sub / rho).tolist()
    diff = e - target
    signed = float(diff.norm()) if ss == "2" else math.hypot(*diff.flatten().tolist())

    result = dict(event_key=key, alpha=alpha, rho=rho, L=abs(level))
    result.update(signed_error=signed, residual_sv=residual_sv, slice_sv=slice_sv)
    return result


def prepare_point(x, left: State, right: State, rec, label):
    """Interpolate the readout and optional shortcut at the recovered root."""
    return compact.prepare(
        x, *left[:3], *right[:3], rec, label, skip0=left[3], skip1=right[3]
    )


def measure(r, x, label, left: State, right: State, rec, row, states, steps, offset):
    """Measure one selected root, retaining independent full and compact checks."""

    key = rec.event_id.key
    ss = r["series"]
    base = ARCHIVE[key]
    _check_event_identity(rec, row, label)

    if ss != "3":
        value, reason = full_coordinate_eta(x, left, right, rec, label)

        require(
            value == base["old_eta"] and reason == base["old_reason"],
            key + ": full-coordinate comparison",
        )

    point = prepare_point(x, left, right, rec, label)

    if ss == "1":
        # Compare the high-precision diagnostic ratio with its interval.
        from relu_jump.hessian.precision import enclose_ce

        diagnostic = enclose_ce(point)
        require(diagnostic["eta_status"] == "resolved", key + ": series 1 enclosure")
        lo, hi = diagnostic["eta_interval"]
        require(D(lo) <= DIAGNOSTIC[key] <= D(hi), key + ": post-hoc eta")
        return None

    result, arr = _measure_blocks(point, base, row, key)
    _check_directional_responses(x, left, right, rec, label, arr, row)
    _check_vector_responses(left, right, result, row, offset, states, steps, point)

    if row["matrix_status"] != "checked_fp64":
        return None
    error = result["block_checks"]["delta_h"]["max_abs_error_bound"]
    require(error == float(row["delta_h_max_entry_error"]), key + ": delta")
    return spectra_at(x, left, right, rec, label, ss, arr)


def replay(args):
    """Rebuild one trajectory and replay its fixed 12 events and candidate inventory."""
    r, inputs, output = args
    slot = run_name(r)
    train_x, train_y, x, y, early, late = dataset(inputs, r["dataset"])
    states = train(r, train_x, train_y)

    candidates, selected = select(r, states, early if r["series"] == "1" else late, x)
    rows = [v for v in SELECTED if run_name(v) == slot]
    first = int(r["first_step"])
    require(len(rows) == len(selected) == 12, slot + ": quota")

    spectra = []
    steps = torch.stack([b[1] - a[1] for a, b in pairwise(states)]).flatten(1)

    for row, rec in zip(rows, selected, strict=True):
        result = _replay_event(r, row, rec, x, y, states, steps, first)
        if result is not None:
            spectra.append(result)

    _compare_replay(slot, rows, candidates, spectra)
    _write_replay(output, slot, candidates, spectra)
    return slot, len(candidates), len(spectra)


def _replay_event(r, row, rec, x, y, states, steps, first):
    """Locate one selected event's endpoints and dispatch its recorded measurement."""
    i = rec.event_id.segment.example
    offset = rec.event_id.segment.step_before - first
    before, after = states[offset], states[offset + 1]
    label = int(y[i])

    return measure(r, x[i], label, before, after, rec, row, states, steps, offset)


def _saved_candidate(row):
    """Decode the recorded candidate location, rounded-root hex, and identity."""
    location = [int(row[k]) for k in ("example_id", "step_before", "neuron")]
    return location + [row["root_f64_hex"], row["event_key"]]


def _compare_replay(slot, rows, candidates, spectra):
    """Require exact replay of all candidate ranks and admitted spectra."""
    expected = indexed(DATA, "spectra.jsonl")

    spectra_rows = [
        expected[v["event_key"]] for v in rows if v["matrix_status"] == "checked_fp64"
    ]
    require(spectra == spectra_rows, slot + ": spectra")

    saved = [
        _saved_candidate(q)
        for q in csv_rows(DATA, "candidates.csv")
        if q["run"] == slot
    ]

    require(candidates == saved, slot + ": inventory")


def _write_replay(output, slot, candidates, spectra):
    """Write the observations from one training run to a new file."""
    with (output / (slot + ".json")).open("x") as out:
        json.dump(
            dict(run=slot, candidates=candidates, spectra=spectra), out, allow_nan=False
        )


def repeat(inputs, output, jobs=1, selected=()):
    """Authenticate inputs and reproduce requested runs in fresh spawned workers."""
    protected = (DATA, DATA.parent / "data")
    if any(output.resolve().is_relative_to(p) for p in protected):
        raise ValueError("Choose a new directory outside the reference data")

    runs = csv_rows(DATA, "runs.csv")
    if selected:
        runs = [r for r in runs if run_name(r) in selected]
        require(len(runs) == len(selected), "Unknown or repeated --run")

    require(1 <= jobs <= 47 and __debug__, "Use 1–47 workers without -O")
    preflight(inputs, runs)
    output.mkdir(parents=True, exist_ok=False)

    tasks = [(r, inputs, output) for r in runs]
    print(platform.python_version(), torch.__version__, len(tasks), "runs", flush=True)

    with get_context("spawn").Pool(min(jobs, len(tasks)), initializer=setup) as pool:
        for slot, n, m in pool.imap_unordered(replay, tasks):
            print(slot, ":", n, "eligible, 12 selected,", m, "spectra", flush=True)

    print("Exact replay completed:", len(tasks), "runs.")
