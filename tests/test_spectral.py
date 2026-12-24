"""Check physical spectra against explicit active-axis and decimal CE controls."""

import hashlib
import json
import math

# isort: split
from dataclasses import replace
from decimal import Decimal as D
from decimal import localcontext

import pytest
import torch
from measurement_cases import SALT, active_case
from measurement_cases import spectral_inputs as build

from relu_jump.diagnostics.cases import smoke_cases
from relu_jump.events import detection as events
from relu_jump.events.schema import EventID, SegmentID, arrays_sha
from relu_jump.experiments import spectral as cal

# isort: split
from relu_jump.experiments.training import DatasetBatch
from relu_jump.hessian.numeric import NumericalUnresolved


def sha(raw):
    """Compute the SHA-256 digest of raw checkpoint or archive bytes."""
    return hashlib.sha256(raw).hexdigest()


def lines(p):
    """Decode a JSON-lines artifact in its stored order."""
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def run(out, args):
    """Run spectral measurement and compare its return value with saved summary."""
    summary = cal.measure_slot(out=out, **args)
    assert summary == json.loads((out / "summary.json").read_bytes())
    return summary, lines(out / "events.jsonl")


def test_changing_native_skip_exact_quadratic_forward_and_label(tmp_path):
    """Changing skips and readouts match exact-root decimal forward coefficients."""
    c = smoke_cases()["irrational_changing_head"]
    c = replace(c, x=c.x.new_tensor([2]))
    skips = tuple(c.x.new_tensor(a) for a in ([[1.25], [0]], [[-2.5], [1]]))

    b, (plain,) = run(tmp_path / "B", build(c, arch="B"))
    s, rows = run(tmp_path / "C", build(c, arch="C", skips=skips, labels=[0, 1]))

    with localcontext() as ctx:
        ctx.prec = 100
        t = (D(1) / 2).sqrt()

        contrast = 2 * (D("1.25") - D("4.75") * t)
        p = 1 / (1 + (-contrast).exp())

        for row in rows:
            ref, sp = row["reference"], row["spectrum"]
            exact = (1 + t) * (p - int(row["label"] == 0))

            assert abs(D(ref["alpha_decimal"]) - exact) < D("2e-98")
            assert abs(D(ref["radius_decimal"]) - D(5).sqrt()) < D("1e-98")

            assert (
                ref["active_indices"] == [0] and row["exact_time"]["radical"] == "1/2"
            )

            assert row["r_sha256"] == [arrays_sha(tensor) for tensor in skips]

            assert row["endpoint_arrays_sha256"] == [
                s["endpoints"][str(i)]["arrays_sha256"] for i in (70, 71)
            ]

            assert row["endpoint_sha256"] == [sha(b"0"), sha(b"1")]

            assert (
                row["compact"]["matrix_status"] == "checked_fp64"
                and sp["status"] == "pass"
            )
            assert sp["t2"]["status"] == "vacuous"

        assert abs(D(plain["reference"]["alpha_decimal"]) - (1 + t) / 2) < D("1e-98")

    assert b["direct_count"] == 1 and s["direct_count"] == 2
    assert plain["r_sha256"] == [None, None]
    assert rows[0]["reference"]["alpha"] != plain["reference"]["alpha"]


@pytest.mark.parametrize("alpha", [-0.5, 1e-15, 0.0])
def test_real_active_axes_small_negative_and_zero_alpha(tmp_path, alpha):
    """Active-axis spectra retain signed, tiny and zero coefficient cases."""
    s, (r,) = run(tmp_path / "slot", build(active_case(alpha)))
    ref, sp = r["reference"], r["spectrum"]

    assert ref["active_indices"] == [0, 2, 3] and r["k"] == 3
    assert ref["alpha"] == alpha and ref["radius"] == math.sqrt(5)

    assert s["direct_count"] == 1 and r["compact"]["matrix_status"] == "checked_fp64"
    assert sp["status"] == "pass" and s["nonvacuous_t2"] == 1

    t1, t2 = sp["t1"], sp["t2"]
    assert t1["singular_targets"] == pytest.approx(
        [abs(alpha) * math.sqrt(5)] * 3 + [0] * 2
    )

    assert t1["signed_tol"] == pytest.approx(
        1e-9 + 1e-7 * math.sqrt(15) * abs(alpha), abs=1e-20
    )

    assert t1["sv_tol"] == pytest.approx(
        1e-9 + 1e-7 * math.sqrt(5) * abs(alpha), abs=1e-20
    )

    assert t2["sv_tol"] == 1e-9 + 1e-7 * abs(alpha)
    assert t2["status"] == "pass" and t2["required"] == 1 and t2["matching"] == 3
    assert t2["singular_values"] == pytest.approx([abs(alpha)] * 3, abs=1e-25)

    assert t1["level_at_or_below_atol"] == (alpha != -0.5)
    assert (r["compact"]["eta_status"] == "undefined") == (alpha == 0)
    assert s["direct_confirmation_count"] == int(alpha != 0)

    if alpha == 0:
        assert r["compact"]["eta_f"] is None and s["descriptive_eta_median"] is None


def test_manipulated_signed_target_zero_tail_and_inactive_decoys(tmp_path, monkeypatch):
    """The signed and active-slice checks detect different matrix errors."""
    c = active_case()
    real = cal.meter.measure

    def decoys(point):
        """Reverse the residual and move Hessian singular mass to inactive axes."""
        result = real(point)
        arrays = result["matrices"]
        m = 5
        rho = math.sqrt(5)

        arrays["residual"] = -arrays["residual"]
        h = torch.zeros_like(arrays["delta_h"])

        for i in (1, 4):
            h[i, m + 1 + i] = -0.5 * rho
        arrays["delta_h"] = h
        return result

    monkeypatch.setattr(cal.meter, "measure", decoys)
    s, (row,) = run(tmp_path / "decoys", build(c))

    sp = row["spectrum"]
    a, b = sp["t1"], sp["t2"]
    assert sp["status"] == a["status"] == b["status"] == "fail"

    assert (
        a["signed_error_f"] == pytest.approx(math.sqrt(15))
        and a["sv_max_error"] <= a["sv_tol"]
    )

    assert (
        b["singular_values"] == [0, 0, 0]
        and b["matching"] == 0
        and b["required_error"] == 0.5
    )

    assert s["spectrum_status"]["fail"] == 1 and s["direct_confirmation_count"] == 0


def test_residual_zero_tail_is_checked(tmp_path, monkeypatch):
    """The residual spectrum requires a zero tail beyond the active width."""
    c = active_case()
    real = cal.meter.measure

    def tail(point):
        """Inject residual mass into a theoretically zero singular-value tail."""
        result = real(point)
        result["matrices"]["residual"][1, 0] = 1e-4
        return result

    monkeypatch.setattr(cal.meter, "measure", tail)
    _, (row,) = run(tmp_path / "tail", build(c))

    a = row["spectrum"]["t1"]
    assert a["singular_targets"][3] == 0 < a["singular_abs_errors"][3]
    assert a["sv_max_error"] == pytest.approx(1e-4) and a["status"] == "fail"


def test_active_slice_allows_two_outliers_and_checks_the_cutoff():
    """The tolerance applies to the k - 2 singular values closest to |alpha|."""
    active_indices = [0, 2, 3, 4]
    ref = dict(status="resolved", active_indices=active_indices, alpha=-4.0)
    ref.update(radius=2.0, signed_level=-8.0)

    e = torch.zeros(6, 14, dtype=torch.float64)
    h = e.clone()
    for i in active_indices:
        e[i, 7 + i] = -8

    tol = 1e-9 + 4e-7
    for i, sigma in zip(active_indices, (3, 4 + 0.9 * tol, 4, 8), strict=True):
        h[i, 7 + i] = 2 * sigma

    def t2():
        """Evaluate the current active-slice spectrum against the fixed reference."""
        checked = dict(matrix_status="checked_fp64", eta_status="resolved")
        arrays = {"delta_h": h, "residual": e}
        return cal._spectrum(ref, 1, checked, arrays)["t2"]

    b = t2()
    assert b["status"] == "pass" and b["required"] == b["matching"] == 2

    h[2, 9] = 2 * (4 + 1.1 * tol)

    b = t2()
    assert b["status"] == "fail" and b["required_error"] > b["sv_tol"]


def test_fallback_geometry_and_zero_active_not_substituted(tmp_path):
    """Interval fallback leaves the direct spectral check untested."""
    case = smoke_cases()["ce_predictor_refusal"]
    summary, (row,) = run(tmp_path / "fallback", build(case))
    assert row["compact"]["matrix_status"] == "ce_interval_fallback"
    assert row["spectrum"]["status"] == "not_tested"

    assert row["spectrum"]["t1"] is None and summary["direct_count"] == 0
    assert summary["descriptive_eta_median"] == row["compact"]["eta_f"]
    path = tmp_path / "fallback" / row["compact"]["compact"]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert {f"raw_ad.{key}" for key in cal.meter.BLOCKS} <= set(payload)


def test_multiple_root_geometry_is_not_substituted(tmp_path):
    """Multiple roots remain geometrically excluded without a substitute event."""

    case = smoke_cases()["two_internal_roots"]
    summary, rows = run(tmp_path / "geometry", build(case))
    assert rows == []
    assert summary["counts"] == {"scanned": 1, "eligible": 0, "selected": 0}
    assert summary["scan_status"] == {"multiple_roots": 1}


def test_zero_active_slice_is_vacuous(tmp_path):
    """No active first-layer units make the slice assertion vacuous."""
    case = smoke_cases()["admissible_zero_residual"]
    summary, (row,) = run(tmp_path / "zero-active", build(case))
    assert row["k"] == 0
    assert row["spectrum"]["t1"]["singular_targets"] == [0.0]

    assert row["spectrum"]["t2"]["status"] == "vacuous"
    assert summary["nonvacuous_t2"] == 0


def test_rank_precedes_measure_no_refill_on_refusal(tmp_path, monkeypatch):
    """Ranking fixes twelve events before refusals without drawing replacements."""
    args = build(smoke_cases()["nonzero_residual"], labels=[0, 1] * 4, copies=2)
    calls: list[str] = []
    real = events.rank_for_seed

    def rank(ids, **kwargs):
        """Require a single complete ranking pass before any compact preparation."""
        assert not calls and len(ids) == 16 and kwargs == {"salt": SALT, "limit": 12}
        calls.append("rank")
        return real(ids, **kwargs)

    def refused(*args, **kwargs):
        """Record a post-ranking arithmetic refusal for each selected event."""
        assert calls[0] == "rank"
        calls.append("prepare")
        raise NumericalUnresolved("control refusal")

    monkeypatch.setattr(events, "rank_for_seed", rank)
    monkeypatch.setattr(cal.compact, "prepare", refused)

    out = tmp_path / "slot"
    s, rows = run(out, args)

    cands = lines(out / "candidates.jsonl")
    keys = []

    for c in cands:
        (root,) = c["geometry"]["roots"]
        key = EventID(
            SegmentID(**c["segment"]), root["fraction"], root["layer"], root["neuron"]
        ).key

        assert key == c["event_key"]
        keys.append(key)

    def rank_key(key):
        """Order by salted digest with the event key as a deterministic tie break."""
        digest = hashlib.sha256(SALT.encode() + b"\0" + bytes.fromhex(key)).digest()
        return digest, key

    expected = sorted(keys, key=rank_key)[:12]
    assert [r["event_key"] for r in rows] == expected

    assert all(
        c["selection_rank"]
        == (1 + expected.index(c["event_key"]) if c["event_key"] in expected else None)
        for c in cands
    )

    assert calls == ["rank"] + ["prepare"] * 12

    assert (
        s["counts"] == {"scanned": 16, "eligible": 16, "selected": 12}
        and s["matrix_status"]["unresolved"] == 12
    )
    assert not s["coverage_gate"] and s["spectrum_status"]["not_tested"] == 12

    assert all(
        r["compact"]["compact"] is None
        and r["compact"]["eta_reason"] == "control refusal"
        for r in rows
    )


ENDPOINT_DEFECTS: tuple[str, ...] = ("missing_left", "missing_right", "extra_bias")
ENDPOINT_DEFECTS += ("single_precision", "nonfinite", "forbidden_skip")
ENDPOINT_DEFECTS += ("bad_digest", "digest_reuse", "missing_field")


@pytest.mark.parametrize("defect", ENDPOINT_DEFECTS)
def test_validate_all_physical_endpoints_before_scanning(tmp_path, defect):
    """Invalid endpoint tensors and digests fail before scanning or output creation."""

    c = smoke_cases()["two_internal_roots"]
    r = c.x.new_zeros((c.head0.size(0), c.x.numel()))
    args = build(c, arch="C", skips=(r, r + 1))
    i = 71 if defect == "missing_right" else 70
    u, v, a, rr, digest = args["states"][i]

    if defect.startswith("missing_"):
        rr = None
    elif defect == "extra_bias":
        rr = torch.cat([rr, rr], 1)

    elif defect == "single_precision":
        rr = rr.float()
    elif defect == "nonfinite":
        rr[0, 0] = math.nan

    elif defect == "forbidden_skip":
        args["architecture"] = "A"

    elif defect == "bad_digest":
        digest = "A" * 64
    elif defect == "digest_reuse":
        digest = args["states"][71][4]

    args["states"][i] = (
        (u, v, a, rr, digest) if defect != "missing_field" else (u, v, a, digest)
    )

    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        cal.measure_slot(out=out, **args)

    assert not out.exists()


def reseal(out, path):
    """Reissue the container-file digest after modifying an archived tensor file."""
    side = out / "archive-sha256.json"
    seal = json.loads(side.read_bytes())
    seal["files"][path] = sha((out / path).read_bytes())

    side.write_bytes(cal.encode(seal))


def test_replay_validates_actual_signed_tensors_not_container_equivalence(tmp_path):
    """Replay checks signed tensor values across different storage formats."""
    args = build(active_case())
    original, fresh = tmp_path / "orig", tmp_path / "fresh"
    _, (r,) = run(original, args)
    run(fresh, args)

    path = r["compact"]["compact"]["path"]
    vals = torch.load(original / path, map_location="cpu", weights_only=True)
    assert vals.keys() == r["compact"]["compact"]["arrays"].keys()

    assert all(
        arrays_sha(v) == r["compact"]["compact"]["arrays"][k]["sha256"]
        for k, v in vals.items()
    )

    torch.save(vals, original / path, _use_new_zipfile_serialization=False)
    reseal(original, path)
    assert (original / path).read_bytes() != (fresh / path).read_bytes()
    cal.verify_measurement(original, fresh)

    vals["residual"] = -vals["residual"]
    torch.save(vals, original / path)
    reseal(original, path)
    with pytest.raises(ValueError, match="semantic"):
        cal.verify_measurement(original, fresh)

    with pytest.raises(FileExistsError):
        run(original, args)


def test_replay_binds_unselected_r_and_checkpoint_bytes(tmp_path):
    """Replay checks shortcut weights and checkpoint bytes for every endpoint."""

    c = smoke_cases()["two_internal_roots"]
    r = c.x.new_zeros((c.head0.size(0), c.x.numel()))
    args = build(c, arch="C", skips=(r, r + 1))
    out = tmp_path / "original"
    s, rows = run(out, args)

    assert not rows

    for key in ("r", "sha"):
        left = args["states"][70]
        changed_r = r + 3 if key == "r" else r
        changed_sha = sha(b"other") if key == "sha" else left[4]
        v = (*left[:3], changed_r, changed_sha)

        fresh = tmp_path / key
        changed, _ = run(fresh, {**args, "states": {**args["states"], 70: v}})
        assert changed["endpoints"] != s["endpoints"]
        with pytest.raises(ValueError, match="canonical"):
            cal.verify_measurement(out, fresh)


@pytest.mark.parametrize("bad_axis", ["rows", "columns"])
def test_either_inactive_axis_can_supply_false_t2_match(bad_axis):
    """The multiplicity check uses the active rows and columns of the slice."""
    active = [0, 2, 3]
    ref = dict(status="resolved", active_indices=active, alpha=2.0)
    ref.update(signed_level=4.0, radius=2.0)

    h = torch.zeros(4, 5, dtype=torch.float64)
    h[1, 0] = 4 if bad_axis == "rows" else 0
    h[0, 1] = 4 if bad_axis == "columns" else 0

    checked = dict(matrix_status="checked_fp64", eta_status="resolved")
    arrays = {"residual": torch.zeros_like(h), "delta_h": h}
    b = cal._spectrum(ref, 0, checked, arrays)["t2"]
    assert b["status"] == "fail" and b["required"] == 1 and b["matching"] == 0


KMNIST_SLOTS = [("A", "kmnist", 13001), ("B", "kmnist", 13003), ("C", "kmnist", 13002)]
SKIP_SLOTS = [("C", "digits", 11001), ("C", "fashion_mnist", 12002)]


@pytest.mark.parametrize("architecture,dataset,seed", KMNIST_SLOTS + SKIP_SLOTS)
def test_registered_native_endpoint_scopes_without_fit_or_meter(
    architecture, dataset, seed
):
    """Registered scopes retain all endpoint hashes and reject unregistered seeds."""

    m, p = (12, 8) if architecture == "A" else (24, 16)
    x = torch.zeros(40, 64, dtype=torch.float64)
    y = torch.arange(10).repeat_interleave(4)
    data = DatasetBatch(x[:0], y[:0], x, y, tuple(range(40)))

    uv = [x.new_zeros(m, 65), x.new_zeros(p, m + 1), x.new_zeros(10, p + 1)]

    r = x.new_zeros(10, 64) if architecture == "C" else None
    first = 300 if dataset == "digits" else 12500
    states = {i: (*uv, r, sha(str(i).encode())) for i in range(first, first + 65)}

    _, _, projected, identity = cal._scope(
        data, states, dataset, architecture, seed, SALT, "1" * 64
    )

    for i in states:
        archived_sha = identity["endpoints"][str(i)]["file_sha256"]
        assert projected[i][-1] == archived_sha == states[i][-1]

    assert len(projected) == 65 and identity["widths"] == [64, m, p, 10]

    with pytest.raises(ValueError, match="registered"):
        cal._scope(data, states, dataset, architecture, seed + 100, SALT, "1" * 64)


def test_spectral_input_shapes_empty_labels_and_endpoint_identity():
    """Empty spectral labels use the case label and preserve alternating endpoints."""
    case = smoke_cases()["nonzero_residual"]
    args = build(case, labels=[], copies=2)
    data, states = args["data"], args["states"]

    assert data.probe_x.shape == (1, case.x.numel())
    assert data.probe_y.tolist() == [case.label] and data.probe_ids == (101,)

    assert list(states) == [70, 71, 72]
    assert states[70][0] is states[72][0] is case.u0
    assert states[71][1] is case.v1
    assert states[70][3] is states[72][3] is None
    assert states[70][4] != states[72][4]
