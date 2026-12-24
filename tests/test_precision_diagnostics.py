"""Independent numerical controls for high-precision and projected diagnostics."""

import json

# isort: split
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from relu_jump.diagnostics import multiprecision as high
from relu_jump.diagnostics import projected_ad as projected
from relu_jump.diagnostics import summarize_precision as summary

iv, mp = high.iv, high.mp


def tensor(values):
    """Construct an FP64 tensor independently of the global default dtype."""
    return torch.tensor(values, dtype=torch.float64)


def boundary():
    """Build a midpoint switch with two active and one inactive first-layer units."""
    x = tensor([0.5])
    u = tensor([[0, 1], [0, 2], [0, -1]])

    v = tensor([[1, -0.5, 0, -1], [1, 1, 1, 0]])

    a = tensor([[1, 0.5, -1.5], [0, -0.25, 0.75]])

    right = v.clone()
    right[0, -1] = 1

    return x, {"U": u, "V": v, "A": a}, {"U": u, "V": right, "A": a}


def record():
    """Describe the exact midpoint, switch orientation and fixed branch masks."""
    branches = dict(
        u_mask=[True, True, False], left_v=[False, True], right_v=[True, True]
    )

    result = dict(
        exact_time={"rational": "1/2"}, event_id={"neuron": 0, "fraction": 0.5}
    )
    result["branches"] = branches

    result.update(direction="inactive-to-active")

    return result


def point_record():
    """Represent the midpoint and branch masks as exact event-point attributes."""
    r = record()

    branches = SimpleNamespace(
        **{key: tuple(value) for key, value in r["branches"].items()}
    )

    return SimpleNamespace(
        exact_time=Fraction(1, 2), event_id=SimpleNamespace(neuron=0), branches=branches
    )


def mp_inputs() -> tuple[list, list, list]:
    """Convert physical endpoints to nested lists in U, V, A order."""
    x, left, right = boundary()

    return (
        x.tolist(),
        [left[k].tolist() for k in "UVA"],
        [right[k].tolist() for k in "UVA"],
    )


def physical_blocks():
    """Differentiate fixed branches independently in full physical parameter axes."""
    x, left, right = boundary()
    u, v, a = ((left[k] + right[k]) / 2 for k in "UVA")
    xb = torch.cat((x, tensor([1])))
    first = tensor([1, 1, 0])

    result = {}

    for active, name in ((True, "active"), (False, "inactive")):
        second = tensor([active, True])

        def logits(up, vp):
            """Evaluate logits with the chosen first- and second-layer branch masks."""
            h = first * (up @ xb)
            return a[:, :-1] @ (second * (vp[:, :-1] @ h + vp[:, -1])) + a[:, -1]

        def loss(z):
            """Evaluate cross-entropy for class one without a softmax shortcut."""
            return z.logsumexp(0) - z[1]

        def objective(up, vp):
            """Compose branch logits and cross-entropy for mixed differentiation."""
            return loss(logits(up, vp))

        h = torch.autograd.functional.hessian(objective, (u, v))[0][1]
        ju, jv = torch.autograd.functional.jacobian(logits, (u, v))

        k = torch.autograd.functional.hessian(loss, logits(u, v))
        result["h_" + name] = h.reshape(u.numel(), v.numel())
        result["g_" + name] = ju.flatten(1).T @ k @ jv.flatten(1)

    result["delta_h"] = result["h_active"] - result["h_inactive"]
    result["delta_g"] = result["g_active"] - result["g_inactive"]
    result["residual"] = result["delta_h"] - result["delta_g"]

    return result


def test_exact_point_and_all_projection_modes_match_physical_blocks():
    """Every projection mode lifts to the independently differentiated blocks."""
    x, left, right = boundary()
    point = projected.at_event(x, left, right, point_record(), 1)

    expected = physical_blocks()

    basis, scale = point.basis()
    assert scale.item() == pytest.approx(1.25**0.5)

    for mode in ("full_columns", "projected_columns", "projected_transposed"):
        blocks = projected.operators(point, mode)

        for name, value in blocks.items():
            full = value if mode == "full_columns" else projected.lift(value, basis)
            torch.testing.assert_close(full, expected[name], rtol=2e-14, atol=2e-14)

            assert value.norm().item() == pytest.approx(expected[name].norm().item())

    with pytest.raises(AssertionError):
        projected.operators(point, "unknown")


def test_mp_point_interval_and_finite_differences_match_physical_norms():
    """Point values, intervals and finite differences agree on physical norms."""
    args = mp_inputs()
    high.certify_quadratic(*args, record())

    expected = physical_blocks()

    old_iv = iv.dps

    try:
        iv.dps = 50

        with mp.workdps(100):
            measured = high.calc(mp, *args, record(), 1)

            enclosed = high.calc(iv, *args, record(), 1)

            assert measured["k"] == 2

            for key, name in (("h", "delta_h"), ("g", "delta_g"), ("e", "residual")):
                assert float(measured[key]) == pytest.approx(
                    expected[name].norm().item()
                )

                assert measured[key] in enclosed[key]

            assert measured["eta"] in enclosed["eta"]

            checks = high.fd_check(measured, record())
            assert len(checks) == 6

            assert max(mp.mpf(c["max_jump_abs_error"]) for c in checks) < mp.mpf(
                "2e-34"
            )

            assert float(high.ad64(measured)["abs_eta"]) < 1e-14
    finally:
        iv.dps = old_iv


def test_mp_undefined_ratio_and_wrong_direction_are_rejected():
    """Wrong switch orientation and zero-denominator effects are refused."""
    args = mp_inputs()

    bad = record()
    bad["direction"] = "active-to-inactive"

    with pytest.raises(AssertionError):
        high.certify_quadratic(*args, bad)

    x, left, right = args
    left[2] = right[2] = [[0, 0, 0], [0, 0, 0]]

    with mp.workdps(60), pytest.raises(AssertionError, match="effect undefined"):
        high.calc(mp, x, left, right, record(), 1)


@pytest.mark.parametrize("lo,hi", [("0.12345", "0.98765"), ("-0.98765", "-0.12345")])
def test_decimal_interval_export_is_outward(lo, hi):
    """Decimal endpoint export rounds outward for positive and negative intervals."""
    old = iv.dps

    try:
        iv.dps = 50

        interval = iv.mpf([lo, hi])
        lower, upper = high.bracket(interval, places=3)
        assert Decimal(lower) <= Decimal(lo)
        assert Decimal(upper) >= Decimal(hi)

        assert Decimal(upper) - Decimal(lower) < Decimal(hi) - Decimal(lo) + Decimal(
            "0.002"
        )
    finally:
        iv.dps = old


def test_projected_cancellation_control_exposes_fp64_error():
    """Projected FP64 arithmetic exposes error against exact cancellation controls."""
    cases = projected.cancellation_control()
    assert len(cases) == 4
    assert all(c["eta_exact"] == pytest.approx(105**-0.5) for c in cases)

    assert any(abs(c["eta_projected"] - c["eta_exact"]) > 0.01 for c in cases)


def test_summary_decimal_threshold_and_empty_group():
    """Decimal comparisons retain tiny threshold excesses and handle empty groups."""
    with summary.localcontext() as context:
        context.prec = 140

        tiny = "0.10000000000000000000000000000000000000001"
        events = [{"eta100": tiny, "above_10pct": True}]
        assert summary.desc(events)["above"] == 1
        assert summary.desc([]) == dict(n=0, median=None, above=0, fraction_above=None)

        events[0]["above_10pct"] = False

        with pytest.raises(AssertionError):
            summary.desc(events)


def summary_event(dataset, seed, rank):
    """Build a precision-summary row with controlled rank and admission status."""
    eta = "0.2" if rank > 6 else "0.05"

    row = dict(key=f"{dataset}-{seed}-{rank}", dataset=dataset, seed=seed, rank=rank)
    row.update(post_hoc=True, exact_gate_checked=True, admitted=rank % 2 == 0)
    row.update(eta100=eta, eta60=eta, eta_interval=[eta, eta], above_10pct=rank > 6)
    row.update(alpha="0.5", alpha_abs_lt_1e_10=False, k=2, H_norm="1")

    row.update(alpha_cancel_factor="1", H2_sum_cancel_factor="1", diff_abs_60_100="0")

    fields: tuple[str, ...] = ("abs_eta", "abs_H", "abs_E")
    fields += ("signed_H_diff_F", "signed_G_diff_F", "signed_E_diff_F")
    row["compressed_AD64"] = dict.fromkeys(fields, "0")

    row["compressed_AD64"]["eta"] = float(eta)

    official_fields = ("eta", "E", "H")

    row["official"] = {
        f"{name}_{suffix}": "0"
        for name in official_fields
        for suffix in ("abs_error", "fraction_of_radius")
    }

    row["official"].update(eta=float(eta), alpha_abs_error="0")

    return row


def test_summary_preserves_seed_units_and_output_fields(tmp_path):
    """Summaries retain seed-level medians, event counts and finite-difference rows."""
    rows: list[dict] = []
    for ds, start in (("digits", 101), ("fashion_mnist", 201)):
        for seed in range(start, start + 10):
            rows.extend(summary_event(ds, seed, rank) for rank in range(1, 13))

    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    checks = []

    for value in ("1", "-1", "0"):
        sweep = [
            dict(delta=d, abs_H="0", abs_G="0", abs_J="0")
            for d in ("1e-4", "1e-8", "1e-14", "1e-20")
        ]

        entry = dict(
            active=dict(sweep=sweep), inactive=dict(sweep=sweep), jump_E_fast=value
        )

        entry.update(max_jump_abs_error="0")

        checks.append(entry)

    witnesses = []
    for r in rows[:4]:
        witness = dict(key=r["key"], task=r["dataset"], seed=r["seed"], rank=r["rank"])
        witness.update(admitted=r["admitted"], checks=checks)
        witnesses.append(witness)

    (tmp_path / "fd.jsonl").write_text("\n".join(json.dumps(w) for w in witnesses))

    provenance = dict(
        counts=dict(events=240),
        binding="fixture",
        witnesses=[r["key"] for r in witnesses],
    )

    (tmp_path / "provenance.json").write_text(json.dumps(provenance))

    summary.main(tmp_path)

    result = json.loads((tmp_path / "summary.json").read_text())
    assert set(result["tasks"]) == {"digits", "fashion_mnist"}
    assert result["tasks"]["digits"]["positive_seed_medians"] == 10
    assert result["tasks"]["digits"]["all_events"]["above"] == 60

    assert result["tasks"]["digits"]["min_k"] == 2
    assert len(result["FD"]) == 4

    assert len((tmp_path / "seeds.csv").read_text().splitlines()) == 21


def test_exact_projection_geometry_retains_cancelled_first_preactivations():
    """Exact projection recovers first preactivations lost by FP64 cancellation."""
    x, w = tensor([1 + 2.0**-52]), 3 * 2**51
    u, a = tensor([[w, -w], [w, -w]]), tensor([[1, 0], [0, 0]])
    left = dict(U=u, V=tensor([[1, -1, -1]]), A=a)
    right = dict(left, V=tensor([[1, -1, 1]]))

    branches = SimpleNamespace(u_mask=(True, True), left_v=(False,), right_v=(True,))
    rec = point_record()
    rec.branches = branches
    point = projected.at_event(x, left, right, rec, 1)

    assert point.h.tolist() == [1.5, 1.5]
    assert (u[:, :-1] @ x + u[:, -1]).tolist() == [2.0, 2.0]
    assert point.z.tolist() == [0.0, 0.0]


def test_mp_quadratic_root_encloses_point_with_changing_head():
    """Quadratic-root intervals enclose effects with an interpolated readout."""
    x, u0, u1 = [0.5], [[0, 0.25]], [[0, 1.25]]
    v0, v1 = [[-0.25, -0.4375], [1, 0]], [[0.75, -0.4375], [1, 0]]
    a0 = [[1, 0.5, -0.5], [-1, 0.25, 0.125]]
    a1 = [[2, 0.5, 0], [0, -0.25, 0.125]]

    rec = record()
    rec["exact_time"] = dict(center="0", radical="1/2", side=1)
    rec["event_id"]["fraction"] = 0.5**0.5
    rec["branches"]["u_mask"] = [True]
    high.certify_quadratic(x, [u0, v0, a0], [u1, v1, a1], rec)

    old = iv.dps

    try:
        iv.dps = 50
        with mp.workdps(100):
            value = high.calc(mp, x, [u0, v0, a0], [u1, v1, a1], rec, 1)
            enclosure = high.calc(iv, x, [u0, v0, a0], [u1, v1, a1], rec, 1)

            assert abs(value["t"] ** 2 - mp.mpf("0.5")) < mp.mpf("1e-99")
            assert all(value[k] in enclosure[k] for k in ("h", "e", "eta", "alpha"))
    finally:
        iv.dps = old


def test_mp_low_interval_precision_refuses_uncertified_geometry():
    """Insufficient interval precision refuses geometry despite a valid point value."""
    x, left, right = mp_inputs()
    left[1][1] = right[1][1] = [2**58, 1, 0, -(2**58)]

    old = iv.dps

    try:
        iv.dps = 5
        with mp.workdps(100):
            value = high.calc(mp, x, left, right, record(), 1)
            assert value["h"] > 0

            with pytest.raises(AssertionError):
                high.calc(iv, x, left, right, record(), 1)
    finally:
        iv.dps = old


def test_mp_seed_hash_failure_precedes_tensor_deserialization(tmp_path, monkeypatch):
    """A failed checkpoint hash prevents deserialization and file-count increments."""
    path = tmp_path / "results/official/digits-101"
    path.mkdir(parents=True)
    (path / "probe.pt").write_bytes(b"not a tensor archive")
    identity = dict(binding_id=high.BINDING, cohort="digits", seed=101)

    manifest = dict(identity, files={"probe.pt": "0" * 64}, outputs={})
    (path / "manifest.json").write_text(json.dumps(manifest))
    complete = tmp_path / "binding/accepted-v1/attempts/digits/101"
    complete.mkdir(parents=True)
    sha = high.file_sha(path / "manifest.json")

    receipt = dict(
        identity, manifest_sha256=sha, output="../../results/official/digits-101"
    )
    (complete / "completed.json").write_text(json.dumps(receipt))
    run = high._Run(dict(seed_manifests={"digits-101": sha}))

    def forbidden(*args, **kwargs):
        """Fail if a checkpoint with an invalid file hash is deserialized."""
        pytest.fail("deserialized a checkpoint with an invalid file hash")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(AssertionError):
        high._load_seed(tmp_path, "digits", 101, run)

    assert run.counts["files"] == 0


def diagnostic_event(tmp_path):
    """Build a bound event and cached endpoints for staged precision diagnostics."""
    x, left, right = boundary()
    right["A"] = right["A"] + 0.125
    start = [left[k] for k in "UVA"]
    end = [right[k] for k in "UVA"]

    rec = record()
    seg = dict(dataset="digits", seed=101, split="test", example=0)
    seg.update(step_before=0, step_after=1)
    rec["event_id"]["segment"] = seg

    identity = dict(rec["event_id"], fraction=(0.5).hex())
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    key = high.hashlib.sha256(encoded).hexdigest()
    rec.update(event_key=key, coordinates={}, orientation="active-minus-inactive")

    rec["segment_arrays_sha256"] = high.arrays_sha(x, *start[:2], *end[:2])
    rec["provenance"] = dict(
        snapshot_before_sha256="before", snapshot_after_sha256="after"
    )

    states = {0: dict(checkpoint_sha256="before"), 1: dict(checkpoint_sha256="after")}
    probe = dict(ids=[0], x=[x], y=tensor([1]))

    source = high._Seed("digits", 101, tmp_path, {}, {}, {}, probe, states)
    source.manifest = dict(
        files={"scope.json": "scope"}, outputs=dict(scope="scope.json")
    )

    source.scope = dict(coordinates={})
    source.endpoints = {
        0: (start, [t.tolist() for t in start]),
        1: (end, [t.tolist() for t in end]),
    }

    row = dict(record=rec, event_key=key, scope_sha256="scope", selection_rank=1)
    row.update(label=1, loss="cross_entropy", reason="diagnostic", blocks=None)
    row["diagnostics"] = dict(head_arrays_sha256=high.arrays_sha(start[2], end[2]))
    row["metrics"] = dict(k=2, eta_status="unresolved")
    return source, row


@pytest.mark.parametrize("admitted", [False, True])
def test_mp_event_stages_keep_admission_separate_from_enclosure(tmp_path, admitted):
    """High-precision estimates preserve the original measurement statuses."""
    source, row = diagnostic_event(tmp_path)
    run = high._Run({})
    x, left, right = high._check_event(source, run, 1, row)

    old = iv.dps

    try:
        iv.dps = 50
        with mp.workdps(100):
            value = high.calc(mp, x, left, right, row["record"], 1)

            if admitted:
                row["blocks"] = {}
                row["metrics"] = official_metrics(value)

            measured = high._measure_event(x, left, right, row["record"], 1, row)
            result = high._event_output(source, 1, row, measured)
            assert result["admitted"] is admitted
            assert (result["official"] is not None) is admitted

            assert mp.mpf(result["eta_interval"][0]) <= value["eta"]
            assert value["eta"] <= mp.mpf(result["eta_interval"][1])
            assert result["exact_gate_checked"] is True
    finally:
        iv.dps = old

    with pytest.raises(AssertionError):
        high._check_event(source, run, 1, row)


def official_metrics(value):
    """Wrap high-precision norms as admitted metrics with fixed error radii."""
    estimate = dict(radius=1e-12, numerator_f=float(value["e"]), numerator_radius=1e-12)
    estimate.update(denominator_f=float(value["h"]), denominator_radius=1e-12)

    result = dict(k=2, eta_status="resolved", eta_f=float(value["eta"]))
    result.update(eta=estimate, alpha=float(value["alpha"]))
    return result


def test_projected_event_writes_signed_blocks_and_refuses_zero_denominator(tmp_path):
    """Projection requires a positive denominator before storing signed blocks."""
    x, left, right = boundary()
    point = projected.at_event(x, left, right, point_record(), 1)
    blocks = projected.operators(point)
    (tmp_path / "blocks").mkdir()

    rec = dict(event_id={}, exact_time={"rational": "1/2"})
    row = dict(record=rec, reason="diagnostic")
    pick = dict(event_key="synthetic", group="rejected", cohort="digits", seed=101)

    tolerance = SimpleNamespace(denominator_atol=1e-12, denominator_rtol=1e-12)

    fresh = SimpleNamespace(
        measurement=tolerance,
        orientation="active-minus-inactive",
        direction="inactive-to-active",
    )

    result = projected._event_result(tmp_path, pick, row, fresh, point, blocks)
    saved = tmp_path / "blocks/synthetic.pt"
    loaded = torch.load(saved, map_location="cpu", weights_only=True)
    assert all(torch.equal(value, loaded[name]) for name, value in blocks.items())

    assert result["block_file_sha256"] == projected.file_sha(saved)
    assert result["eta"] == pytest.approx(
        (blocks["residual"].norm() / blocks["delta_h"].norm()).item()
    )
    assert result["denominator_over_cutoff"] > 1

    zero = {name: torch.zeros_like(value) for name, value in blocks.items()}

    with pytest.raises(AssertionError):
        projected._event_result(
            tmp_path, dict(pick, event_key="zero"), row, fresh, point, zero
        )
    assert not (tmp_path / "blocks/zero.pt").exists()
