"""End-to-end checks use the real detector, bridge, AD blocks and metrics."""

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from relu_jump.archive.identity import digest, encode
from relu_jump.diagnostics import synthetic
from relu_jump.diagnostics.cases import CASES, smoke_cases, tensor_json
from relu_jump.diagnostics.smoke import main

# isort: split
from relu_jump.hessian.metrics import EtaObservation, cohort_verdict
from relu_jump.hessian.reference import boundary_blocks

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src/relu_jump/config/smoke.toml"


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """Persist one synthetic control run for shared end-to-end assertions."""
    out = tmp_path_factory.mktemp("runs") / "first"
    synthetic.run(CONFIG, out)
    return out


def load(out, name):
    """Read a named JSON artifact from a synthetic run directory."""
    return json.loads((out / name).read_bytes())


def measurements(smoke):
    """Index selected measurement payloads by their synthetic case names."""
    return {r["case"]: r["measurement"] for r in load(smoke, "events.json")}


def test_six_controls_and_geometric_exclusion(smoke):
    """Five of the six scanned segments qualify for ranking."""
    candidates = {r["case"]: r for r in load(smoke, "candidates.json")}
    events = {r["case"]: r for r in load(smoke, "events.json")}
    assert tuple(candidates) == CASES
    assert len(events) == 5

    two = candidates["two_internal_roots"]
    assert two["geometry"]["status"] == "multiple_roots"
    times = [r["exact_time"]["rational"] for r in two["geometry"]["roots"]]
    assert times == ["1/4", "3/4"]

    assert two["selection_rank"] is None and two["event_key"] is None
    assert sorted(r["selection_rank"] for r in events.values()) == [1, 2, 3, 4, 5]


def test_selected_event_provenance(smoke):
    """Selected IDs, namespaces and snapshot hashes agree with candidate records."""
    candidates = {r["case"]: r for r in load(smoke, "candidates.json")}
    events = {r["case"]: r for r in load(smoke, "events.json")}
    namespace = load(smoke, "manifest.json")["namespace"]

    for name, event in events.items():
        row = candidates[name]
        assert row["geometry"]["status"] == "eligible"

        assert (
            row["event_key"]
            == event["event_key"]
            == event["geometry_record"]["event_key"]
        )

        assert row["namespace"] == event["namespace"] == namespace

        for part in ("before", "after"):
            raw = (smoke / event["context"][part]).read_bytes()
            assert digest(raw) == row["provenance"][f"snapshot_{part}_sha256"]


def test_nonzero_and_zero_residual_denominators(smoke):
    """Nonzero jumps resolve an effect ratio while a zero jump leaves it undefined."""

    results = measurements(smoke)
    nonzero, zero = results[CASES[0]], results[CASES[1]]
    assert nonzero["status"] == zero["status"] == "measured"
    assert nonzero["metrics"]["eta_status"] == "resolved"
    assert nonzero["metrics"]["eta_f"] == pytest.approx(math.sqrt(0.4))

    assert nonzero["metrics"]["t1_status"] == nonzero["metrics"]["t2_status"] == "pass"
    assert all(float.fromhex(v) == 0 for v in zero["blocks"]["residual"]["float64_hex"])
    assert zero["metrics"]["eta_status"] == "undefined"
    assert zero["metrics"]["eta_f"] is None


def test_backward_cancellation_is_unresolved(smoke):
    """Cancellation leaves the selected event unresolved with empty block data."""

    cancel = measurements(smoke)[CASES[4]]
    assert cancel["status"] == "unresolved" and cancel["reason"]
    assert cancel["blocks"] is None
    assert cancel["metrics"]["eta_status"] == "unresolved"
    assert cancel["metrics"]["eta_f"] is None


def test_irrational_event_interpolates_changing_head(smoke):
    """An irrational switch interpolates the changing readout at the exact root."""
    event = next(r for r in load(smoke, "events.json") if r["case"] == CASES[3])
    irrational = event["measurement"]
    assert irrational["status"] == "measured"
    assert "radical" in event["geometry_record"]["exact_time"]

    alpha = float.fromhex(irrational["blocks"]["predicted_alpha"]["float64_hex"][0])
    assert alpha == pytest.approx((1 + math.sqrt(0.5)) / 2, abs=1e-14)
    assert irrational["metrics"]["eta_status"] == "resolved"


def test_summary_retains_all_selected_outcomes(smoke):
    """Group summaries retain measured, undefined, unresolved and excluded cases."""

    partial_group, group = load(smoke, "summary.json")["groups"]
    assert (partial_group["loss"], partial_group["label"]) == ("cross_entropy", 0)
    expected = {"scanned": 1, "eligible": 1, "selected": 1, "measured": 1}
    expected.update(eta_resolved=1, eta_undefined=0, eta_unresolved=0)
    assert partial_group["counts"] == expected

    assert (group["loss"], group["label"]) == ("cross_entropy", 1)
    expected = {"scanned": 5, "eligible": 4, "selected": 4, "measured": 3}
    expected.update(eta_resolved=2, eta_undefined=1, eta_unresolved=1)
    expected["excluded:multiple_roots"] = 1
    assert group["counts"] == expected


@pytest.fixture(scope="module")
def refused(smoke):
    """Return the selected control whose coefficient predictor refuses the event."""
    return next(
        r for r in load(smoke, "events.json") if r["case"] == "ce_predictor_refusal"
    )


@pytest.fixture(scope="module")
def direct_refused():
    """Compute physical branch blocks independently for the refused prediction."""
    x = torch.tensor([0.5], dtype=torch.float64)
    a = x.new_tensor([[q, 0] for q in [1.5, 2.5, 0.5] + [1.5] * 7])

    def ce(z):
        """Evaluate cross-entropy for the control's true class."""
        return torch.nn.functional.cross_entropy(z[None, :], torch.tensor([0]))

    return boundary_blocks(x, x.new_tensor([[0, 1]]), x.new_tensor([[1, -1]]), a, ce, 0)


def test_predictor_refusal_preserves_error(refused):
    """Predictor refusal retains its physical mismatch and exact-root audit data."""
    out = refused["measurement"]
    assert (out["status"], out["stage"]) == ("unresolved", "prediction")
    assert "alpha[0] disagrees with physical affine value" in out["reason"]

    assert out["diagnostics"]["event_key"] == refused["event_key"]
    assert out["diagnostics"]["forward_audited"]
    assert out["diagnostics"]["exact_time"] == {"rational": "1/2"}


def test_predictor_refusal_preserves_direct_sides(refused, direct_refused):
    """A failed prediction retains the differentiated branch matrices."""
    out, direct = refused["measurement"], direct_refused

    matrices = {"h_active": direct.active.h_uv, "h_inactive": direct.inactive.h_uv}
    matrices.update(g_active=direct.active.g_uv, g_inactive=direct.inactive.g_uv)
    matrices.update(
        delta_h=direct.delta_h, delta_g=direct.delta_g, residual=direct.residual
    )

    for name, matrix in matrices.items():
        assert out["blocks"][name] == tensor_json(matrix)

    predicted: tuple[str, ...] = ("predicted_alpha", "predicted_residual")
    predicted += ("predicted_h_bw", "predicted_g_bw")
    for name in predicted:
        assert out["blocks"][name] is None


def test_predictor_refusal_preserves_reference_metrics(refused, direct_refused):
    """Direct reference metrics remain available when coefficient prediction fails."""
    metrics, direct = refused["measurement"]["metrics"], direct_refused
    assert metrics["alpha"] is None
    assert metrics["t1_status"] == metrics["t2_status"] == "unresolved"
    assert metrics["eta_status"] == "resolved" and not metrics["eta"]["numerical_zero"]

    expected = (direct.residual.norm() / direct.delta_h.norm()).item()
    assert metrics["eta_f"] == pytest.approx(expected, rel=1e-13, abs=0)
    assert metrics["eta_f"] == pytest.approx(1.1857187100668819e-15, rel=1e-12, abs=0)

    assert metrics["eta"]["radius"] == pytest.approx(
        2.529893182728289e-10, rel=1e-12, abs=0
    )
    assert metrics["directed"]["update_status"] == "numerical_zero"


def test_reference_only_observation_changes_synthetic_seed_median(refused):
    """Retaining a reference-only effect can reverse the seed-median verdict."""
    metrics = refused["measurement"]["metrics"]
    seeds = list(range(101, 111))

    rows: dict[int, list[EtaObservation]] = {
        s: [{"eta_f": 0.3 if s < 109 else 0.04, "eta_status": "resolved"}]
        for s in seeds
    }

    rows[109] = [
        {"eta_f": 0.11, "eta_status": "resolved"},
        {"eta_f": None, "eta_status": "unresolved"},
    ]
    censored = cohort_verdict(seeds, rows)

    assert (censored["positive_seeds"], censored["status"]) == (9, "positive")
    rows[109][-1] = metrics
    actual = cohort_verdict(seeds, rows)
    assert (actual["positive_seeds"], actual["status"]) == (8, "negative")

    seed = actual["seeds"][8]
    assert seed["measurable"] == seed["selected"] == 2
    assert seed["median"] == (0.11 + metrics["eta_f"]) / 2


def test_predicted_or_refused_head_has_identical_preselection(smoke):
    """Changing only the readout leaves geometric IDs and selection ranks intact."""
    cases = smoke_cases()
    name = "ce_predictor_refusal"
    original = cases[name]

    head = torch.zeros_like(original.head0)
    head[0, 0] = 1

    cases[name] = replace(original, head0=head, head1=head)
    candidates, records = synthetic._scan(
        synthetic.Study.open(CONFIG), cases, synthetic._contexts(cases)
    )
    assert synthetic._measurement(cases[name], records[name])["status"] == "measured"

    for old, new in zip(load(smoke, "candidates.json"), candidates, strict=True):
        for key in ("segment", "geometry", "event_key", "selection_rank"):
            assert encode(old[key]) == encode(new[key])


def test_repeat_and_independent_replay_match_and_outputs_are_exclusive(smoke, tmp_path):
    """Repeated runs and replay match bytes while output collisions are refused."""
    second, checked = tmp_path / "second", tmp_path / "checked"
    assert main(["run", "--config", str(CONFIG), "--out", str(second)]) == 0
    assert main(["replay", "--input", str(smoke), "--out", str(checked)]) == 0
    assert load(checked, "verification.json")["status"] == "verified"

    assert (
        load(smoke, "manifest.json")["files"] == load(second, "manifest.json")["files"]
    )

    for key in ("candidates.json", "events.json", "summary.json"):
        verified = (checked / key).read_bytes()
        assert verified == (smoke / key).read_bytes() == (second / key).read_bytes()

    with pytest.raises(FileExistsError):
        synthetic.run(CONFIG, second)
    with pytest.raises(FileExistsError):
        synthetic.replay(smoke, checked)

    with pytest.raises(ValueError, match="must not alter"):
        synthetic.replay(smoke, smoke / "nested")


def test_relocated_snapshot_and_live_source_binding(smoke, tmp_path):
    """A relocated recording retains its original source checks."""
    root = tmp_path / "other-host"

    relpaths = set(load(smoke, "sources.json")) | {
        "src/relu_jump/config/smoke.toml",
        "src/relu_jump/config/protocol.md",
        "pyproject.toml",
    }

    for rel in relpaths:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    checked = tmp_path / "checked"

    synthetic.replay(smoke, checked, source_root=root)
    assert (
        load(checked, "verification.json")["namespace"]
        == load(smoke, "manifest.json")["namespace"]
    )

    bound_files = (
        "src/relu_jump/config/protocol.md",
        "src/relu_jump/config/smoke.toml",
        "pyproject.toml",
    )

    for rel in (*bound_files, "src/relu_jump/events/detection.py"):
        target = root / rel
        raw = target.read_bytes()
        target.write_bytes(raw + b"\n")

        with pytest.raises(ValueError):
            synthetic.replay(smoke, tmp_path / "rejected", source_root=root)
        target.write_bytes(raw)


@pytest.fixture
def input_bundle(smoke, tmp_path):
    """Copy a complete synthetic bundle for isolated tampering."""
    source = tmp_path / "input"
    shutil.copytree(smoke, source)
    return source


def _reject_bundle(source, out, manifest):
    """Reissue a manifest and require replay refusal before output creation."""
    (source / "manifest.json").write_bytes(encode(manifest))
    with pytest.raises(ValueError):
        synthetic.replay(source, out)
    assert not out.exists()


def _replace_bundle_file(source, manifest, key, raw):
    """Replace bundle bytes and update their manifest digest."""
    (source / key).write_bytes(raw)
    manifest["files"][key] = digest(raw)


def test_replay_rejects_missing_endpoint_even_with_reissued_index(
    input_bundle, tmp_path
):
    """Replay requires every endpoint listed in the original sample."""

    manifest = load(input_bundle, "manifest.json")
    key = "contexts/backward_cancellation/after.json"
    (input_bundle / key).unlink()
    del manifest["files"][key]
    _reject_bundle(input_bundle, tmp_path / "result", manifest)


@pytest.mark.parametrize("what", ["phase", "runtime", "namespace"])
def test_replay_rejects_changed_identity(input_bundle, tmp_path, what):
    """Changed phase, runtime or namespace is rejected even with a new digest."""
    manifest = load(input_bundle, "manifest.json")

    if what == "namespace":
        manifest[what] = "e" * 64
    elif what == "phase":
        manifest["identity"][what] = "confirm"

    else:
        manifest["identity"]["runtime"]["torch_version"] = "other"
    if what != "namespace":
        manifest["namespace"] = digest(encode(manifest["identity"]))
    _reject_bundle(input_bundle, tmp_path / "result", manifest)


@pytest.mark.parametrize("what", ["head", "label", "loss"])
def test_replay_rejects_changed_primary_data(input_bundle, tmp_path, what):
    """Rehashed readout, label or loss changes invalidate the primary context."""
    manifest = load(input_bundle, "manifest.json")
    part = "after.json" if what == "head" else "example.json"
    key = "contexts/irrational_changing_head/" + part

    obj = load(input_bundle, key)

    if what == "head":
        obj["head"]["float64_hex"][0] = (1.0).hex()
    elif what == "loss":
        obj["loss"] = "mean_squared_error"

    else:
        obj["label"] = 0
    _replace_bundle_file(input_bundle, manifest, key, encode(obj))
    _reject_bundle(input_bundle, tmp_path / "result", manifest)


def test_replay_rejects_changed_candidate_mask(input_bundle, tmp_path):
    """Replay detects an altered candidate mask after rehashing."""
    manifest = load(input_bundle, "manifest.json")
    rows = load(input_bundle, "candidates.json")
    rows[0]["geometry"]["branches"]["left_v"][0] = True

    _replace_bundle_file(input_bundle, manifest, "candidates.json", encode(rows))
    _reject_bundle(input_bundle, tmp_path / "result", manifest)


def _change_event(row, what):
    """Alter an event mask, rank, signed entry or reported effect ratio."""
    if what == "mask":
        row["geometry_record"]["branches"]["u_mask"][0] = False
    elif what == "rank":
        row["selection_rank"] = 10

    elif what == "signed":
        row["measurement"]["blocks"]["h_active"]["float64_hex"][-1] = (-0.25).hex()
    else:
        row["measurement"]["metrics"]["eta_f"] = 0.123


@pytest.mark.parametrize("what", ["mask", "rank", "metric", "signed", "unsealed"])
def test_replay_rejects_changed_measurement(input_bundle, tmp_path, what):
    """Replay rejects changed event semantics with or without a reissued digest."""
    manifest = load(input_bundle, "manifest.json")
    key = "events.json"
    rows = load(input_bundle, key)

    _change_event(rows[0], what)

    raw = encode(rows)
    (input_bundle / key).write_bytes(raw)
    if what != "unsealed":
        manifest["files"][key] = digest(raw)
    _reject_bundle(input_bundle, tmp_path / "result", manifest)


@pytest.mark.parametrize(
    "key",
    ["summary.json", "config.toml", "protocol.md", "sources.json", "pyproject.toml"],
)
def test_replay_rejects_changed_provenance(input_bundle, tmp_path, key):
    """Rehashing altered summaries, configuration or source records fails replay."""

    manifest = load(input_bundle, "manifest.json")
    raw = (input_bundle / key).read_bytes() + b"\n"
    _replace_bundle_file(input_bundle, manifest, key, raw)
    _reject_bundle(input_bundle, tmp_path / "result", manifest)
