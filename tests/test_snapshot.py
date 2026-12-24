"""Compare measurements when only the recorded source identity changes."""

import json

import pytest
from measurement_cases import paired_inputs, spectral_inputs

from relu_jump.archive.identity import encode
from relu_jump.diagnostics.cases import smoke_cases
from relu_jump.experiments import paired, spectral


@pytest.mark.parametrize("method", [paired, spectral])
def test_replay_checks_both_source_ids_and_every_measurement(tmp_path, method):
    """Replay permits only the explicitly authenticated source-ID substitution."""
    case = smoke_cases()["nonzero_residual"]
    args = paired_inputs(case) if method is paired else spectral_inputs(case)

    stored, fresh = tmp_path / "stored", tmp_path / "fresh"
    method.measure_slot(out=stored, **args)
    method.measure_slot(out=fresh, **args)

    path = stored / "summary.json"
    doc = json.loads(path.read_bytes())
    before, after = "a" * 64, doc["provenance"]["source_sha256"]
    assert before != after

    doc["provenance"]["source_sha256"] = before
    path.write_bytes(encode(doc))

    with pytest.raises(ValueError, match="mismatch"):
        method.verify_measurement(stored, fresh)
    method.verify_measurement(stored, fresh, source_ids=(before, after))

    for wrong_pair in [(before, "0" * 64), ("0" * 64, after)]:
        with pytest.raises(ValueError, match="mismatch"):
            method.verify_measurement(stored, fresh, source_ids=wrong_pair)

    doc["counts"]["selected"] += 1
    path.write_bytes(encode(doc))
    with pytest.raises(ValueError, match="mismatch"):
        method.verify_measurement(stored, fresh, source_ids=(before, after))
