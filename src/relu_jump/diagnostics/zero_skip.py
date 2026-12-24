"""Replay archived network B with a synthetic zero linear shortcut.

Identical selection keys, event times and signed mixed-block bytes establish
that adding this parameterization preserves the fixed trajectory's result.
Only authenticated archived tensors and locally derived endpoints are loaded.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch

from relu_jump.experiments.datasets import DatasetBatch


def sha(p):
    """Hash artifact bytes before interpreting archive metadata or tensors."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    """Decode JSON metadata for the zero-shortcut replay."""
    return json.loads(p.read_bytes())


def _zero_endpoints(checked, ept):
    """Add zero shortcut arrays to authenticated endpoints in a new local directory."""
    states = {}

    for step in range(300, 365):
        obj = torch.load(
            checked(f"endpoints/{step}.pt"), weights_only=True, map_location="cpu"
        )
        obj["R"] = torch.zeros((10, 64), dtype=torch.float64)

        path = ept / f"{step}.pt"
        with path.open("xb") as f:
            torch.save(obj, f)
        states[step] = (obj["U"], obj["V"], obj["A"], obj["R"], sha(path))

    return states


def _compare_records(checked, new):
    """Require matching selection identities, eta values and signed block bytes."""
    oldrecords = [
        json.loads(line) for line in checked("measurement/events.jsonl").open()
    ]

    records = [json.loads(line) for line in (new / "events.jsonl").open()]
    assert len(records) == 12

    fields: tuple[str, ...] = ("h_active", "h_inactive", "g_active", "g_inactive")
    fields += ("delta_h", "delta_g", "residual")
    worst = 0.0

    for a, b in zip(oldrecords, records, strict=True):
        assert a["event_key"] == b["event_key"] and a["exact_time"] == b["exact_time"]

        assert (
            a["event_id"] == b["event_id"]
            and a["selection_rank"] == b["selection_rank"]
        )

        m0 = a["v2"]
        m1 = b["compact"]

        assert (
            m0["matrix_status"] == m1["matrix_status"] == "checked_fp64"
            and m0["eta_f"] == m1["eta_f"]
        )

        path = checked("measurement/" + m0["compact"]["path"])
        v = torch.load(path, weights_only=True, map_location="cpu")
        w = torch.load(
            new / m1["compact"]["path"], weights_only=True, map_location="cpu"
        )

        for k in fields:
            worst = max(worst, float((v[k] - w[k]).abs().max()))
            original = v[k].contiguous().view(torch.uint8)
            replayed = w[k].contiguous().view(torch.uint8)
            assert torch.equal(original, replayed)

    return records, fields, worst


def run(baseline, scratch):
    """Replay a saved trajectory with the shortcut weights set to zero."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    from relu_jump.archive import integrity
    from relu_jump.experiments.spectral import SALT, measure_slot

    torch.set_num_threads(1)
    source = Path(integrity.__file__).resolve().parents[3]
    integrity.verify_sources(source)

    tag = "B-digits-11001"
    d = baseline / "results" / tag
    c = baseline / "claims" / tag
    done = read(c / "complete.json")
    m = read(d / "manifest.json")

    expected = "8d3f815a7b3e9206751fe711e7d508d972486a4ff7d5fa292639f1d3ad9738b3"
    assert done["binding_id"] == m["identity"]["binding_id"] == expected
    assert sha(d / "manifest.json") == done["manifest_sha256"]

    def checked(name):
        """Return an archived artifact path after matching its manifest digest."""
        p = d / name
        assert sha(p) == m["files"][name]
        return p

    p = torch.load(checked("probe.pt"), weights_only=True, map_location="cpu")
    x = p["probe_x"]
    y = p["probe_y"]
    data = DatasetBatch(x[:0], y[:0], x, y, p["probe_ids"])

    scratch.mkdir()
    ept = scratch / "zero-skip-endpoints"
    ept.mkdir()
    states = _zero_endpoints(checked, ept)

    new = scratch / "measurement"
    initial = read(checked("measurement/summary.json"))

    identity: dict = dict(dataset="digits", architecture="C", seed=11001, salt=SALT)
    identity["binding_id"] = hashlib.sha256(
        b"no-fit-zero-skip-readonly-control"
    ).hexdigest()

    obs = measure_slot(data=data, states=states, out=new, **identity)
    assert obs["counts"]["eligible"] == initial["counts"]["eligible"]
    records, fields, worst = _compare_records(checked, new)

    payload = dict(
        mode="archived_B_with_synthetic_zero_R", fit=False, official_CAL3=False
    )
    payload.update(scan=obs["counts"], matched_events=len(records))

    payload.update(
        matching_signed_blocks=len(records) * len(fields), signed_max_abs_diff=worst
    )

    (scratch / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(payload)


if __name__ == "__main__":
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
