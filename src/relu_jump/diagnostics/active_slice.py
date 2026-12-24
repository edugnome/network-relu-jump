"""Check the repeated singular value of the active bias–weight submatrix.

The active submatrix differs from alpha I by a matrix of rank at most one. Its
Gram matrix therefore differs from alpha² I by rank at most two, leaving at least
k - 2 singular values equal to |alpha| for k > 2.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch


def sha(path):
    """Hash an archived artifact before it is opened as structured data."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    """Decode the JSON metadata used to locate the fixed measurements."""
    return json.loads(path.read_bytes())


def _slice_result(matrix, geometry):
    """Compare the k - 2 nearest singular values with |alpha|.

    Divide the projected rows by ||(x,1)|| to recover bias derivatives. Select
    the active weights of the switching unit and apply the tolerance 1e-9 + 1e-7
    |alpha|. The comparison applies for k > 2.
    """
    alpha, rad, mask, j = geometry
    idx = [a for a, on in enumerate(mask) if on]
    k, w = len(idx), len(mask)

    off = j * (w + 1)
    block = matrix[idx, off : off + w][:, idx] / rad

    sv = torch.linalg.svdvals(block)
    errors = (sv - abs(alpha)).abs().sort().values
    need = max(k - 2, 0)
    err = errors[need - 1].item() if need else None
    tol = 1e-9 + 1e-7 * abs(alpha)

    result = dict(k=k, alpha=alpha, required=need, required_error=err, tolerance=tol)
    result["pass_nonvacuous"] = err <= tol if need else None
    return result


def _run_rows(old, mfile, bid, ref):
    """Authenticate a run and evaluate its active bias-by-switch-weight slices."""
    d = mfile.parent
    m = read(mfile)
    i = m["identity"]
    done = read(old / "claims" / d.name / "complete.json")

    assert (
        i["binding_id"] == done["binding_id"] == bid
        and sha(mfile) == done["manifest_sha256"]
    )

    def verified(name):
        """Return an artifact path only after checking its manifest digest."""
        path = d / name
        assert sha(path) == m["files"][name]
        return path

    panel = torch.load(verified("probe.pt"), weights_only=True, map_location="cpu")
    states = {}

    def endpoint(s):
        """Cache a CPU endpoint after authenticating its stored tensor file."""
        if s not in states:
            path = verified(f"endpoints/{s}.pt")
            states[s] = torch.load(path, weights_only=True, map_location="cpu")

        return states[s]

    rows = []
    for line in verified("measurement/events.jsonl").open():
        e = json.loads(line)
        v = e["v2"]
        assert v["matrix_status"] == "checked_fp64"

        path = verified("measurement/" + v["compact"]["path"])
        mat = torch.load(path, weights_only=True, map_location="cpu")
        assert torch.equal(mat["delta_h"], mat["raw_ad.delta_h"])
        seg = e["event_id"]["segment"]
        x = panel["probe_x"][panel["probe_ids"].index(seg["example"])]

        geometry = ref.ref(
            x, endpoint(seg["step_before"]), endpoint(seg["step_after"]), e, e["label"]
        )

        row = dict(cell=i["slot"]["cell_id"], seed=i["seed"], event_key=e["event_key"])
        row.update(_slice_result(mat["delta_h"], geometry))
        rows.append(row)

    return rows


def _summary(rows, bid):
    """Count nonvacuous plateau tests separately from widths below three."""
    verdict = dict(parent_binding=bid, mode="read_only_posthoc_no_fit", count=len(rows))
    verdict["not_passed"] = sum(r["pass_nonvacuous"] is False for r in rows)
    verdict["nonvacuous"] = sum(r["required"] > 0 for r in rows)

    verdict["max_required_error"] = max(
        r["required_error"] for r in rows if r["required"]
    )

    verdict["rows"] = rows

    return verdict


def run(old, target):
    """Export singular-value deviations for the 144 paired events."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    from relu_jump.archive import spectrum as ref

    assert not target.exists()
    bid = "8d3f815a7b3e9206751fe711e7d508d972486a4ff7d5fa292639f1d3ad9738b3"
    torch.set_num_threads(1)
    rows = []

    for mfile in sorted(old.glob("results/*/manifest.json")):
        rows.extend(_run_rows(old, mfile, bid, ref))

    assert (
        len(rows) == 144
        and len({(s["cell"], s["seed"], s["event_key"]) for s in rows}) == 144
    )

    verdict = _summary(rows, bid)

    with target.open("x") as f:
        json.dump(verdict, f, allow_nan=False, sort_keys=True)
        f.write("\n")
    print({k: v for k, v in verdict.items() if k != "rows"})


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
