"""Report residual and bias/weight spectral deviations for direct blocks.

For E = M - M_G, the residual target has k singular values |alpha| ||(x,1)||
and zeros elsewhere. Divide the switching unit's weight columns of M by
||(x,1)|| to recover the bias rows. Compare the k-2 singular values closest
to |alpha| when k > 2. The recorded fields are t1 and t2, respectively.

A separate Decimal calculation reconstructs the root and cross-entropy
coefficient from the endpoints. Errors are absolute. File digests are checked
against caller-supplied manifests before decoding each tensor.
"""

import hashlib
import io
import json
import sys

# isort: split
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from pathlib import Path

import torch


def sha(p):
    """Compute the digest of a recorded file for comparison with its manifest."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    """Parse JSON bytes; their provenance must be established by the caller."""
    return json.loads(p.read_bytes())


def dq(s):
    """Convert a rational string to Decimal at the current arithmetic precision."""
    q = F(s)
    return D(q.numerator) / D(q.denominator)


def interpolate(a, b, t):
    """Interpolate endpoint matrices in Decimal from their exact binary64 values."""
    result = []

    for lhs, rhs in zip(a.tolist(), b.tolist(), strict=True):
        start = [D.from_float(float(v)) for v in lhs]
        stop = [D.from_float(float(v)) for v in rhs]
        result.append([v + (w - v) * t for v, w in zip(start, stop, strict=True)])

    return result


def affine(w, x):
    """Evaluate affine rows with the final column interpreted as the bias."""
    return [
        row[-1] + sum((v * xx for v, xx in zip(row[:-1], x, strict=True)), D(0))
        for row in w
    ]


def _reference_at_root(x, lo, hi, rec, label):
    """Evaluate the endpoint-derived CE coefficient at the exact recorded root.

    Interpolate all affine matrices in Decimal, treating each final column as bias.
    Require the switching preactivation to be below 1e-70 in magnitude, set it to
    zero for the common logits, and verify k against the reconstructed active mask.
    Return alpha, augmented-input radius, mask and switching neuron as physical data.
    """
    ev = rec["exact_time"]

    if "rational" in ev:
        t = dq(ev["rational"])
    else:
        t = dq(ev["center"]) + D(ev["side"]) * dq(ev["radical"]).sqrt()

    u, v, a = [interpolate(lo[k], hi[k], t) for k in ("U", "V", "A")]
    xx = [D.from_float(s) for s in x.tolist()]
    pre = affine(u, xx)
    h = [max(D(0), q) for q in pre]

    ss = affine(v, h)
    j = rec["event_id"]["neuron"]
    assert abs(ss[j]) < D("1e-70")
    ss[j] = D(0)

    # The selected preactivation vanishes at the common root. Stable logit
    # contrasts yield d(CE)/d(s_j) without subtracting nearly equal probabilities.
    z = affine(a, [max(D(0), q) for q in ss])
    p = [(v - max(z)).exp() for v in z]
    alpha = sum((q * (row[j] - a[label][j]) for row, q in zip(a, p)), D(0)) / sum(p)
    rad = sum((q * q for q in xx), D(1)).sqrt()

    assert rec["k"] == sum(q > 0 for q in h)

    return float(alpha), float(rad), [v > 0 for v in h], j


def ref(x, lo, hi, rec, label):
    """Return alpha, ||(x,1)||, the active U mask and the switching neuron index.

    Alpha is the cross-entropy derivative with respect to the switching output;
    the mask selects the k active first-layer neurons. Reconstruct from endpoint
    binary64 values using 100-digit Decimal arithmetic. This reference is distinct
    from an outward-rounded accuracy certificate.
    """

    with localcontext() as ctx:
        ctx.prec = 100

        return _reference_at_root(x, lo, hi, rec, label)


def _load_tensor(p, files, name):
    """Authenticate the exact tensor bytes before CPU weights-only deserialization."""
    raw = (p / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == files[name], "tensor digest mismatch"
    return torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")


def _empty_statistics():
    """Initialize per-cell direct-block counts and absolute spectral error extrema."""
    stat: dict = dict(direct_count=0, skipped_not_direct=0, smallest_level=None)
    stat.update(largest_signed_residual_F=0.0, largest_t1_sigma_abs_deviation=0.0)
    stat.update(largest_guaranteed_t2_sigma_abs_deviation=0.0, nonvacuous_T2=0)
    stat.update(smallest_k=None, largest_k=None)

    return stat


def _spectral_errors(arc, reference):
    """Return k, the target level and three absolute discrepancies.

    Compare E with alpha * ||(x,1)|| on the active coordinates and check its
    singular values. For M, divide the switching unit's weight columns by
    ||(x,1)|| to recover the bias rows. For k > 2 report the largest deviation
    among the k - 2 singular values closest to |alpha|. Smaller slices contribute
    zero error and are counted separately.
    """
    alpha, rad, mu, j = reference
    E, H = arc["residual"], arc["delta_h"]
    k, width = sum(mu), len(mu)
    want = torch.zeros_like(E)

    for ii, on in enumerate(mu):
        if on:
            want[ii, j * (width + 1) + ii] = rad * alpha

    level = abs(rad * alpha)

    sv = torch.linalg.svdvals(E)
    errs = [abs(float(v) - (level if r < k else 0.0)) for r, v in enumerate(sv)]
    required = max(0, k - 2)

    block = H[:, j * (width + 1) : j * (width + 1) + width] / rad
    slice_sv = torch.linalg.svdvals(block)
    rank_err = 0

    if required:
        rank_err = (slice_sv - abs(alpha)).abs().sort().values[required - 1].item()

    return k, level, (E - want).norm().item(), max(errs), rank_err


def _accumulate(stat, observation):
    """Add a direct observation to error extrema and active-neuron count ranges."""
    k, level, signed_error, t1_error, t2_error = observation
    stat["direct_count"] += 1
    stat["nonvacuous_T2"] += int(max(0, k - 2) > 0)

    stat["smallest_k"] = min(k, k if stat["smallest_k"] is None else stat["smallest_k"])
    stat["largest_k"] = max(k, k if stat["largest_k"] is None else stat["largest_k"])
    old_level = stat["smallest_level"]
    stat["smallest_level"] = min(level, level if old_level is None else old_level)

    stat["largest_signed_residual_F"] = max(
        stat["largest_signed_residual_F"], signed_error
    )

    key = "largest_t1_sigma_abs_deviation"
    stat[key] = max(stat[key], t1_error)
    key = "largest_guaranteed_t2_sigma_abs_deviation"
    stat[key] = max(stat[key], t2_error)


def _audit_run(p, manifest, stat):
    """Audit authenticated direct blocks against endpoint-derived Decimal references."""
    files = manifest["files"]
    probes = _load_tensor(p, files, "probe.pt")
    ids = probes["probe_ids"]
    states = {}

    def endpoint(k):
        """Cache each endpoint only after its file digest has been checked."""
        if k not in states:
            states[k] = _load_tensor(p, files, f"endpoints/{k}.pt")

        return states[k]

    evp = "measurement/events.jsonl"
    raw = (p / evp).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == files[evp]

    for row in map(json.loads, raw.splitlines()):
        new = row["compact"] if "compact" in row else row["v2"]

        if new["matrix_status"] != "checked_fp64":
            stat["skipped_not_direct"] += 1
            continue

        arc = _load_tensor(p, files, "measurement/" + new["compact"]["path"])
        segment = row["event_id"]["segment"]
        xx = probes["probe_x"][ids.index(segment["example"])]
        lo, hi = endpoint(segment["step_before"]), endpoint(segment["step_after"])
        reference = ref(xx, lo, hi, row, row["label"])

        _accumulate(stat, _spectral_errors(arc, reference))


def main(root, out):
    """Summarize absolute errors for directly differentiated blocks in four cells.

    Supply verified manifests and run with assertions enabled. Each tensor file
    is checked against its manifest before loading.
    """
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    torch.set_num_threads(1)
    result: dict[str, dict] = {}

    for p in sorted((root / "results").glob("*-*-*")):
        if not (p / "manifest.json").is_file():
            continue

        manifest = read(p / "manifest.json")
        ident = manifest["identity"]
        name = ident["architecture"] + "/" + ident["dataset"]
        stat = result.setdefault(name, _empty_statistics())
        _audit_run(p, manifest, stat)

    assert len(result) == 4
    out.parent.mkdir(exist_ok=True, parents=True)

    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")

    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
