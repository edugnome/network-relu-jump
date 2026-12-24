"""Bound eligible-event coverage using outward-rounded contraction budgets.

Interval endpoints enclose the interpolated coefficients. Positive budget sums
are then evaluated as exact rationals, distinguishing blocked, within-budget
and ambiguous events. Being within budget is necessary for numerical admission.
"""

import hashlib
import json
import math
import sys

# isort: split
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path

import torch


def sha(p):
    """Hash a stored artifact before using its manifest or tensor contents."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    """Decode JSON metadata for the archived coverage calculation."""
    return json.loads(p.read_bytes())


def outward(v, side):
    """Move each FP64 endpoint one representable value toward the chosen infinity."""
    return torch.nextafter(v, torch.full_like(v, side * math.inf))


def lower(v):
    """Round an FP64 result outward toward negative infinity."""
    return outward(v, -1)


def upper(v):
    """Round an FP64 result outward toward positive infinity."""
    return outward(v, 1)


def add(a, b):
    """Enclose elementwise sums of two lower/upper endpoint pairs."""
    return lower(a[0] + b[0]), upper(a[1] + b[1])


def mul(a, b):
    """Enclose products by the extrema of all four endpoint combinations."""
    products = torch.stack([a[i] * b[j] for i in (0, 1) for j in (0, 1)])
    return lower(products.amin(0)), upper(products.amax(0))


def value(v):
    """Represent a stored value by a singleton interval."""
    return v, v


def interp(lhs, r, t):
    """Enclose affine endpoint interpolation including subtraction rounding."""
    return add(value(lhs), mul(t, (lower(r - lhs), upper(r - lhs))))


def sum_last(ab):
    """Enclose a pairwise sum, padding odd levels with exact additive zeros."""
    a, b = ab

    while a.shape[-1] > 1:
        if a.shape[-1] % 2:
            a = torch.cat((a, torch.zeros_like(a[..., :1])), -1)
            b = torch.cat((b, torch.zeros_like(b[..., :1])), -1)

        a = lower(a[..., ::2] + a[..., 1::2])
        b = upper(b[..., ::2] + b[..., 1::2])

    return a[..., 0], b[..., 0]


def affine(W, h):
    """Enclose a bias-last affine map using pairwise interval summation."""
    return add(
        sum_last(mul((W[0][:, :-1], W[1][:, :-1]), h)), (W[0][:, -1], W[1][:, -1])
    )


def relu(a):
    """Apply the monotone ReLU map to both interval endpoints."""
    return a[0].clamp_min(0), a[1].clamp_min(0)


def abs_interval(a):
    """Enclose absolute values, assigning zero below when the interval crosses zero."""
    return torch.maximum(a[0], -a[1]).clamp_min(0), torch.maximum(-a[0], a[1])


def _contraction_ratio(Ws, a, scales, budget, u_live):
    """Form the positive path-budget ratio with exact rational endpoint arithmetic."""
    X, B, Z = scales
    gamma, live = budget
    # Endpoint values are binary64, hence exact rationals. Positive sums keep
    # coefficient-wise interval bounds valid without additional rounding.
    wk = [F(float(v)) for v in Ws.amax(1)] if u_live.any() else [F(0)] * live

    ju = max(F(X) * sum((F(w) * m for w, m in zip(r, wk)), F(0)) for r in a.tolist())
    jv = F(B) * F(a.max().item())
    return gamma * F(Z) * ju * jv * 10**11


def assessment(x, left, right, row):
    """Classify the spacing ratio using its lower and upper enclosures.

    A lower bound above one rules admission out; an upper bound at most one
    only clears this necessary spacing condition. Straddling one is ambiguous.
    """
    rho = row["geometry"]["roots"]
    assert len(rho) == 1 and rho[0]["layer"] == "V"

    t0 = rho[0]["fraction"]
    t = torch.tensor(t0, dtype=torch.float64)
    ti = (lower(t), upper(t))

    mask = row["geometry"]["branches"]
    u_live = torch.tensor(mask["u_mask"])
    v_live = torch.tensor(mask["left_v"]) | torch.tensor(mask["right_v"])
    j = rho[0]["neuron"]
    assert v_live[j]

    U, V, A = [interp(lhs, r, ti) for lhs, r in zip(left, right)]
    f = affine(U, value(x))
    h = relu(f)
    v = relu(affine(V, h))

    # The switching activation is exactly zero in the common boundary graph.
    v[0][j] = 0.0
    v[1][j] = 0.0
    z = abs_interval(affine(A, v))
    Z = [max(1, float(a.max())) for a in z]
    B = [max(1, float(a.max())) for a in h]

    X = max(1.0, x.abs().max().item())
    WA = abs_interval(V)
    AA = abs_interval(A)
    L = int(v_live.sum().item())
    q = left[2].shape[0]

    d = 64 + 4 * (L + 2 * q)
    gamma = F(d, 2**53 - d)
    ratios = []

    for side in range(2):
        Ws = WA[side][v_live, :-1][:, u_live]
        a = AA[side][:, :-1][:, v_live]
        scales = X, B[side], Z[side]
        ratios.append(_contraction_ratio(Ws, a, scales, (gamma, L), u_live))

    assert 0 <= ratios[0] <= ratios[1]
    status = "blocked" if ratios[0] > 1 else "within" if ratios[1] <= 1 else "ambiguous"
    return status, float(ratios[0]), float(ratios[1])


def one(job):
    """Authenticate one seed and assess every eligible event in its fixed hash order."""
    root, name, seed, salt, anchors = job
    base = root / "results/official" / f"{name}-{seed}"
    m = load(base / "manifest.json")

    done = load(
        root / "binding/accepted-v1/attempts" / name / str(seed) / "completed.json"
    )

    assert (
        sha(base / "manifest.json")
        == anchors[f"{name}-{seed}"]
        == done["manifest_sha256"]
    )

    files = m["files"]

    def checked(rel):
        """Return an archive path only after its file digest matches the manifest."""
        p = base / rel
        assert sha(p) == files[rel]
        return p

    xdat = torch.load(checked("probe.pt"), weights_only=True, map_location="cpu")
    xs = dict(zip(xdat["ids"], xdat["x"]))
    st = {}

    def get(n):
        """Cache a bias-last endpoint after checking its step and probe identity."""
        if n not in st:
            path = checked(f"endpoints/{n}.pt")
            ep = torch.load(path, weights_only=True, map_location="cpu")

            assert ep["identity"] == xdat["identity"] and ep["step"] == n
            st[n] = tuple(ep[z] for z in ("U", "V", "A"))

        return st[n]

    candidates = [
        json.loads(line) for line in checked("measurement/candidates.jsonl").open()
    ]
    assert len(candidates) == 2048

    eligible = [z for z in candidates if z["geometry"]["status"] == "eligible"]

    def priority(r):
        """Order eligible event keys by the original salted hash, then by key."""
        payload = salt.encode() + b"\0" + bytes.fromhex(r["event_key"])
        return hashlib.sha256(payload).hexdigest(), r["event_key"]

    eligible.sort(key=priority)

    official = {
        z["event_key"]: z
        for z in map(json.loads, checked("measurement/events.jsonl").open())
    }
    assert len(official) == 12

    rows = _assessed_rows(eligible, official, xs, get, name, seed)
    return rows, _coverage_info(rows, name, seed)


def _assessed_rows(eligible, official, xs, get, name, seed):
    """Assess all eligible events and reconcile the selected twelve with admission."""
    rows = []

    for i, c in enumerate(eligible, 1):
        seg = c["segment"]
        x = xs[seg["example"]]
        tag, lo, h = assessment(x, get(seg["step_before"]), get(seg["step_after"]), c)

        if i <= 12:
            assert c["selection_rank"] == i
            assert (tag == "within") == (official[c["event_key"]]["blocks"] is not None)
            assert tag != "ambiguous"

        row = dict(task=name, seed=seed, i=i, key=c["event_key"])
        row.update(bound_status=tag, Rlo=lo, Rhi=h)
        rows.append(row)
    return rows


def _coverage_info(rows, name, seed):
    """Count outcomes at each fixed cap, including events over budget."""
    info = dict(dataset=name, seed=seed, eligible=len(rows))
    info["first_not_ruled_out_rank"] = next(
        (r["i"] for r in rows if r["bound_status"] != "blocked"), None
    )

    for cap in [12, 24, 48, 10000]:
        sl = rows[:cap]
        info[str(cap)] = {
            k: v for k, v in sorted(Counter(r["bound_status"] for r in sl).items())
        }

    return info


def main(root, out):
    """Export interval coverage bounds for the authenticated diagnostic event pool."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    torch.set_num_threads(1)
    root = root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    v = root / "build/verified-c5/verified.json"
    assert sha(v) == "282c967a98f102b242a89ffc0f13cf6edcbcbe271d5f67a0ba09d9a48525e96a"

    anchors = load(v)["seed_manifests"]
    bind = load(root / "binding/accepted-v1/binding.json")

    assert (
        bind["binding_id"]
        == "a2d563c47e9297ac9ddc7885bbf89f2b4bbf543e0928316064d39d709de25075"
    )

    s = bind["study"]

    jobs = [
        (root, n, z, s["hash_salt"], anchors)
        for n, seeds in s["slots"].items()
        for z in seeds
    ]

    with ProcessPoolExecutor(max_workers=3) as ex:
        result = list(ex.map(one, jobs))

    allrows = [r for rs, _ in result for r in rs]
    assert len(allrows) == 2323 and len({r["key"] for r in allrows}) == 2323

    with (out / "eligibles.jsonl").open("x") as f:
        for r in allrows:
            f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")

    summary = [a for _, a in result]
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
