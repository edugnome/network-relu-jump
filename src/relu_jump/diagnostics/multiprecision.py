"""Enclose cross-entropy jump norms at an exact ReLU root.

Scalar contractions give the norms of M, M_G and E = M - M_G, stored under H, G
and E. Use the binary64 endpoints as exact inputs. Check the 60- and 100-digit
estimates against intervals computed at 50 decimal digits.

The calculation covers all 240 diagnostic events, including those with unresolved
full blocks. Finite differences check selected entries. A separate FP64 graph
supplies the signed bias–weight blocks.
"""

import argparse
import os
import sys

# isort: split
import dataclasses
import hashlib
import json
import struct

# isort: split
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import mpmath  # type: ignore[import-untyped]
import torch
import torch.nn.functional as TF
from mpmath import iv, mp  # type: ignore[import-untyped]

BINDING = "a2d563c47e9297ac9ddc7885bbf89f2b4bbf543e0928316064d39d709de25075"
ANCHORS = "282c967a98f102b242a89ffc0f13cf6edcbcbe271d5f67a0ba09d9a48525e96a"

# Fixed before MP results: first (seed, selection_rank) per task and admission class.
WITNESSES = {
    "9018a4cb2c532e4770ca7204cf0ce5937f44053d77c171c4036e647b514befd3",
    "50dde925e59aa7cecf0983d00243d998551e7db2bb3ff9dec6e5415181d9cc7f",
}

WITNESSES |= {
    "0f4c60043d0dd664f8bc37947dd333a749ebeac20464435d928689fd4811963e",
    "7f7a47dd2b0b6733b11b71495a902fa102543984782bdd8e8f0f051beda6371c",
}


def file_sha(p):
    """Hash stored bytes before interpreting an archived artifact."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rd(p):
    """Decode JSON metadata for the multiprecision audit."""
    return json.loads(p.read_bytes())


def arrays_sha(*tensors):
    """Hash CPU FP64 arrays with explicit shapes and little-endian binary values."""
    h = hashlib.sha256()

    for t in tensors:
        assert t.dtype == torch.float64 and t.device.type == "cpu"
        h.update(json.dumps(["<f8", list(t.shape)]).encode() + b"\0")
        h.update(struct.pack(f"<{t.numel()}d", *t.flatten().tolist()))

    return h.hexdigest()


def dot(u, v):
    """Contract equal-length vectors in their existing arithmetic context."""
    return sum((a * b for a, b in zip(u, v, strict=True)), 0)


def affine(M, x):
    """Apply matrix rows to an already bias-augmented input vector."""
    return [dot(w, x) for w in M]


def nstr(x, n=22):
    """Format a point estimate with a specified number of significant digits."""
    return mp.nstr(x, n)


def frac(q, ctx):
    """Convert a rational into the selected point or interval arithmetic context."""
    q = F(q)
    return ctx.mpf(q.numerator) / ctx.mpf(q.denominator)


def certify_quadratic(x, left, right, rec):
    """Certify the gate-j polynomial and crossing sign with exact rationals."""
    x = [F(v) for v in x] + [F(1)]
    u, v, _ = left
    uu, vv, _ = right

    j = rec["event_id"]["neuron"]
    b = rec["branches"]

    w = [F(y) for y in v[j]]
    ww = [F(y) for y in vv[j]]
    c0, c1, c2 = w[-1], ww[-1] - w[-1], F(0)

    for i, on in enumerate(b["u_mask"]):
        if on:
            h0 = dot([F(y) for y in u[i]], x)
            dh = dot([F(y) for y in uu[i]], x) - h0
            dw = ww[i] - w[i]

            c0 += w[i] * h0
            c1 += dw * h0 + w[i] * dh
            c2 += dw * dh

    t = rec["exact_time"]
    if "rational" in t:
        a = F(t["rational"])
        assert c0 + c1 * a + c2 * a * a == 0

        slope = c1 + 2 * c2 * a
    else:
        a, d, s = F(t["center"]), F(t["radical"]), t["side"]

        assert s in (-1, 1) and d > 0 and c2

        assert c1 + 2 * c2 * a == 0

        assert c0 + c1 * a + c2 * (a * a + d) == 0

        slope = c2 * s  # derivative divided by positive 2 sqrt(d)

    assert (
        bool(slope) and (slope > 0) == b["right_v"][j] and (slope < 0) == b["left_v"][j]
    )

    assert rec["direction"] == (
        "inactive-to-active" if slope > 0 else "active-to-inactive"
    )


def _interpolate(ctx, left, right, t):
    """Interpolate every bias-last layer in the supplied arithmetic context."""
    layers = []

    for L, R in zip(left, right, strict=True):
        rows = []

        for r, s in zip(L, R, strict=True):
            values = [
                ctx.mpf(a) + (ctx.mpf(b) - ctx.mpf(a)) * t
                for a, b in zip(r, s, strict=True)
            ]

            rows.append(values)

        layers.append(rows)

    return layers


def _event_time(rec, ctx):
    """Evaluate the archived algebraic root and verify its binary64 rounding."""
    value = rec["exact_time"]

    if "rational" in value:
        t = frac(value["rational"], ctx)
    else:
        root = ctx.sqrt(frac(value["radical"], ctx))
        t = frac(value["center"], ctx) + value["side"] * root

    assert 0 < t < 1
    # Converting an interval directly to float rounds down. Both endpoints
    # must round to the same recorded binary64 coordinate.
    endpoints = [mp.make_mpf(v) for v in t._mpi_] if ctx is iv else [t]
    for val in endpoints:
        assert float(val) == rec["event_id"]["fraction"]
    return t


def _forward(ctx, x, layers, rec, j):
    """Validate gate signs and evaluate logits with the exact switch at zero."""
    U, V, A = layers
    bm = rec["branches"]
    mu = bm["u_mask"]
    f = affine(U, x)

    assert all((a > 0 if on else a < 0) for a, on in zip(f, mu, strict=True))
    hb = [a if on else ctx.mpf(0) for a, on in zip(f, mu, strict=True)] + [ctx.mpf(1)]
    s = affine(V, hb)
    minus = [b and k != j for k, b in enumerate(bm["left_v"])]

    for k in range(len(V)):
        if k != j:
            assert bm["right_v"][k] == bm["left_v"][k]
            assert s[k] > 0 if minus[k] else s[k] < 0

    # The polynomial vanishes exactly. Interval evaluation must include zero.
    if ctx is iv:
        assert 0 in s[j]
    else:
        assert abs(s[j]) < ctx.mpf(10) ** (-ctx.dps + 12)

    hidden = [a if on else ctx.mpf(0) for a, on in zip(s, minus, strict=True)]
    z = affine(A, hidden + [ctx.mpf(1)])
    return hb, minus, z, s[j]


def _loss_terms(ctx, z, A, j, label):
    """Compute CE probabilities, sensitivity alpha and readout contraction with Kc."""
    shift = max(z)
    ep = [ctx.exp(a - shift) for a in z]
    tot = sum(ep)
    p = [e / tot for e in ep]

    c = [row[j] for row in A]
    ctr = dot(p, c)
    grad = [q - int(i == label) for i, q in enumerate(p)]
    alpha = dot(grad, c)

    # Only the Hessian-vector product Kc enters the curvature contraction.
    kc = [pi * (ci - ctr) for pi, ci in zip(p, c, strict=True)]
    ct = [dot(col, kc) for col in list(zip(*A))[:-1]]
    return p, c, grad, alpha, ct


def _curvature_rows(ctx, V, mu, minus, j, ct):
    """Factor out the input and activation vectors from each mixed GGN entry."""
    v = len(V)
    nu = [V[j][i] if on else ctx.mpf(0) for i, on in enumerate(mu)]

    u = [
        sum(V[k][i] * ct[k] for k in range(v) if minus[k]) if on else 0
        for i, on in enumerate(mu)
    ]

    q = []

    for i, normal in enumerate(nu):
        row = [
            u[i] + ct[j] * normal if k == j else normal * ct[k] if minus[k] else 0
            for k in range(v)
        ]

        q.append(row)
    return q


def _jump_norms(ctx, x, hb, mu, alpha, q, j):
    """Evaluate ||H||² = ||G||² + 2<G,E> + ||E||² before taking square roots."""
    X = dot(x, x)
    B = dot(hb, hb)
    kact = sum(mu)

    # E uses the matching weight in row j for each active input; the bias is excluded.
    g2 = X * B * sum(dot(row, row) for row in q)
    e2 = X * kact * alpha**2
    ge = X * alpha * sum(q[i][j] * hb[i] for i in range(len(q)) if mu[i])
    h2 = g2 + 2 * ge + e2
    assert h2 > 0, "effect undefined or not certified by this precision"

    hnorm = ctx.sqrt(h2)
    enorm = abs(alpha) * ctx.sqrt(X * kact)
    result = dict(eta=enorm / hnorm, e=enorm, h=hnorm)
    result.update(g=ctx.sqrt(g2), ge=ge, alpha=alpha)
    return result, X, kact, (g2 + 2 * abs(ge) + e2) / h2


def calc(ctx, x0, left, right, rec, label):
    """Compute active-minus-inactive jump norms in point or interval arithmetic."""
    t = _event_time(rec, ctx)
    U, V, A = _interpolate(ctx, left, right, t)
    j = rec["event_id"]["neuron"]
    mu = rec["branches"]["u_mask"]

    x = [ctx.mpf(a) for a in x0] + [ctx.mpf(1)]
    hb, minus, z, gate = _forward(ctx, x, (U, V, A), rec, j)
    p, c, grad, alpha, ct = _loss_terms(ctx, z, A, j, label)
    q = _curvature_rows(ctx, V, mu, minus, j, ct)

    result, X, kact, condition = _jump_norms(ctx, x, hb, mu, alpha, q, j)
    path = sum(abs(a * b) for a, b in zip(grad, c, strict=True))
    result.update(alpha_path=path, k=kact, cond_h2=condition)
    result.update(gate_resid=gate, t=t, X=X)

    result.update(U=U, V=V, A=A, x=x, mu=mu, minus=minus)
    result.update(hb=hb, z=z, p=p, j=j, q=q, label=label)
    return result


def bracket(ivalue, places=62):
    """Round binary interval endpoints outward onto a decimal grid."""

    def one(t, upper):
        """Round one binary interval endpoint outward to a fixed decimal grid."""
        sign, mant, exp, _ = t
        n = F((-1) ** sign * mant) * F(2) ** exp * 10**places

        a = (
            -((-n.numerator) // n.denominator)
            if upper
            else n.numerator // n.denominator
        )

        sn = "-" if a < 0 else ""
        a = abs(a)
        return f"{sn}{a // 10**places}.{a % 10**places:0{places}d}"

    return [one(v, i == 1) for i, v in enumerate(ivalue._mpi_)]


def _fd_coordinates(B):
    """Choose signed physical coordinates spanning switch, bias and inactive cases."""
    U, x = B["U"], B["x"]
    mu, minus = B["mu"], B["minus"]
    j = B["j"]

    i = mu.index(True)
    k = minus.index(True)

    r = max(range(len(x) - 1), key=lambda t: abs(x[t]))

    coords = [
        ("Ubias.Vj_weight", i, len(x) - 1, j, i, 1),
        ("Uweight.Vj_weight.flipped", i, r, j, i, -1),
        ("Uweight.Vj_bias", i, r, j, len(U), 1),
    ]

    coords += [
        ("Ubias.Vother_weight", i, len(x) - 1, k, i, 1),
        ("Uweight.Vother_bias.flipped", i, r, k, len(U), -1),
    ]

    if False in mu:
        coords.append(("inactiveU.Vj_weight", mu.index(False), r, j, i, 1))

    return coords


def _fd_side(B, coord, active):
    """Compare one physical branch entry with four-point differences at four steps."""
    U, V, A, x = B["U"], B["V"], B["A"], B["x"]
    mu, minus = B["mu"], B["minus"]
    j, y, p, hb = B["j"], B["label"], B["p"], B["hb"]

    tag, i, r, k, col, sgn = coord

    def loss(z):
        """Evaluate stable high-precision CE for the fixed target class."""
        M = max(z)
        return M - z[y] + mp.log(sum(mp.exp(a - M) for a in z))

    ds = ["1e-4", "1e-8", "1e-14", "1e-20"]

    mask = minus[:]
    mask[j] = active

    def full(u, v):
        """Perturb U,V coordinates while retaining their bilinear interaction."""
        M = U[:]
        M[i] = U[i][:]
        M[i][r] += sgn * u

        N = V[:]
        N[k] = V[k][:]
        N[k][col] += v

        hs = [a * on for a, on in zip(affine(M, x), mu)] + [1]
        ss = [a * on for a, on in zip(affine(N, hs), mask)] + [1]
        return affine(A, ss)

    z0 = full(0, 0)
    assert max(abs(z - zz) for z, zz in zip(z0, B["z"])) < mp.mpf("1e-87")

    ju = []

    for a in A:
        value = (
            sgn * x[r] * mu[i] * sum(a[t] * V[t][i] for t, on in enumerate(mask) if on)
        )
        ju.append(value)

    jv = [a[k] * mask[k] * hb[col] for a in A]
    mean = dot(p, jv)
    G = dot(ju, [pr * (dv - mean) for pr, dv in zip(p, jv)])

    grad = [pi - int(a == y) for a, pi in enumerate(p)]
    E = sgn * x[r] * mu[i] * mask[k] * (col == i) * dot(grad, [a[k] for a in A])
    H = G + E

    sweep = []

    for st in ds:
        d = mp.mpf(st)
        up, um, vp, vm = full(d, 0), full(-d, 0), full(0, d), full(0, -d)
        au = [(a - b) / (2 * d) for a, b in zip(up, um)]
        av = [(a - b) / (2 * d) for a, b in zip(vp, vm)]

        jerr = max(
            max(abs(a - b) for a, b in zip(au, ju)),
            max(abs(a - b) for a, b in zip(av, jv)),
        )

        hv = 0
        gv = 0

        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            hv += a * b * loss(full(a * d, b * d))
            surrogate = [z + d * (a * uu + b * vv) for z, uu, vv in zip(z0, au, av)]
            gv += a * b * loss(surrogate)

        hf = hv / (4 * d * d)
        gf = gv / (4 * d * d)
        entry = dict(delta=st, H_fd=nstr(hf, 48), G_fd=nstr(gf, 48))
        entry.update(abs_H=nstr(abs(hf - H)), abs_G=nstr(abs(gf - G)), abs_J=nstr(jerr))

        sweep.append(entry)

    assert max(abs(hf - H), abs(gf - G)) < mp.mpf("1e-34") and jerr < mp.mpf("1e-70")

    return dict(H=nstr(H, 46), G=nstr(G, 46), sweep=sweep), (hf, gf)


def _fd_coordinate(B, coord):
    """Compare signed branch differences with the contracted jump entry."""
    x, mu, hb, j = B["x"], B["mu"], B["hb"], B["j"]

    tag, i, r, k, col, sgn = coord
    both, saved_fd = {}, {}

    for active in (False, True):
        branch, saved = _fd_side(B, coord, active)
        saved_fd[active] = saved
        both["active" if active else "inactive"] = branch

    dh = saved_fd[True][0] - saved_fd[False][0]
    dg = saved_fd[True][1] - saved_fd[False][1]

    fast_g = sgn * x[r] * B["q"][i][k] * hb[col]
    fast_e = sgn * x[r] * mu[i] * (k == j and col == i) * B["alpha"]
    derr = max(abs(dg - fast_g), abs(dh - fast_g - fast_e), abs(dh - dg - fast_e))
    assert derr < mp.mpf("2e-34")

    result = dict(tag=tag, U=[i, r], V=[k, col])
    result.update(sign_U=sgn, **both, jump_H_fd=nstr(dh, 43))

    result.update(
        jump_G_fd=nstr(dg, 43),
        jump_E_fast=nstr(fast_e, 43),
        max_jump_abs_error=nstr(derr),
    )

    return result


def fd_check(B, rec):
    """Compare jump entries with four-point differences of physical branch losses.

    G uses a separable affine-logit surrogate whose first derivatives are measured
    by physical perturbations. Its truncation error is distinct from MP rounding.
    """

    return [_fd_coordinate(B, coord) for coord in _fd_coordinates(B)]


def ad64(B):
    """Differentiate the physical bias rows in a separate FP64 calculation.

    At fixed x each bias derivative determines its full first-layer row by
    multiplication with [x;1]. Subtract the two branch results to form the jumps.
    Near cancellation, rounding errors in either branch can dominate the
    difference.
    """

    def ten(M):
        """Construct CPU tensors from the floating-point coefficients."""
        return torch.tensor(M, dtype=torch.float64, device="cpu")

    def mat(M):
        """Round a high-precision row-oriented matrix once to CPU FP64."""
        return ten([[float(a) for a in row] for row in M])

    V = mat(B["V"])
    A = mat(B["A"])

    hb = ten([float(h) for h in B["hb"]])
    z = ten([float(v) for v in B["z"]])

    mu = ten(B["mu"])
    y = torch.tensor([B["label"]])
    j = B["j"]

    def ce(zz):
        """Evaluate CE for the fixed target at an FP64 logit vector."""
        return TF.cross_entropy(zz.unsqueeze(0), y)

    K = torch.func.hessian(ce)(z)

    branches = []

    for active in (False, True):
        mask = B["minus"][:]
        mask[j] = active
        mask = ten(mask)

        def logits(u, v):
            """Retain physical bilinear U,V terms in a bias-offset branch graph."""
            dh = mu * u

            return z + A[:, :-1] @ (
                mask * (V[:, :-1] @ dh + v[:, :-1] @ (hb[:-1] + dh) + v[:, -1])
            )

        def L(u, v):
            """Evaluate CE on the physical mixed-perturbation graph."""
            return ce(logits(u, v))

        u = torch.zeros_like(mu)
        v = torch.zeros_like(V)

        H = torch.func.jacfwd(torch.func.grad(L, argnums=1), argnums=0)(u, v).movedim(
            -1, 0
        )

        JU, JV = torch.func.jacrev(logits, argnums=(0, 1))(u, v)
        G = (JU.T @ K @ JV.flatten(1)).reshape_as(H)
        branches.append((H, G))

    H = branches[1][0] - branches[0][0]
    G = branches[1][1] - branches[0][1]
    E = H - G

    xnorm = float(mp.sqrt(B["X"]))
    hn = torch.linalg.vector_norm(H).item()
    en = torch.linalg.vector_norm(E).item()
    eta = en / hn
    # Signed comparison of all bias-by-V entries; converted once from high precision.
    # Delta_H is constructed independently of compressed AD. Errors below compare rounded references.

    g = mat(B["q"])[:, :, None] * hb[None, None, :]
    e = torch.zeros_like(g)

    for i, on in enumerate(B["mu"]):
        if on:
            e[i, j, i] = float(B["alpha"])

    result = dict(
        eta=eta,
        abs_eta=nstr(abs(mp.mpf(eta) - B["eta"])),
        abs_H=nstr(abs(mp.mpf(xnorm * hn) - B["h"])),
    )

    result.update(
        abs_E=nstr(abs(mp.mpf(xnorm * en) - B["e"])),
        signed_H_diff_F=xnorm * torch.linalg.vector_norm(H - (g + e)).item(),
        signed_G_diff_F=xnorm * torch.linalg.vector_norm(G - g).item(),
    )

    result.update(signed_E_diff_F=xnorm * torch.linalg.vector_norm(E - e).item())

    return result


@dataclasses.dataclass
class _Run:
    """Track archive coverage, event uniqueness and fixed witnesses."""

    checked: dict

    counts: Counter = dataclasses.field(default_factory=Counter)
    seen: set = dataclasses.field(default_factory=set)
    witnesses: set = dataclasses.field(default_factory=set)
    manifest_shas: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _Seed:
    """Hold one authenticated seed and lazily decoded endpoint arrays."""

    name: str
    seed: int
    path: Path

    manifest: dict
    scope: dict
    identity: dict

    probe: dict
    states: dict
    endpoints: dict = dataclasses.field(default_factory=dict)

    def state(self, step, counts):
        """Cache endpoint tensors and lists after verifying step and array IDs."""
        if step not in self.endpoints:
            rel = self.manifest["outputs"]["endpoints"][str(step)]
            ep = torch.load(self.path / rel, map_location="cpu", weights_only=True)
            tensors = [ep[s] for s in "UVA"]

            assert ep["identity"] == self.identity and ep["step"] == step
            assert arrays_sha(*tensors) == self.states[step]["uv_head_sha256"]

            assert self.manifest["files"][rel] == self.states[step]["checkpoint_sha256"]
            self.endpoints[step] = (tensors, [a.tolist() for a in tensors])
            counts["distinct_endpoints_loaded"] += 1

        return self.endpoints[step]


def _load_seed(root, name, seed, run):
    """Authenticate the entire seed archive before deserializing CPU tensors."""

    ident = dict(binding_id=BINDING, cohort=name, seed=seed)
    sid = f"{name}-{seed}"
    p = root / "results/official" / sid

    m = rd(p / "manifest.json")
    co = rd(root / "binding/accepted-v1/attempts" / name / str(seed) / "completed.json")

    ms = file_sha(p / "manifest.json")
    run.manifest_shas[sid] = ms

    assert run.checked["seed_manifests"][sid] == ms == co["manifest_sha256"] and all(
        m[a] == v == co[a] for a, v in ident.items()
    )

    assert (root / "binding/accepted-v1" / co["output"]).resolve() == p.resolve()

    outfiles = m["outputs"]

    assert {
        str(f.relative_to(p))
        for f in p.rglob("*")
        if f.is_file() and f != p / "manifest.json"
    } == set(m["files"])

    assert all(file_sha(p / k) == v for k, v in m["files"].items())
    run.counts["files"] += 1 + len(m["files"])

    sp = outfiles["scope"]
    scope = rd(p / sp)

    assert (
        scope["orientation"] == "active-minus-inactive"
        and scope["loss"] == "cross_entropy"
        and scope["provenance"] == m["provenance"]
    )

    ss = {s["step"]: s for s in scope["states"]}

    coords = scope["coordinates"]
    assert coords["flatten"] == "row-major-bias-last"

    for a in "uv":
        n, d = coords[a + "_shape"]

        assert coords[a + "_bias"] == list(range(d - 1, n * d, d)) and coords[
            a + "_weights"
        ] == [i for i in range(n * d) if i % d != d - 1]

    probe = torch.load(p / outfiles["probe"], map_location="cpu", weights_only=True)

    assert probe["identity"] == ident and list(probe["ids"]) == [
        q["example"] for q in scope["probe"]
    ]

    for i, q in enumerate(scope["probe"]):
        assert (
            arrays_sha(probe["x"][i]) == q["x_sha256"]
            and probe["y"][i].item() == q["label"]
        )

    return _Seed(name, seed, p, m, scope, ident, probe, ss)


def _check_event(source, run, rank, row):
    """Validate a selected record and recover its input and changing endpoint arrays."""
    rec = row["record"]
    eid = rec["event_id"]
    seg = eid["segment"]
    key = row["event_key"]

    which = source.probe["ids"].index(seg["example"])
    y = row["label"]
    x = source.probe["x"][which]

    actual: tuple = (row["scope_sha256"], seg["dataset"], seg["seed"], seg["split"])
    actual += (row["selection_rank"], row["loss"], y)

    scope_sha = source.manifest["files"][source.manifest["outputs"]["scope"]]
    expected: tuple = (scope_sha, source.name, source.seed, "test")
    expected += (rank, "cross_entropy", source.probe["y"][which].item())
    assert actual == expected

    assert rec["coordinates"] == source.scope["coordinates"]
    assert rec["orientation"] == "active-minus-inactive"
    assert key == rec["event_key"] and key not in run.seen

    identity = dict(eid, fraction=eid["fraction"].hex())
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    assert key == hashlib.sha256(encoded).hexdigest()
    run.seen.add(key)

    before, after = seg["step_before"], seg["step_after"]
    (tt, L), (uu, R) = source.state(before, run.counts), source.state(after, run.counts)

    assert (
        after == before + 1
        and arrays_sha(x, *tt[:2], *uu[:2]) == rec["segment_arrays_sha256"]
    )

    for step, tag in [(before, "before"), (after, "after")]:
        assert (
            rec["provenance"][f"snapshot_{tag}_sha256"]
            == source.states[step]["checkpoint_sha256"]
        )

    if row["diagnostics"]:
        assert arrays_sha(tt[2], uu[2]) == row["diagnostics"]["head_arrays_sha256"]

    assert not torch.equal(tt[2], uu[2])

    return x.tolist(), L, R


def _measure_event(x, L, R, rec, y, row):
    """Check the 60- and 100-digit estimates against one interval enclosure.

    Where a full block is available, also compare its norm ratio and reported
    error radius with the high-precision result.
    """
    certify_quadratic(x, L, R, rec)

    mp.dps = 60

    low = calc(mp, x, L, R, rec, y)

    mp.dps = 100

    hi = calc(mp, x, L, R, rec, y)

    interval = calc(iv, x, L, R, rec, y)

    assert all(
        low[f] in interval[f] and hi[f] in interval[f]
        for f in ("eta", "e", "h", "g", "alpha", "t")
    )

    lo, up = bracket(interval["eta"])

    threshold = mp.mpf("0.1")
    lo_above = mp.mpf(lo) > threshold
    up_above = mp.mpf(up) > threshold
    assert lo_above == up_above == (low["eta"] > threshold) == (hi["eta"] > threshold)

    assert (interval["alpha"] > 0 or interval["alpha"] < 0) and hi["k"] == row[
        "metrics"
    ]["k"]

    extra = ad64(hi)

    off = row["metrics"]

    admitted = row["blocks"] is not None
    assert admitted == (off["eta_status"] == "resolved")

    oc = None
    if admitted:
        q = off["eta"]

        refs = [
            (off["eta_f"], q["radius"], hi["eta"]),
            (q["numerator_f"], q["numerator_radius"], hi["e"]),
            (q["denominator_f"], q["denominator_radius"], hi["h"]),
        ]

        oc = dict(eta=off["eta_f"], E=q["numerator_f"])
        oc.update(H=q["denominator_f"], alpha=off["alpha"])

        for field, (v, b, z) in zip(("eta", "E", "H"), refs):
            err = abs(mp.mpf(v) - z)
            oc[field + "_radius"] = b
            oc[field + "_abs_error"] = nstr(err)
            oc[field + "_fraction_of_radius"] = nstr(err / b)

            assert err <= b

        oc["alpha_abs_error"] = nstr(abs(mp.mpf(off["alpha"]) - hi["alpha"]))

    return low, hi, interval, lo, up, threshold, extra, admitted, oc


def _event_output(source, rank, row, measured):
    """Serialize estimates, enclosures and original-measurement errors."""
    low, hi, interval, lo, up, threshold, extra, admitted, oc = measured
    rec, key, y = row["record"], row["event_key"], row["label"]

    seg = rec["event_id"]["segment"]
    name, seed = source.name, source.seed

    before, after = seg["step_before"], seg["step_after"]

    a = hi["alpha"]

    output = dict(post_hoc=True, dataset=name, seed=seed)
    output.update(rank=rank, key=key, example=seg["example"])
    output.update(before=before, after=after, neuron=hi["j"])
    output.update(label=y, direction=rec["direction"], admitted=admitted)

    output.update(reason=row["reason"], k=hi["k"], alpha=nstr(a, 30))

    output.update(
        alpha_interval=bracket(interval["alpha"]),
        alpha_cancel_factor=nstr(hi["alpha_path"] / abs(a)),
        H2_sum_cancel_factor=nstr(hi["cond_h2"]),
    )

    output.update(
        H_norm=nstr(hi["h"], 45), G_norm=nstr(hi["g"], 45), E_norm=nstr(hi["e"], 45)
    )

    output.update(
        inner_GE=nstr(hi["ge"], 30),
        eta60=nstr(low["eta"], 60),
        eta100=nstr(hi["eta"], 100),
    )

    output.update(
        diff_abs_60_100=nstr(abs(low["eta"] - hi["eta"])),
        eta_interval=[lo, up],
        above_10pct=bool(hi["eta"] > threshold),
    )

    output.update(
        official=oc, compressed_AD64=extra, alpha_abs_lt_1e_10=abs(a) < mp.mpf("1e-10")
    )

    output.update(exact_gate_checked=True, gate_abs_100=nstr(abs(hi["gate_resid"])))

    return output


def _process_seed(source, run, ef, ff):
    """Audit all twelve selected events and finite-difference the fixed witnesses."""
    ev = [
        json.loads(b)
        for b in (source.path / source.manifest["outputs"]["events"]).open()
    ]

    assert len(ev) == 12

    for rank, row in enumerate(ev, 1):
        x, left, right = _check_event(source, run, rank, row)
        rec, key, y = row["record"], row["event_key"], row["label"]
        measured = _measure_event(x, left, right, rec, y, row)

        low, hi, interval, lo, up, threshold, extra, admitted, oc = measured
        if key in WITNESSES:
            checks = fd_check(hi, rec)
            run.witnesses.add(key)

            witness = dict(task=source.name, seed=source.seed, rank=rank)
            witness.update(key=key, admitted=admitted, checks=checks)
            ff.write(json.dumps(witness) + "\n")
            ff.flush()

        output = _event_output(source, rank, row, measured)
        ef.write(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")

        run.counts["events"] += 1
        run.counts["admitted"] += int(admitted)
    ef.flush()


def _finish_run(out, run):
    """Require complete archive coverage before exporting numerical provenance."""
    assert set(run.manifest_shas) == set(run.checked["seed_manifests"])
    assert run.counts["files"] == 1525 and run.counts["events"] == 240
    assert run.counts["admitted"] == 45 and run.witnesses == WITNESSES

    record = dict(post_hoc=True, binding=BINDING, prior_verified_sha256=ANCHORS)
    record.update(seed_manifests=run.manifest_shas, counts=run.counts)

    record["witness_rule"] = (
        "first (seed, selection_rank) per task and official eta availability, "
        "fixed before MP results"
    )

    record.update(witnesses=sorted(run.witnesses), python=sys.version)
    record.update(mpmath=mpmath.__version__, torch=torch.__version__)

    record.update(script_sha256=file_sha(Path(__file__)), point_dps=[60, 100])
    record["interval_dps"] = iv.dps
    (out / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")


def run(root, anchors, out):
    """Revisit all authenticated events, retaining rejected and admitted cases."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    assert all(
        os.environ[k] == "1"
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    )

    assert root.resolve() not in (out.resolve(), *out.resolve().parents)
    assert file_sha(anchors) == ANCHORS
    checked = rd(anchors)
    assert checked["binding"] == BINDING and checked["verified_files"] == 1525

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out.mkdir(exist_ok=False)
    iv.dps = 50
    run = _Run(checked)

    cohorts = [("digits", range(101, 111)), ("fashion_mnist", range(201, 211))]

    with (out / "events.jsonl").open("x") as ef, (out / "fd.jsonl").open("x") as ff:
        for name, seeds in cohorts:
            for seed in seeds:
                source = _load_seed(root, name, seed, run)
                _process_seed(source, run, ef, ff)

    _finish_run(out, run)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("official_run_root", type=Path)
    ap.add_argument("prior_verified_json", type=Path)
    ap.add_argument("new_output_dir", type=Path)

    a = ap.parse_args()
    run(a.official_run_root, a.prior_verified_json, a.new_output_dir)
