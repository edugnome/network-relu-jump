"""Check directional response errors and empirical controls for one training run.

M and M_G are active-minus-inactive mixed Hessian and GGN jumps; E = M - M_G.
The response ratio is ||E d||_F / ||M d||_F for a bias-last V direction d.
Coefficients are evaluated at 115 decimal digits, then rounded to FP64 for
sampling. Quantiles interpolate between order statistics of each fixed sample.
Full-coordinate AD independently diagnoses the actual training-step response.
"""

import math
from collections import Counter, defaultdict
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F

import torch

from relu_jump.experiments import reproduce as train
from relu_jump.reporting.verify import DATA, csv_rows, run_name, verify


def _decimal(value):
    """Convert an exact rational to Decimal at the current arithmetic precision."""
    q = F(value)
    return D(q.numerator) / D(q.denominator)


def _root(record):
    """Use the conjugate root to avoid cancellation at a small crossing time."""
    center = _decimal(record["root_center"])
    side = int(record["root_side"])
    radical = _decimal(record["root_radical"]).sqrt()

    if side * center < 0:
        product = F(record["root_center"]) ** 2 - F(record["root_radical"])
        t = _decimal(product) / (center - side * radical)
    else:
        t = center + side * radical

    assert 0 < t < 1 and float(t).hex() == record["root_f64_hex"]
    return t


def _interpolate(left, right, t):
    """Interpolate in Decimal before rounding each physical coefficient to FP64."""
    if left is None:
        return None

    pairs = zip(left.flatten().tolist(), right.flatten().tolist(), strict=True)
    values = [float(D(v) + (D(w) - D(v)) * t) for v, w in pairs]
    return left.new_tensor(values).view_as(left)


def ad_response(x, y, lo, hi, r):
    """Apply both mixed blocks to the recorded V increment and take Frobenius norms."""

    with localcontext() as context:
        context.prec = 100
        t = _root(r)
        pairs = zip(lo, hi, strict=True)
        U, V, T, L = (_interpolate(a, b, t) for a, b in pairs)

    U.requires_grad_(True)
    V.requires_grad_(True)
    one = x.new_ones(1)
    h = torch.relu(U @ torch.cat([x, one]))
    assert int(torch.count_nonzero(h)) == int(r["k"])

    hh = torch.cat([h, one])
    j = int(r["neuron"])
    pre = V @ hh
    assert abs(float(pre[j].detach())) < 1e-10
    d = hi[1] - lo[1]

    def branch(on):
        """Differentiate the step response and its curvature-only part on one branch."""
        active = (pre > 0).double()
        active[j] = float(on)
        z = T @ torch.cat([pre * active, one])
        z = z if L is None else z + L @ x

        loss = torch.nn.functional.cross_entropy(z[None, :], torch.tensor([y]))
        (dv,) = torch.autograd.grad(loss, V, create_graph=True, retain_graph=True)
        (exact,) = torch.autograd.grad((dv * d).sum(), U, retain_graph=True)

        # Freezing the V Jacobian leaves only the curvature of cross-entropy.
        dz = T[:, :-1] @ (active * (d @ hh.detach()))
        (grad_z,) = torch.autograd.grad(loss, z, create_graph=True, retain_graph=True)
        (g,) = torch.autograd.grad(grad_z @ dz, U, retain_graph=True)
        return exact, g

    active = branch(True)
    inactive = branch(False)
    a, b = (lhs - rhs for lhs, rhs in zip(active, inactive, strict=True))
    e = a - b
    return {k: float(v.norm()) for k, v in [("a", a), ("b", b), ("e", e)]}


def _dot(u, v):
    """Compute an inner product in Decimal arithmetic."""
    return sum((a * b for a, b in zip(u, v, strict=True)), D(0))


def _matvec(a, v):
    """Apply a row-oriented Decimal matrix to its input vector."""
    return [_dot(row, v) for row in a]


def _as_tensor(z):
    """Round a Decimal vector once into a CPU FP64 tensor."""
    return torch.tensor([float(a) for a in z], dtype=torch.float64)


def _coefficients(logits, y, T, pre, j):
    """Project the cross-entropy gradient and curvature onto readout column j."""
    weights = [(z - max(logits)).exp() for z in logits]
    total = sum(weights)
    p = [v / total for v in weights]

    c = [row[j] for row in T]
    mean = _dot(c, p)
    alpha = mean - c[y]
    assert alpha != 0

    # q = Tᵀ K c. The two masks differ only in the switching component.
    kc = [(v - mean) * w for v, w in zip(c, p, strict=True)]
    q = [_dot(col, kc) for col in list(zip(*T, strict=True))[:-1]]
    minus = [v if s > 0 else D(0) for v, s in zip(q, pre, strict=True)]
    plus = minus.copy()
    plus[j] = q[j]

    return alpha, plus, minus


def physical(x, y, state0, state1, src):
    """Evaluate the response coefficients at the root before rounding to FP64."""
    with localcontext() as ar:
        ar.prec = 115
        t = _root(src)

        def interp(i):
            """Interpolate a bias-last matrix at the high-precision event time."""
            rows = zip(state0[i].tolist(), state1[i].tolist(), strict=True)

            return [
                [D(a) + t * (D(b) - D(a)) for a, b in zip(a0, a1, strict=True)]
                for a0, a1 in rows
            ]

        X = list(map(D, x.tolist()))
        one = D(1)
        j = int(src["neuron"])
        U, V, T = map(interp, range(3))

        h = [max(a, D(0)) for a in _matvec(U, X + [one])]
        active = [i for i, value in enumerate(h) if value > 0]
        assert len(active) == int(src["k"])

        pre = _matvec(V, h + [one])
        assert abs(pre[j]) < D("1e-80")
        pre[j] = D(0)
        logits = _matvec(T, [max(0, s) for s in pre] + [one])

        if state0[3] is not None:
            skip = _matvec(interp(3), X)
            logits = [a + b for a, b in zip(logits, skip, strict=True)]

        alpha, plus, minus = _coefficients(logits, y, T, pre, j)
        a = [_dot(plus, [row[i] for row in V]) for i in active]
        w = [V[j][i] for i in active]
        vectors = _as_tensor(w), _as_tensor(a), _as_tensor(minus)
        return _as_tensor(h + [one]), j, active, float(alpha), *vectors


def quantiles(v):
    """Return linearly interpolated 5th/95th percentiles and the sample median."""
    from statistics import median

    z = sorted(v.tolist())
    n = len(z)

    def q(t):
        """Interpolate adjacent sorted observations at fractional index t(n-1)."""
        i = math.floor(t * (n - 1))
        u = t * (n - 1) - i
        return z[i] + (z[i + 1] - z[i]) * u

    return q(0.05), median(z), q(0.95)


def _matrix_error(pt, d):
    """Check the Frobenius ratio independently by summing squared basis responses."""
    h, j, act, alpha, w, a, b = pt
    unit = torch.eye(d.shape[0], dtype=d.dtype)[j]

    G = (
        a[:, None, None] * unit[None, :, None] * h[None, None, :]
        + w[:, None, None] * b[None, :, None] * h[None, None, :]
    )

    E = torch.zeros_like(G)
    E[torch.arange(len(act)), j, act] = alpha
    eta = float(E.norm() / (E + G).norm())

    nx = d.numel()
    basis = torch.eye(nx, dtype=d.dtype).view(nx, *d.shape)
    y = basis @ h
    gx = y[:, j : j + 1] * a + (y @ b)[:, None] * w
    ex = alpha * basis[:, j, act]

    ratio = float(ex.square().sum() / (gx + ex).square().sum())
    assert math.isclose(ratio, eta**2, rel_tol=1e-12)
    return eta


def _directions(r, d, i):
    """Recreate a recorded Gaussian control stream and verify its deterministic seed."""
    import hashlib

    material = f"direction-check-20261218|{r['network']}|{r['dataset']}|{r['seed']}|{r['step_before']}|{i}"
    n = int(hashlib.sha256(material.encode()).hexdigest()[:16], 16) % (1 << 63)
    assert n == r["seeds"][i]

    generator = torch.Generator().manual_seed(n)
    return torch.randn(8192, *d.shape, generator=generator, dtype=d.dtype)


def _samples(r, d, others, j, axis, apply):
    """Evaluate spherical, fixed-projection, fixed-row and other-step controls."""
    samples: defaultdict[str, list] = defaultdict(list)
    samples["other"].append(apply(others))

    projection = d[j] @ axis
    length = d.norm()
    sj = d[j].norm()
    for i in [0, 1]:
        z = _directions(r, d, i)

        # Homogeneity removes the need to normalize the spherical sample.
        samples["sphere"].append(apply(z))
        z[:, j] -= (z[:, j] @ axis)[:, None] * axis

        radius = torch.sqrt(length**2 - projection**2)
        partial = z * (radius / z.flatten(1).norm(dim=1)).view(-1, 1, 1)
        partial[:, j] += projection * axis
        samples["normal"].append(apply(partial))

        # Changing only the row's orthogonal part preserves the entire GGN response.
        part = d.repeat(8192, 1, 1)
        scale = torch.sqrt(sj**2 - projection**2) / z[:, j].norm(dim=1)
        part[:, j] = projection * axis + z[:, j] * scale[:, None]
        samples["row"].append(apply(part))

    return samples


def check_samples(r, samples, eta):
    """Recompute quantiles and strict threshold counts for the same samples.

    Each empirical quantile must agree with the recorded value to a relative
    error below 1e-9.
    """
    mx = 0.0
    changes: Counter[str] = Counter()

    for k, out in samples.items():
        sample = torch.cat(out)
        t = r["control"][k]
        assert len(sample) == t["n"] and bool(torch.isfinite(sample).all())

        values = quantiles(sample)
        for lhs, value in zip(("q05", "q50", "q95"), values, strict=True):
            rel = abs(value - t[lhs]) / t[lhs]
            mx = max(rel, mx)
            assert rel < 1e-9, (k, lhs, value, t[lhs])

        assert int((sample < r["R"]).sum()) == t["below"]
        assert int((sample < eta).sum()) == t["below_eta"]
        changes[k] = int(r["R"] < values[1])
    return mx, changes


def check(r, src, pt, d, others):
    """Check the step and control directions with a common formula for the response."""
    h, j, act, alpha, w, a, b = pt
    axis = h / torch.linalg.vector_norm(h)

    def apply(u):
        """Divide residual by Hessian response norms for batched V directions."""
        changes = u @ h
        g = changes[:, j : j + 1] * a + (changes @ b)[:, None] * w
        e = alpha * u[:, j, act]
        return e.norm(dim=1) / (e + g).norm(dim=1)

    assert math.isclose(float(apply(d[None])[0]), r["R"], rel_tol=1e-11)
    eta = _matrix_error(pt, d)
    assert math.isclose(eta, r["eta"], rel_tol=1e-11)
    samples = _samples(r, d, others, j, axis, apply)
    return check_samples(r, samples, eta)


def _compare(row, first_step, x, y, states, changes):
    """Compare one step with physical AD and replay its recorded control quantiles."""
    idx = int(row["step_before"]) - first_step
    i = int(row["example_id"])
    label = int(y[i])
    assert label == int(row["label"])

    left, right = states[idx : idx + 2]
    ref = train.CONTROLS[row["event_key"]]
    norms = ad_response(x[i], label, left, right, row)
    point = physical(x[i], label, left, right, row)

    others = changes[torch.arange(64) != idx]
    error, _ = check(ref, row, point, changes[idx], others)
    return abs(norms["e"] / norms["a"] - ref["R"]), error


def main(argv=None):
    """Replay one run, reporting AD and empirical-quantile errors separately."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        prog="python -m relu_jump check-responses", description=__doc__
    )
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", required=True, help="one run, e.g. A-digits-11001")

    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Assertions must be enabled")

    runs = [
        r
        for r in csv_rows(DATA, "runs.csv")
        if r["series"] in ("2", "3") and run_name(r) == args.run
    ]

    if len(runs) != 1:
        parser.error("unknown run in the balanced design")
    verify()
    train.setup()
    torch.set_default_dtype(torch.float64)

    (run,) = runs
    train.preflight(args.inputs, runs)
    train_x, train_y, x, y, _, _ = train.dataset(args.inputs, run["dataset"])
    states = train.train(run, train_x, train_y)
    changes = torch.diff(torch.stack([s[1] for s in states]), dim=0)

    rows = [row for row in train.SELECTED if run_name(row) == args.run]
    assert len(rows) == 12
    first = int(run["first_step"])
    errors = [_compare(row, first, x, y, states, changes) for row in rows]
    direct, quantile = map(max, zip(*errors, strict=True))

    print(
        f"{args.run}: {len(rows)} events, max relative quantile error: {quantile:.4g}"
    )
    print(f"Diagnostic only: max absolute discrepancy in R from full AD: {direct:.4g}")


if __name__ == "__main__":
    main()
