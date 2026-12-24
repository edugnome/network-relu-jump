"""Project the residual response onto the first-layer step (Table 4).

The stored scalar e is the signed inner product of P with Eξ. The fraction f
normalizes its magnitude by ||E||₂ ||P||F ||ξ||₂. It measures alignment,
whereas the relative error R compares Eξ with Mξ. Keep the readout and any
linear input connection fixed when differentiating the two hidden layers.
"""

import math
from decimal import Decimal as D
from fractions import Fraction as F
from typing import Any

import torch

from relu_jump.events.algebraic import _Surd
from relu_jump.hessian.precision import _I, _Z, _Arithmetic, _binary, _neg

BLOCKS = {"h": "delta_h", "g": "delta_g", "e": "residual"}


def fixed(x):
    """Represent one stored float as a singleton decimal interval."""
    d = D.from_float(x)
    return d, d


def diffs(a, b):
    """Subtract the stored matrices exactly before projecting their difference."""
    return [
        [F(y) - F(x) for x, y in zip(row, col, strict=True)]
        for row, col in zip(a.tolist(), b.tolist(), strict=True)
    ]


def project(du, x):
    """Project U rows onto xbar/||xbar||, the compact isometric input axis."""

    xb = torch.cat([x, x.new_ones(1)])
    return (du @ xb) / xb.norm()


def sign(box):
    """Separate an exact zero from an interval spanning more than one sign."""
    lo, hi = box
    if lo > 0:
        return "positive"

    if hi < 0:
        return "negative"
    return "exact_zero" if lo == hi == 0 else "indeterminate"


def source(status):
    """Distinguish checked derivatives from interval representatives."""
    if status not in ("checked_fp64", "ce_interval_fallback"):
        raise ValueError(f"unexpected chosen matrices: {status}")
    return status == "checked_fp64"


def absbox(box):
    """Bound the magnitude, including zero whenever the interval contains it."""
    a, b = box
    lower = D(0) if a <= 0 <= b else min(a.copy_abs(), b.copy_abs())
    return lower, max(a.copy_abs(), b.copy_abs())


def ratio(ar, num, den):
    """Divide a magnitude by a norm product only if it is strictly positive."""
    if den[1] == 0:
        return None, "undefined_zero_denominator"

    if den[0] <= 0:
        return None, "unresolved_denominator"
    return _binary(ar.div(absbox(num), den)), "resolved"


def dot(ar, x, y):
    """Enclose the inner product of two equally long interval vectors."""
    return ar.total(ar.mul(a, b) for a, b in zip(x, y, strict=True))


def _interval_row(ar, lower, upper, v):
    """Apply one row of coefficient bounds to an interval step vector."""
    pairs = zip(lower, upper, v, strict=True)

    terms = (
        ar.mul((D.from_float(lo), D.from_float(hi)), vi)
        for lo, hi, vi in pairs
        if lo or hi
    )

    return ar.total(terms)


def enclosure(ar, u, v, lower, upper):
    """Enclose uᵀ C v by interval linear arithmetic, preserving row order."""

    assert lower.shape == upper.shape == (len(u), len(v)) and torch.all(lower <= upper)
    rows = []
    for a, b in zip(lower.tolist(), upper.tolist(), strict=True):
        rows.append(_interval_row(ar, a, b, v))

    return dot(ar, u, rows)


def monomial_op(lower, upper):
    """Bound the operator norm of the reduced residual by its largest entry."""
    # In reduced coordinates each active row and column has a single nonzero.
    active = (lower != 0) | (upper != 0)
    assert torch.all(active.sum(0) <= 1) and torch.all(active.sum(1) <= 1)

    pairs = zip(lower[active].tolist(), upper[active].tolist(), strict=True)
    vals = [absbox((D.from_float(a), D.from_float(b))) for a, b in pairs] or [_Z]
    return max(z[0] for z in vals), max(z[1] for z in vals)


def aligned(E, x):
    """Lift the leading left singular vector and saturate the norm for nonzero E."""
    U, s, Vh = torch.linalg.svd(E, full_matrices=False)
    xb = torch.cat((x, x.new_ones(1)))
    unit = xb / xb.norm()
    uc, v = torch.outer(U[:, 0], unit), Vh[0]

    op = float(s[0])
    q = float(project(uc, x) @ E @ v)
    assert abs(float(uc.norm()) - 1) < 1e-12 and abs(float(v.norm()) - 1) < 1e-12
    return op, q, q / op if op else None


def _interpolate(ar, left, right, t):
    """Enclose parameters at the root and their full endpoint differences."""
    vals, inc = [], []
    for a, b in zip(left.tolist(), right.tolist(), strict=True):
        row, dr = [], []

        for lo, hi in zip(a, b, strict=True):
            v = fixed(lo)
            d = ar.add(fixed(hi), _neg(v))
            row.append(ar.add(v, ar.mul(t, d)))
            dr.append(d)

        vals.append(row)
        inc.append(dr)
    return vals, inc


def _native_logits(ar, A, pre, gate):
    """Apply the affine readout to masked second-layer preactivations."""
    hidden = [(u if g else _Z) for u, g in zip(pre, gate, strict=True)] + [_I]
    return [dot(ar, row, hidden) for row in A]


def _probabilities(ar, z):
    """Enclose softmax probabilities after shifting by a common upper bound."""
    top = max(s[1] for s in z)
    offset = _neg((top, top))
    weights = [ar.exp(ar.add(q, offset)) for q in z]
    total = ar.total(weights)

    return [ar.div(q, total) for q in weights]


def _covariance(ar, p, a, b):
    """Enclose the cross-entropy curvature as a probability-weighted covariance."""

    # Pairwise differences avoid cancellation in E[ab] - E[a]E[b].
    def term(i, k):
        """Return the contribution of the unordered pair of classes i and k."""
        weight = ar.mul(p[i], p[k])
        da, db = ar.add(a[i], _neg(a[k])), ar.add(b[i], _neg(b[k]))
        return ar.mul(weight, ar.mul(da, db))

    return ar.total(term(i, k) for k in range(len(p)) for i in range(k))


def native(ar, x, left, right, tm, masks, j, label):
    """Evaluate physical directional derivatives at the exact root with CE boxes.

    Smooth-branch pushforwards give G independently of compact matrices;
    E is the CE readout contrast times the mixed switching preactivation.
    """

    root = (
        F(tm["rational"])
        if "rational" in tm
        else _Surd(F(tm["center"]), F(tm["side"]), F(tm["radical"]))
    )

    t = ar.scalar(root)
    assert 0 < t[0] <= t[1] < 1

    xx = [fixed(z) for z in x.tolist()]
    xb = xx + [_I]
    U, dU = _interpolate(ar, left["U"], right["U"], t)
    V, dV = _interpolate(ar, left["V"], right["V"], t)
    A, _ = _interpolate(ar, left["A"], right["A"], t)

    h0 = [dot(ar, row, xb) for row in U]
    mu = masks["u_mask"]
    assert [sign(a) for a in h0] == ["positive" if b else "negative" for b in mu]
    h = [(v if m else _Z) for v, m in zip(h0, mu, strict=True)]
    dh = [(dot(ar, row, xb) if m else _Z) for row, m in zip(dU, mu, strict=True)]

    hbar = h + [_I]
    pre = [dot(ar, row, hbar) for row in V]
    assert pre[j][0] <= 0 <= pre[j][1]
    gate = masks["left_v"].copy()
    gate[j] = False

    for k, val in enumerate(pre):
        if k != j:
            assert sign(val) == ("positive" if gate[k] else "negative")
    z = _native_logits(ar, A, pre, gate)

    if left.get("R") is not None:
        R, _ = _interpolate(ar, left["R"], right["R"], t)
        z = [ar.add(s, dot(ar, r, xx)) for s, r in zip(z, R, strict=True)]
    p = _probabilities(ar, z)

    alpha = dot(ar, p, [ar.add(row[j], _neg(A[label][j])) for row in A])
    residual = ar.mul(alpha, dot(ar, dh, dV[j][:-1]))
    pu = [dot(ar, row[:-1], dh) for row in V]
    pv = [dot(ar, row, hbar) for row in dV]

    def covariance(active):
        """Contract the two branchwise score derivatives with the loss Hessian."""
        gate[j] = active

        def readout(vec):
            """Propagate a preactivation change through the current mask and head."""
            vec = [q if g else _Z for q, g in zip(vec, gate, strict=True)]
            return [dot(ar, row[:-1], vec) for row in A]

        a, b = readout(pu), readout(pv)
        return _covariance(ar, p, a, b)

    g = ar.add(covariance(True), _neg(covariance(False)))
    return {"e": residual, "g": g, "h": ar.add(g, residual)}


def _exact_steps(ar, x, left, right):
    """Enclose the reduced steps and the product of their original norms."""
    xb = list(map(F, x.tolist())) + [F(1)]
    uex = diffs(left["U"], right["U"])
    vex = [v for row in diffs(left["V"], right["V"]) for v in row]
    length = ar.sqrt(ar.scalar(sum((z * z for z in xb), F(0))))

    def projected(row):
        """Project one exact first-layer row onto the unit augmented input."""
        return ar.div(
            ar.scalar(sum(a * b for a, b in zip(row, xb, strict=True))), length
        )

    uf = [projected(row) for row in uex]
    vf = [ar.scalar(z) for z in vex]
    squared = sum(z * z for row in uex for z in row) * sum(z * z for z in vex)
    return uf, vf, ar.sqrt(ar.scalar(squared))


def _contractions(ar, pu, v, uf, vf, refs, arc, out):
    """Compare each compact contraction with a physical-coordinate enclosure."""
    boxes = {}

    for tag, key in BLOCKS.items():
        ce = enclosure(ar, uf, vf, arc["ce_lo." + key], arc["ce_hi." + key])
        boxes[tag] = ce
        nr = refs[tag]

        assert max(nr[0], ce[0]) <= min(nr[1], ce[1]), (tag, nr, ce)
        q = float(pu @ arc[key] @ v)
        a, b = _binary(ce)
        na, nb = _binary(nr)

        # Bound the emitted scalar's total error, including projection and accumulation.
        err = _binary(absbox(ar.add(ce, _neg(fixed(q)))))[1]
        out.update({tag: q, tag + "_ce_lo": a, tag + "_ce_hi": b})
        out.update({tag + "_abs_error_bound": err, tag + "_native_lo": na})
        out.update({tag + "_native_hi": nb, tag + "_sign": sign(ce)})
        assert math.isfinite(q)

    return boxes


def _fraction(ar, box, opbox, norm_product, op, norms, q):
    """Normalize the residual projection and bound its absolute error."""
    den = ar.mul(opbox, norm_product)
    rbox, stat = ratio(ar, box, den)

    pointden = op * norms[0] * norms[1]
    frac = abs(q) / pointden if pointden and stat == "resolved" else None
    f_err = None

    if frac is not None:
        bounds = D.from_float(rbox[0]), D.from_float(rbox[1])
        f_err = _binary(absbox(ar.add(bounds, _neg(fixed(frac)))))[1]
    return rbox, stat, frac, f_err


def analyze(x, left, right, tm, masks, j, label, arc):
    """Return signed bilinear contractions and a dimensionless alignment fraction.

    The fraction divides |dUᵀ E dV| by ||E||₂ ||dU||F ||dV||F.
    Native, compact and scalar-subtraction checks remain independent.
    """

    ar = _Arithmetic()
    du = right["U"] - left["U"]
    dv = right["V"] - left["V"]
    pu, v = project(du, x), dv.flatten()
    norms = float(du.norm()), float(dv.norm())

    uf, vf, norm_product = _exact_steps(ar, x, left, right)
    refs = native(ar, x, left, right, tm, masks, j, label)
    out: dict[str, Any] = dict(du_f=norms[0], dv_f=norms[1])
    boxes = _contractions(ar, pu, v, uf, vf, refs, arc, out)

    op, ctrl, cr = aligned(arc["residual"], x)
    opbox = monomial_op(arc["ce_lo.residual"], arc["ce_hi.residual"])

    rbox, stat, frac, f_err = _fraction(
        ar, boxes["e"], opbox, norm_product, op, norms, out["e"]
    )

    out.update(op=op, op_ce_lo=_binary(opbox)[0], op_ce_hi=_binary(opbox)[1])
    out.update(fraction_abs_error_bound=f_err, aligned_unit=ctrl, aligned_fraction=cr)
    out.update(fraction=frac, fraction_status=stat)

    out.update(
        fraction_lo=(rbox[0] if rbox else None), fraction_hi=(rbox[1] if rbox else None)
    )

    # Subtract the emitted H and G scalars independently of contracting stored E.
    qsub = out["h"] - out["g"]
    out["h_minus_g"] = qsub
    out["h_minus_g_abs_error_bound"] = _binary(
        absbox(ar.add(boxes["e"], _neg(fixed(qsub))))
    )[1]

    if frac is not None:
        assert 0 <= frac <= 1 + 1e-12 and abs(cr - 1) < 1e-12
    return out
