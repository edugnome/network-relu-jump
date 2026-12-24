"""Physical branch controls, independent of compact AD and its point builder."""

import math
from dataclasses import dataclass, replace
from decimal import Decimal as D
from decimal import getcontext, localcontext
from fractions import Fraction as F

import pytest
import torch
from torch import Tensor

from relu_jump.events.algebraic import Scalar, _Surd
from relu_jump.hessian.numeric import NumericalUnresolved
from relu_jump.hessian.precision import enclose_ce


@dataclass(frozen=True)
class Witness:
    """Hold exact branch geometry independently of compact preparation and AD."""

    x: Tensor
    h_exact: tuple[Scalar, ...]
    w_exact: tuple[tuple[Scalar, ...], ...]

    a_exact: tuple[tuple[Scalar, ...], ...]
    z_exact: tuple[Scalar, ...]
    u_mask: tuple[bool, ...]
    v_mask: tuple[bool, ...]

    j: int
    label: int


def point(x, h, w, a, z, u_mask, v_mask, j=0, label=1) -> Witness:
    """Build a float64-input witness with rational or quadratic-field coefficients."""

    def row(v):
        """Convert one coefficient row to exact fractions while preserving surds."""
        return tuple(e if isinstance(e, _Surd) else F(e) for e in v)

    x = torch.tensor(x, dtype=torch.float64)
    h, w, a = row(h), tuple(map(row, w)), tuple(map(row, a))
    return Witness(x, h, w, a, row(z), tuple(u_mask), tuple(v_mask), j, label)


def class_curvature(du, dv, q):
    """Contract class derivatives with equal-probability CE curvature exactly."""
    terms = (du[c] * dv[d] * (q * (c == d) - 1) for c in range(q) for d in range(q))
    return sum(terms) / q**2


def uniform_row(p, length, i, on, mask):
    """Derive one compact signed Hessian and GGN row for equal logits."""
    a, w, q = p.a_exact, p.w_exact, len(p.z_exact)

    paths = (
        sum(ak * wk[i] * mk for ak, wk, mk in zip(ar, w, mask, strict=True)) for ar in a
    )
    du = [length * on * value for value in paths]

    hs, gs = [], []

    for k, mk in enumerate(mask):
        for coord, hl in enumerate((*p.h_exact, F(1))):
            dv = [ar[k] * mk * hl for ar in a]
            g = class_curvature(du, dv, q)

            factors = ((F(1, q) - (c == p.label)) * ar[k] for c, ar in enumerate(a))
            mix = sum(v * mk * on * (i == coord) * length for v in factors)
            hs.append(g + mix)
            gs.append(g)
    return hs, gs


def signed_uniform(p, length):
    """Compute exact signed blocks at uniform class probabilities."""
    expected = {}
    for name, active in (("inactive", False), ("active", True)):
        mask = [v or (k == p.j and active) for k, v in enumerate(p.v_mask)]
        hs, gs = [], []

        for i, on in enumerate(p.u_mask):
            row_h, row_g = uniform_row(p, length, i, on, mask)
            hs.extend(row_h)
            gs.extend(row_g)
        expected[f"h_{name}"], expected[f"g_{name}"] = hs, gs

    def diff(u, v):
        """Subtract corresponding signed entries of two already derived blocks."""
        return [x - y for x, y in zip(expected[u], expected[v], strict=True)]

    expected["delta_h"] = diff("h_active", "h_inactive")
    expected["delta_g"] = diff("g_active", "g_inactive")
    expected["residual"] = diff("delta_h", "delta_g")
    return expected


def check_entries(p, out, want):
    """Require float64 enclosures to contain each exact entry within a few ulps."""
    shape = (len(p.u_mask), len(p.v_mask) * (len(p.u_mask) + 1))

    for name, entries in want.items():
        lo, hi = out["sides"][name]
        assert lo.shape == hi.shape == shape
        assert lo.dtype == hi.dtype == torch.float64

        bounds = zip(lo.flatten().tolist(), hi.flatten().tolist(), entries, strict=True)
        for lower, upper, exact in bounds:
            assert F(lower) <= exact <= F(upper), (name, lower, exact, upper)
            assert upper - lower <= 8 * math.ulp(float(exact))


def check_ratio(out, want):
    """Require a narrow eta enclosure or undefined status for a zero denominator."""
    den = sum(h * h for h in want["delta_h"])

    if not den:
        assert out["eta_status"] == "undefined" and out["reason"]
        assert out["eta_interval"] is out["eta_f"] is None
        return

    assert out["eta_status"] == "resolved", out["reason"]
    assert out["reason"] is None
    assert out["eta_interval"] is not None and out["eta_f"] is not None
    lower, upper = out["eta_interval"]
    assert 0 <= lower <= out["eta_f"] <= upper

    ratio2 = sum(e * e for e in want["residual"]) / den
    assert F(lower) ** 2 <= ratio2 <= F(upper) ** 2
    assert upper - lower <= 4 * math.ulp(math.sqrt(float(ratio2)))


def check_uniform(p, length):
    """Compare CE interval output with exact equal-logit branch contractions."""
    want = signed_uniform(p, F(length))
    out = enclose_ce(p)
    assert out["sides"].keys() == want.keys()

    check_entries(p, out, want)
    check_ratio(out, want)
    return out


def test_signed_physical_coordinates_and_bias_both_layers():
    """Full input-plus-bias length and both layer masks determine signed coordinates."""
    # The augmented input has norm 3, which scales the bias derivative.
    w = [[1, 2, -2], [-3, 2, 1], [1, 1, -2]]
    a = [[1, -2, 3], [2, 5, 1], [-4, -1, 2], [2, 1, -3]]
    um, vm = [True, False, True], [True, False, False]

    p = point([2, -2], [1, 0, F(3, 2)], w, a, [7] * 4, um, vm, j=2, label=0)
    check_uniform(p, 3)


@pytest.mark.parametrize("n", [32, 2**58])
@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0)])
def test_opposing_hidden_paths(n, order):
    """Opposing hidden paths preserve certified eta under magnitude and permutation."""
    j = order.index(0)
    w = (8, n, -n)

    weights = [[w[k]] for k in order]
    mask = [k != j for k in range(3)]
    p = point([0], [1], weights, [[1] * 3, [0] * 3], [0, 0], [True], mask, j=j)
    assert check_uniform(p, 1)["eta_f"] == pytest.approx(1 / math.sqrt(105))


@pytest.mark.parametrize("s,label", [(-8, 1), (8, 0)])
def test_common_logit_paths(s, label):
    """Large shared logit paths retain exact signed contrast for either target."""
    n = 2**58

    for a in ([[1, 0], [0, 0]], [[n + 1, n], [n, n]]):
        p = point([0], [1], [[s], [n]], a, [n, n], [True], [False, True], label=label)
        check_uniform(p, 1)


def test_zero_undefined_and_above_one():
    """A nonzero Hessian jump allows eta to vanish or exceed one."""
    p = point([0], [2], [[1]], [[1], [0]], [0, 0], [True], [False], label=0)
    assert check_uniform(p, 1)["eta_f"] == 2

    # The class gradients cancel exactly at nonzero curvature.
    p = point([0], [1], [[1]], [[1], [-1], [0]], [0] * 3, [True], [False], label=2)
    assert check_uniform(p, 1)["eta_interval"] == (0.0, 0.0)

    # The switching unit contributes an equal shift to every class score.
    a = [[3, 1], [3, -1], [3, 0]]
    p = point([0], [1], [[1], [1]], a, [0] * 3, [True], [False, True], label=2)
    check_uniform(p, 1)


@pytest.mark.parametrize("w", [0, 1])
def test_cancellation_below_working_precision_is_not_exact_zero(w):
    """A class contrast below working precision leaves eta unresolved."""
    z = [0, -F(1, 10**400), 0]
    a = [[1], [-1], [0]]

    p = point([0], [1], [[w]], a, z, [True], [False], label=2)
    result = enclose_ce(p)
    assert result["eta_status"] == "unresolved" and result["reason"]
    assert result["eta_f"] is None


@pytest.mark.parametrize("z", [110, 1000])
def test_saturated_label_tail_does_not_become_zero(z):
    """Saturated target probabilities retain a signed residual tail in the enclosure."""
    p = point([0], [1], [[0]], [[1], [0]], [z, 0], [True], [False], label=0)
    out = enclose_ce(p)

    assert out["eta_status"] == "resolved" and out["eta_f"] == 1

    with localcontext() as ctx:
        ctx.prec = 160
        target = -1 / (D(1) + D(z).exp())

        lo, hi = out["sides"]["residual"]
        assert D.from_float(lo[0, 0].item()) <= target <= D.from_float(hi[0, 0].item())
        assert lo[0, 0] < 0  # binary64 subnormal enclosure even for exp(-1000)


@pytest.mark.parametrize("power", [-200, 180])
def test_extreme_alpha_norms_do_not_square_in_binary64(power):
    """Extreme coefficient scales retain eta without binary64 norm-square failure."""
    p = point([0], [1], [[0]], [[F(10) ** power], [0]], [0, 0], [True], [False])
    assert check_uniform(p, 1)["eta_f"] == 1


def test_output_beyond_finite_binary64_explicitly_refused():
    """Unrepresentable CE coefficient output raises an explicit arithmetic refusal."""
    p = point([0], [1], [[0]], [[10**400], [0]], [0, 0], [True], [False])
    with pytest.raises(NumericalUnresolved, match="binary64"):
        enclose_ce(p)


def test_irrational_time_nonuniform_logits_and_outward_conversion():
    """Surd logits yield outward bounds independently of caller decimal precision."""
    t = _Surd(F(-1), F(1), F(2))
    shift = F(2**260)
    a, z = [[shift + t], [shift]], [shift + t, shift]

    p = point([1], [t], [[-t]], a, z, [True], [False], label=0)

    # The interval calculation and the caller use independent decimal contexts.
    with localcontext() as caller:
        caller.prec = 7
        out = enclose_ce(p)
        assert getcontext().prec == 7

    assert out["eta_status"] == "resolved"

    with localcontext() as ctx:
        ctx.prec = 160
        length = D(2).sqrt()
        tau = length - 1
        prob = 1 / (1 + (-tau).exp())

        alpha = -(1 - prob) * tau * length
        g = -length * tau**3 * prob * (1 - prob)
        want = dict(h_active=[g * tau + alpha, g], g_active=[g * tau, g])
        want.update(h_inactive=[D(0)] * 2, g_inactive=[D(0)] * 2)

        want.update(delta_h=[g * tau + alpha, g], delta_g=[g * tau, g])
        want["residual"] = [alpha, D(0)]

        for name, entries in want.items():
            lo, hi = out["sides"][name]
            for left, h, e in zip(lo[0].tolist(), hi[0].tolist(), entries, strict=True):
                assert D.from_float(left) <= e <= D.from_float(h), name

        ratio = abs(alpha) / ((g * tau + alpha) ** 2 + g**2).sqrt()
        assert out["eta_interval"] is not None
        low, high = map(D.from_float, out["eta_interval"])
        assert low < ratio < high


def test_catastrophic_surd_cancellation_keeps_sign():
    """Catastrophic surd cancellation retains a positive residual enclosure."""
    big = F(10**150)
    t = _Surd(-big, F(1), big**2 + 1)
    p = point([0], [1], [[0]], [[t], [0]], [0, 0], [True], [False])
    out = enclose_ce(p)

    assert out["eta_status"] == "resolved" and out["eta_f"] == 1
    lo, hi = out["sides"]["residual"]
    assert 0 < lo[0, 0] and t.compare(2 * F(lo[0, 0].item())) >= 0
    assert t.compare(2 * F(hi[0, 0].item())) <= 0


def physical_logits(h, w, a, z, path, u, v):
    """Evaluate physical logits after one compact U-row and one V-entry perturbation."""
    i, k, coord, mask = path
    h_new = h.copy()
    h_new[i] += 3 * u

    dgate = [wr[i] * (h_new[i] - h[i]) for wr in w]
    dgate[k] += (h_new + [D(1)])[coord] * v

    return [
        zr + sum(ak * dg * mk for ak, dg, mk in zip(ar, dgate, mask, strict=True))
        for zr, ar in zip(z, a, strict=True)
    ]


def mixed_values(logits, ce, z, path, step):
    """Estimate mixed Hessian and GGN entries by central function differences."""
    hh = gg = D(0)
    for su, sv in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        u, v = su * step, sv * step
        hh += su * sv * ce(logits(path, u, v))

        zu, zv = logits(path, u, 0), logits(path, 0, v)
        lin = [r + s - t for r, s, t in zip(zu, zv, z, strict=True)]
        gg += su * sv * ce(lin)
    return hh / (4 * step**2), gg / (4 * step**2)


def physical_sides(logits, ce, z, i, k, coord, step):
    """Estimate both branch entries and their signed jumps with a switching mask."""
    vals = {}
    for side, active in (("inactive", False), ("active", True)):
        path = (i, k, coord, [True, active, False])
        vals[f"h_{side}"], vals[f"g_{side}"] = mixed_values(logits, ce, z, path, step)

    vals["delta_h"] = vals["h_active"] - vals["h_inactive"]
    vals["delta_g"] = vals["g_active"] - vals["g_inactive"]
    vals["residual"] = vals["delta_h"] - vals["delta_g"]
    return vals


def check_physical_sides(sides, logits, ce, z, step, slack):
    """Require all physical finite differences to lie in bounds with stated slack."""
    from itertools import product

    for i, k, coord in product(range(2), range(3), range(3)):
        vals = physical_sides(logits, ce, z, i, k, coord, step)
        for name, value in vals.items():
            lo, hi = sides[name]
            idx = (i, 3 * k + coord)

            assert D.from_float(lo[idx].item()) - slack <= value
            assert D.from_float(hi[idx].item()) + slack >= value


def test_nonuniform_multiclass_physical_function_values():
    """Nonuniform multiclass enclosures contain high-precision function differences."""
    h = [D(2), D(".5")]
    w = [[1, -1], [2, -3], [0, 1]]
    a = [[1, -1, 2], [0, 2, -1], [2, 1, 0], [1, 3, 2]]
    z = [D(-1), D(3), D(".25"), D(".5")]

    target, j = 2, 1
    p = point([2, 2], h, w, a, z, [True, True], [True, False, False], j, target)
    out = enclose_ce(p)

    def ce(logits):
        """Evaluate target cross-entropy using Decimal exponentials and logarithms."""
        return sum(zi.exp() for zi in logits).ln() - logits[target]

    def logits(path, u, v):
        """Evaluate the chosen physical perturbation path for the multiclass fixture."""
        return physical_logits(h, w, a, z, path, u, v)

    with localcontext() as ctx:
        ctx.prec = 130
        check_physical_sides(out["sides"], logits, ce, z, D("1e-24"), D("1e-42"))


def test_shape_mismatch_is_not_loss_of_precision():
    """Inconsistent readout dimensions raise an input error."""
    p = point([0], [1], [[1]], [[1], [0]], [0, 0], [True], [False])
    with pytest.raises(ValueError):
        enclose_ce(replace(p, a_exact=((F(1), F(2)), (F(0),))))
