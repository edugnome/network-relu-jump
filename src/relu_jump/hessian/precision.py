"""Enclose the signed mixed blocks of a cross-entropy loss at an exact root.

Work with class-score differences and cancel paths common to both ReLU
branches before rounding. Each first-layer row uses the unit augmented input
as its coordinate axis. Directed decimal arithmetic bounds the squared norms
before any conversion to binary64, independently of automatic differentiation.
"""

import decimal
import math
from collections.abc import Iterable, Sequence
from fractions import Fraction as F
from typing import Any, Literal, Protocol, TypedDict

import torch
from torch import Tensor

from relu_jump.events.algebraic import Scalar, compare
from relu_jump.hessian.numeric import NumericalUnresolved


class _Point(Protocol):
    """Exact boundary data required to enclose a cross-entropy loss block."""

    @property
    def x(self) -> Tensor:
        """Input vector before appending the constant bias coordinate."""
        ...

    @property
    def h_exact(self) -> tuple[Scalar, ...]:
        """Exact first-layer outputs before appending the bias coordinate."""
        ...

    @property
    def w_exact(self) -> tuple[tuple[Scalar, ...], ...]:
        """Second-layer weight rows with the bias column removed."""
        ...

    @property
    def a_exact(self) -> tuple[tuple[Scalar, ...], ...]:
        """Linear part of the readout, one row per class."""
        ...

    @property
    def z_exact(self) -> tuple[Scalar, ...]:
        """Common output scores including biases and any direct input connection."""
        ...

    @property
    def u_mask(self) -> tuple[bool, ...]:
        """Active first-layer units, fixed on both sides of the crossing."""
        ...

    @property
    def v_mask(self) -> tuple[bool, ...]:
        """Second-layer mask on the branch where unit j is inactive."""
        ...

    @property
    def j(self) -> int:
        """Zero-based index of the switching second-layer unit."""
        ...

    @property
    def label(self) -> int:
        """Target class in the original order of output scores."""
        ...


type Box = tuple[decimal.Decimal, decimal.Decimal]
type Sides = dict[str, tuple[Tensor, Tensor]]


class Enclosure(TypedDict):
    """Signed block bounds and the separately resolved relative matrix error."""

    sides: Sides
    eta_status: Literal["resolved", "undefined", "unresolved"]

    eta_f: float | None
    eta_interval: tuple[float, float] | None
    reason: str | None


_Z: Box = (decimal.Decimal(0), decimal.Decimal(0))
_I: Box = (decimal.Decimal(1), decimal.Decimal(1))


def _neg(a: Box) -> Box:
    """Negate an interval exactly, interchanging its endpoints."""
    return a[1].copy_negate(), a[0].copy_negate()


class _Arithmetic:
    """Finite intervals with local contexts and directed endpoint rounding.

    libmpdec rounds exp and sqrt to nearest. An inexact endpoint needs one
    further decimal neighbour in the outward direction. decimal.Decimal operators
    that implicitly consult the caller's context are avoided.
    """

    def __init__(self) -> None:
        """Isolate directed rounding and cache repeated coefficients for one point."""
        traps = [decimal.InvalidOperation, decimal.Overflow]
        traps.extend([decimal.Underflow, decimal.DivisionByZero])

        self.lo = decimal.Context(
            80, decimal.ROUND_FLOOR, Emin=-999999, Emax=999999, traps=traps
        )

        self.hi = self.lo.copy()
        self.hi.rounding = decimal.ROUND_CEILING
        self.values: dict[Scalar, Box] = {F(0): _Z, F(1): _I}
        self.roots: dict[F, Box] = {}

    def add(self, a: Box, b: Box) -> Box:
        """Round the lower sum down and the upper sum up."""
        if a == _Z:
            return b
        if b == _Z:
            return a

        return self.lo.add(a[0], b[0]), self.hi.add(a[1], b[1])

    def total(self, boxes: Iterable[Box]) -> Box:
        """Accumulate an iterable of intervals, with exact zero for an empty sum."""
        s = _Z
        for b in boxes:
            s = self.add(s, b)
        return s

    def mul(self, a: Box, b: Box) -> Box:
        """Select the extremal endpoint products according to both intervals' signs."""
        if a == _Z or b == _Z:
            return _Z
        if a == _I:
            return b

        if b == _I:
            return a
        left, h = a
        u, v = b
        down, up = self.lo.multiply, self.hi.multiply

        if u >= 0:
            return down(left, u if left >= 0 else v), up(h, v if h >= 0 else u)
        if v <= 0:
            return down(h, u if h >= 0 else v), up(left, v if left >= 0 else u)

        if left >= 0:
            return down(h, u), up(h, v)
        if h <= 0:
            return down(left, v), up(left, u)

        return min(down(left, v), down(h, u)), max(up(left, u), up(h, v))

    def square(self, a: Box) -> Box:
        """Enclose the square with lower bound zero if the interval spans zero."""
        left, h = a
        if left <= 0 <= h:
            v = max(left.copy_abs(), h)
            return _Z[0], self.hi.multiply(v, v)

        return self.mul(a, a)

    def div(self, a: Box, positive: Box) -> Box:
        """Divide by a strictly positive interval, accounting for numerator signs."""
        u, v = positive
        if u <= 0:
            raise NumericalUnresolved("interval divisor not separated from zero")

        left, h = a
        return self.lo.divide(left, v if left >= 0 else u), self.hi.divide(
            h, u if h >= 0 else v
        )

    def _trans(self, a: Box, square_root: bool) -> Box:
        """Widen inexact square roots or exponentials by one decimal neighbour."""
        lo, hi = self.lo, self.hi
        lo.flags[decimal.Inexact] = hi.flags[decimal.Inexact] = False
        lower = lo.sqrt(a[0]) if square_root else lo.exp(a[0])
        upper = hi.sqrt(a[1]) if square_root else hi.exp(a[1])

        if lo.flags[decimal.Inexact]:
            lower = max(_Z[0], lo.next_minus(lower))
        if hi.flags[decimal.Inexact]:
            upper = hi.next_plus(upper)
        return lower, upper

    def sqrt(self, a: Box) -> Box:
        """Enclose the nonnegative square root on its real domain."""
        return self._trans(a, True)

    def exp(self, a: Box) -> Box:
        """Enclose the exponential of a shifted class score."""
        return self._trans(a, False)

    def scalar(self, s: Scalar) -> Box:
        """Enclose an exact rational or quadratic coefficient in decimal arithmetic."""
        cached = self.values.get(s)
        if cached is not None:
            return cached

        if isinstance(s, F):
            n, d = decimal.Decimal(s.numerator), decimal.Decimal(s.denominator)
            result = self.lo.divide(n, d), self.hi.divide(n, d)
        else:
            result = self._surd(s)

        self.values[s] = result
        return result

    def _surd(self, s) -> Box:
        """Evaluate a quadratic irrational using its conjugate near cancellation."""
        if s.d not in self.roots:
            self.roots[s.d] = self.sqrt(self.scalar(s.d))
        b_root = self.mul(self.scalar(s.b), self.roots[s.d])

        # Rationalize an opposite-sign sum before loss of significance.
        if s.a * s.b < 0:
            denominator = self.add(
                self.scalar(abs(s.a)), b_root if s.b > 0 else _neg(b_root)
            )

            num = s.a * s.a - s.b * s.b * s.d
            return self.div(self.scalar(num if s.a > 0 else -num), denominator)
        return self.add(self.scalar(s.a), b_root)


def _binary(a: Box) -> tuple[float, float]:
    """Convert decimal bounds to a containing finite binary64 interval."""
    left, h = a
    lo, hi = float(left), float(h)
    if decimal.Decimal.from_float(lo) > left:
        lo = math.nextafter(lo, -math.inf)

    if decimal.Decimal.from_float(hi) < h:
        hi = math.nextafter(hi, math.inf)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise NumericalUnresolved("no finite binary64 outer endpoints")
    return lo, hi


def _check(p: _Point) -> None:
    """Match the dimensions, labels and masks to the exact hidden activations."""
    m, n, q = len(p.u_mask), len(p.v_mask), len(p.z_exact)
    error = "inconsistent physical event dimensions, indices or masks"
    if not (m and n and q) or type(p.j) is not int or type(p.label) is not int:
        raise ValueError(error)

    if not 0 <= p.j < n or not 0 <= p.label < q:
        raise ValueError(error)
    if len(p.h_exact) != m or len(p.w_exact) != n or len(p.a_exact) != q:
        raise ValueError(error)

    if any(len(w) != m for w in p.w_exact) or any(len(a) != n for a in p.a_exact):
        raise ValueError(error)
    if any(type(v) is not bool for v in (*p.u_mask, *p.v_mask)) or p.v_mask[p.j]:
        raise ValueError(error)

    invalid_x = p.x.dtype != torch.float64 or p.x.device.type != "cpu" or p.x.ndim != 1
    if invalid_x or not p.x.numel() or not torch.isfinite(p.x).all():
        raise ValueError("x must be a finite CPU FP64 vector")

    if any(
        compare(h, F(0)) != int(on) for h, on in zip(p.h_exact, p.u_mask, strict=True)
    ):
        raise ValueError("post-ReLU values disagree with U mask")


def _logit_chart(p: _Point):
    """Subtract a maximal score and its readout row, grouping exact ties."""
    z, q = p.z_exact, len(p.z_exact)
    pivot = 0

    for r in range(1, q):
        if compare(z[r] + (-z[pivot]), F(0)) > 0:
            pivot = r

    order = [pivot, *(r for r in range(q) if r != pivot)]
    target = order.index(p.label)

    c = [
        [v + (-w) for v, w in zip(p.a_exact[r], p.a_exact[pivot], strict=True)]
        for r in order
    ]

    groups: dict[Scalar, list[int]] = {}
    for r, old in enumerate(order):
        groups.setdefault(z[old] + (-z[pivot]), []).append(r)
    return c, target, groups


def _group_weights(ar: _Arithmetic, c, groups):
    """Share an exponential and sum readout contrasts for each tied group."""
    weights = [_Z] * len(c)
    group_data = []

    for shift, ids in groups.items():
        e = ar.exp(ar.scalar(shift))  # Remove the common logit in the exact field.
        for r in ids:
            weights[r] = e

        sums = [sum((c[r][k] for r in ids), F(0)) for k in range(len(c[0]))]
        group_data.append((e, F(len(ids)), sums))
    return weights, group_data


def _mean_contrast(ar: _Arithmetic, row, group_data, denom: Box):
    """Enclose the probability-weighted readout difference from one class."""
    values = []

    for k in range(len(row)):
        terms = (
            ar.mul(e, ar.scalar(sums[k] + (-(count * row[k]))))
            for e, count, sums in group_data
        )

        values.append(ar.div(ar.total(terms), denom))
    return values


def _head(
    p: _Point, ar: _Arithmetic
) -> tuple[list[list[Box]], list[list[Box]], list[Box]]:
    """Return readout contrasts, their curvature weights and the loss gradient."""
    c, target, groups = _logit_chart(p)

    weights, group_data = _group_weights(ar, c, groups)
    denom = ar.total(weights)
    probs = [ar.div(e, denom) for e in weights]

    # M_r = sum_s exp(z_s-shift) (A_s - A_r) / denom. Equal logits allow
    # exact signed grouping before exp, including true gradient cancellations.
    # This avoids 1-p_y and subtracting a rounded mean from a dominant row.
    means = [_mean_contrast(ar, row, group_data, denom) for row in c]
    # (K A)_r = -p_r M_r; row 0 of the contrast Jacobian is identically zero.
    ka = [[ar.mul(_neg(probs[r]), v) for v in means[r]] for r in range(1, len(c))]
    return [[ar.scalar(v) for v in row] for row in c[1:]], ka, means[target]


type Coeff = tuple[Box, Box]  # Dense coefficient times hbar, plus e_i coefficient.


def _branch_jacobians(ar: _Arithmetic, c, w, active, p: _Point, i: int, on: bool):
    """Return both Jacobian columns and their difference after cancellation."""
    ja, ji, dj = [], [], []

    for row in c:
        terms = [
            ar.mul(v, wk[i]) if on and mask else _Z
            for v, wk, mask in zip(row, w, active, strict=True)
        ]

        ja.append(ar.total(terms))
        ji.append(ar.total(v for k, v in enumerate(terms) if p.v_mask[k]))
        dj.append(terms[p.j])  # J_U+ - J_U- with shared terms cancelled.
    return ja, ji, dj


def _rows(p: _Point, ar: _Arithmetic) -> tuple[list[Coeff], list[Coeff], list[Coeff]]:
    """Masked physical Jacobians and mixed logit derivative, before ||xbar||."""
    c, ka, grad = _head(p, ar)
    w = [[ar.scalar(v) for v in row] for row in p.w_exact]
    active = [on or k == p.j for k, on in enumerate(p.v_mask)]

    plus: list[Coeff] = []
    minus: list[Coeff] = []
    delta: list[Coeff] = []

    def g(jac: Sequence[Box], col: int) -> Box:
        """Contract a Jacobian column with one column of the weighted readout."""
        return ar.total(ar.mul(du, kr[col]) for du, kr in zip(jac, ka, strict=True))

    for i, on in enumerate(p.u_mask):
        # dh_i = u_mask_i at unit xbar length. J_U,r = sum_mask C_rk W_ki;
        # J_V,rkl = mask_k C_rk hbar_l, with final V bias coordinate hbar_m = 1.
        ja, ji, dj = _branch_jacobians(ar, c, w, active, p, i, on)
        for k, enabled in enumerate(active):
            ga = g(ja, k) if enabled else _Z
            gi = g(ji, k) if p.v_mask[k] else _Z

            # Bilinearity cancels shared Jacobian paths before rounding.
            dg = ga if k == p.j else g(dj, k) if p.v_mask[k] else _Z
            # D_U D_V z has C[:,k] only for l=i and both masks on.
            ma = grad[k] if enabled and on else _Z
            mi = grad[k] if p.v_mask[k] and on else _Z

            plus.append((ga, ma))
            minus.append((gi, mi))
            delta.append((dg, ma if k == p.j else _Z))
    return plus, minus, delta


def _pair(lo: list[float], hi: list[float], m: int) -> tuple[Tensor, Tensor]:
    """Arrange paired FP64 bounds in reduced first-layer row order."""
    return (
        torch.tensor(lo, dtype=torch.float64, device="cpu").view(m, -1),
        torch.tensor(hi, dtype=torch.float64, device="cpu").view(m, -1),
    )


def _export(ar: _Arithmetic, p, h, length, rows, gkey, hkey, sides) -> None:
    """Expand row coefficients into signed Gauss–Newton and Hessian intervals."""
    m, n = len(p.u_mask), len(p.v_mask)
    gl = [0.0] * (m * n * (m + 1))
    gu = gl.copy()
    diag = []

    for ik, (g, mix) in enumerate(rows):
        i, start = ik // n, ik * (m + 1)
        if g != _Z:
            scaled = ar.mul(length, g)

            for coord, hl in enumerate(h):
                if hl != _Z:
                    gl[start + coord], gu[start + coord] = _binary(ar.mul(scaled, hl))

        if mix != _Z:
            # Add on the signed diagonal before conversion to float.
            val = ar.add(ar.mul(g, h[i]), mix)
            diag.append((start + i, _binary(ar.mul(length, val))))

    sides[gkey] = _pair(gl, gu, m)
    for idx, (low, high) in diag:
        gl[idx], gu[idx] = low, high
    sides[hkey] = _pair(gl, gu, m)


def _norms(ar: _Arithmetic, p, h, delta, length, sides) -> tuple[Box, Box]:
    """Store residual bounds and return squared norms without the common scale."""
    # ||xbar|| is strictly positive (U bias) and cancels in eta. Squaring the
    # already-cancelled jump avoids subtracting two large squared norms.
    m, n = len(p.u_mask), len(p.v_mask)
    squares = [ar.square(v) for v in h]
    b = ar.total(squares)

    other = [ar.total(v for k, v in enumerate(squares) if k != i) for i in range(m)]
    ll = [0.0] * (m * n * (m + 1))
    uu = ll.copy()
    e2 = h2 = _Z

    for ik, (g, mix) in enumerate(delta):
        i = ik // n
        if mix == _Z:
            h2 = ar.add(h2, ar.mul(ar.square(g), b))

        else:
            off_diagonal = ar.mul(ar.square(g), other[i])
            diagonal = ar.square(ar.add(ar.mul(g, h[i]), mix))
            h2 = ar.add(h2, ar.add(off_diagonal, diagonal))

            e2 = ar.add(e2, ar.square(mix))
            idx = ik * (m + 1) + i
            ll[idx], uu[idx] = _binary(ar.mul(length, mix))
    sides["residual"] = _pair(ll, uu, m)
    return e2, h2


def _ratio(ar: _Arithmetic, e2: Box, h2: Box, out: Enclosure) -> None:
    """Distinguish an undefined ratio from an inconclusive denominator bound."""
    if h2 == _Z and e2 == _Z:
        out["eta_status"] = "undefined"
        out["reason"] = "both jump norms are exactly zero"

    elif h2[0] <= 0:
        out["reason"] = "denominator norm is not separated from zero"
    else:
        _resolved_ratio(ar, e2, h2, out)


def _resolved_ratio(ar: _Arithmetic, e2: Box, h2: Box, out: Enclosure) -> None:
    """Report the midpoint only when the relative interval is narrow enough."""
    try:
        ratio = ar.sqrt(ar.div(e2, h2))
        lo, hi = out["eta_interval"] = _binary(ratio)

    except (decimal.DecimalException, NumericalUnresolved) as exc:
        out["reason"] = f"eta exceeds enclosure range: {exc}"
        return

    if lo == 0 and hi != 0:
        out["reason"] = "eta not separated from zero at available precision"

    elif hi - lo > 1e-12 * lo:
        out["reason"] = "eta enclosure exceeds relative width 1e-12"
    else:
        out["eta_status"] = "resolved"
        out["eta_f"] = lo + (hi - lo) * 0.5


def _enclose(p: _Point) -> Enclosure:
    """Build the four branch blocks, two differences, residual and eta together."""
    ar = _Arithmetic()
    h = [*(ar.scalar(v) for v in p.h_exact), _I]
    length = ar.sqrt(ar.scalar(sum((F(x) ** 2 for x in p.x.tolist()), F(1))))
    plus, minus, delta = _rows(p, ar)

    sides: Sides = {}

    branches = [
        (plus, "g_active", "h_active"),
        (minus, "g_inactive", "h_inactive"),
        (delta, "delta_g", "delta_h"),
    ]

    for rows, gkey, hkey in branches:
        _export(ar, p, h, length, rows, gkey, hkey, sides)
    e2, h2 = _norms(ar, p, h, delta, length, sides)

    out: Enclosure = dict(
        sides=sides, eta_f=None, eta_interval=None, eta_status="unresolved", reason=None
    )

    _ratio(ar, e2, h2, out)
    return out


def enclose_ce(point: _Point) -> dict[str, Any]:
    """Enclose seven signed blocks and their norm ratio for standard CE.

    compact.prepare owns geometry and event uniqueness. Arithmetic or matrix
    endpoints outside the finite domain raise NumericalUnresolved; an
    indeterminate ratio retains its independently enclosed matrix sides.
    """
    _check(point)
    if not math.nextafter(0.0, math.inf) > 0.0:
        raise NumericalUnresolved("binary64 subnormals disabled; cannot enclose")

    try:
        return dict(_enclose(point))

    except decimal.DecimalException as exc:
        raise NumericalUnresolved(
            f"directed CE arithmetic: {type(exc).__name__}"
        ) from exc
