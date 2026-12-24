"""Evaluate affine expressions at an exact event time t* in Q(t*).

Rational results use Fraction. For irrational coefficients, exact comparisons
determine signs and binary64 rounding through cancellation.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from sys import float_info

from relu_jump.events.schema import ExactTime, _float_bits
from relu_jump.hessian.numeric import NumericalUnresolved


def _sign(x: F) -> int:
    """Return the exact sign of a rational coefficient."""
    return (x > 0) - (x < 0)


@dataclass(frozen=True, slots=True)
class _Surd:
    """a + b √d; b != 0 and d is a positive nonsquare in Q."""

    a: F
    b: F
    d: F

    def __add__(self, other: Scalar) -> Scalar:
        """Add within one quadratic field, retaining rational cancellation."""
        if isinstance(other, F):
            return _Surd(self.a + other, self.b, self.d)

        if self.d != other.d:
            raise ValueError("mixed root fields")
        return _pair(self.a + other.a, self.b + other.b, self.d)

    __radd__ = __add__

    def __mul__(self, other: Scalar) -> Scalar:
        """Multiply within one quadratic field and collapse a vanishing radical."""
        if isinstance(other, F):
            return _pair(self.a * other, self.b * other, self.d)

        if self.d != other.d:
            raise ValueError("mixed root fields")

        rational = self.a * other.a + self.b * other.b * self.d
        radical = self.a * other.b + self.b * other.a
        return _pair(rational, radical, self.d)

    __rmul__ = __mul__

    def __neg__(self) -> _Surd:
        """Reverse both coefficients without changing the quadratic field."""
        return _Surd(-self.a, -self.b, self.d)

    def compare(self, q: F) -> int:
        """Compare to a rational by exact squared magnitudes when signs differ."""
        a = self.a - q
        if _sign(a) == _sign(self.b) or not a:
            return _sign(self.b)

        # Opposite signs allow squaring magnitudes without losing the sign
        # of a + b*sqrt(d); all cancellation stays in rational arithmetic.
        return _sign(a) * _sign(a * a - self.b * self.b * self.d)


type Scalar = F | _Surd


def _pair(a: F, b: F, d: F) -> Scalar:
    """Return a rational when the radical coefficient cancels exactly."""
    return _Surd(a, b, d) if b else a


def root_value(t: ExactTime) -> Scalar:
    """Embed an exact event time in its rational or quadratic scalar field."""
    return t if isinstance(t, F) else _Surd(t.center, F(t.side), t.radical)


def compare(x: Scalar, q: F) -> int:
    """Return the exact ordering of a scalar and a rational reference."""
    return _sign(x - q) if isinstance(x, F) else x.compare(q)


def interpolate(before: float, after: float, t: Scalar) -> Scalar:
    """Interpolate stored binary64 endpoints at an exact segment coordinate."""
    lo, hi = F(before), F(after)
    return lo if lo == hi else lo + (hi - lo) * t


def relative_agreement(x: Scalar, actual: F, rtol: F) -> bool:
    """Same sign/zero and |actual-x| <= rtol |x|, with no absolute floor."""
    sign = compare(x, F(0))
    if _sign(actual) != sign:
        return False

    mag = -x if sign < 0 else x
    q = abs(actual)
    return compare(mag, q / (1 + rtol)) >= 0 and compare(mag, q / (1 - rtol)) <= 0


# One unit roundoff per coefficient keeps its local error below the forward
# check's 32-eps budget, including nonzero subnormal coefficients.
_U = F(1, 2**53)
_MAX = F(float_info.max)
_MAX_BITS = 0x7FEFFFFFFFFFFFFF


def _rounded_positive(mag: Scalar) -> float:
    """Round a positive scalar to binary64 using exact midpoint comparisons."""
    if isinstance(mag, F):
        return float(mag)

    # Positive binary64 encodings are ordered. Each midpoint is rational, so an
    # irrational root falls strictly on one side.
    lo, hi = 0, _MAX_BITS
    while hi - lo > 1:
        mid = (lo + hi) // 2

        if mag.compare(F(_float_bits(mid))) > 0:
            lo = mid
        else:
            hi = mid

    left, right = _float_bits(lo), _float_bits(hi)
    return left if mag.compare((F(left) + F(right)) / 2) < 0 else right


def coefficient(x: Scalar, name: str) -> float:
    """Nearest binary64 with an exact sign and relative-error admission test."""
    sign = compare(x, F(0))
    if not sign:
        return 0.0

    mag = x if sign > 0 else -x
    if compare(mag, _MAX) > 0:
        raise NumericalUnresolved(f"{name} outside finite FP64 coefficient domain")

    value = _rounded_positive(mag)
    if not relative_agreement(mag, F(value), _U):
        raise NumericalUnresolved(f"{name} loses sign or relative coefficient accuracy")
    return sign * value
