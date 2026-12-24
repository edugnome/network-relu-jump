"""Check admission at FP64 rounding boundaries without approximate surd evaluation."""

import math
from fractions import Fraction as F
from sys import float_info

import pytest

from relu_jump.events.algebraic import coefficient, root_value
from relu_jump.events.schema import QuadraticTime
from relu_jump.hessian.numeric import NumericalUnresolved


@pytest.mark.parametrize("sign", [-1, 1])
def test_algebraic_neighbors_of_binary64_midpoint(sign: int) -> None:
    """Tiny algebraic offsets choose the correct side of a binary64 midpoint."""
    mid = F(1) + F(2) ** -53
    x = mid + F(2) ** -200 * root_value(QuadraticTime(F(0), F(1, 2), sign))
    rounded = 1.0 if sign < 0 else math.nextafter(1, math.inf)

    assert coefficient(x, "test") == rounded
    assert coefficient(-x, "test") == -rounded
    assert coefficient(mid, "test") == 1.0


def test_irrational_rounding_with_hundreds_of_cancelled_bits() -> None:
    """Rounding recovers the small representable remainder after surd cancellation."""
    x = root_value(QuadraticTime(F(-1), 1 + F(2) ** -800, 1))
    assert coefficient(x, "test") == 2.0**-801


def test_no_infinity_or_disappearing_nonzero_from_field() -> None:
    """Coefficient conversion refuses overflow and vanishing nonzero values."""
    t = root_value(QuadraticTime(F(0), F(1, 2), 1))
    for x in (F(float_info.max) + t, F(2) ** -1075 * t, F(2) ** -1075):
        with pytest.raises(NumericalUnresolved):
            coefficient(x, "test")

    assert coefficient(F(2) ** -1074, "test") == 2.0**-1074


def test_exact_geometry_keeps_quadratic_cancellation_and_zero_gate() -> None:
    """Exact affine and ReLU geometry preserve cancellation, zeros, and signs."""
    from relu_jump.hessian import geometry

    t = root_value(QuadraticTime(F(0), F(1, 2), 1))
    first = [F(1, 4) + t, F(-1)]
    hidden = geometry.relu(first)
    rows = [[F(-1, 4) + t, F(0), F(-7, 16)]]

    assert hidden == [F(1, 4) + t, F(0)]
    assert geometry.affine(rows, hidden) == [F(0)]
    assert geometry.signs(first) == (1, -1)
    assert geometry.relu([F(0), -t, t]) == [F(0), F(0), t]


def test_exact_interpolation_preserves_endpoint_order() -> None:
    """Rational interpolation respects row coordinates and endpoint ordering."""
    from block_cases import fp

    from relu_jump.hessian import geometry

    lo, hi = fp([[1, -2], [3, 4]]), fp([[4, 1], [6, 10]])
    assert geometry.at(lo, hi, F(1, 3)) == [[F(2), F(-1)], [F(4), F(6)]]
