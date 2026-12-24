"""Exact affine geometry in the rational or quadratic field of one event root.

The sign of a preactivation determines the local branch. Evaluate it at the
exact root before converting coefficients to FP64 for differentiation.
"""

from fractions import Fraction

from torch import Tensor

from relu_jump.events import algebraic
from relu_jump.events.schema import BranchEvidence

type Rows = list[list[algebraic.Scalar]]
_ZERO = Fraction(0)


def at(lo: Tensor, hi: Tensor, t: algebraic.Scalar) -> Rows:
    """Interpolate bias-last rows at the exact root, preserving endpoint order."""
    return [
        [algebraic.interpolate(x, y, t) for x, y in zip(a, b, strict=True)]
        for a, b in zip(lo.tolist(), hi.tolist(), strict=True)
    ]


def affine(rows: Rows, x: list[algebraic.Scalar]) -> list[algebraic.Scalar]:
    """Evaluate exact weight rows with their biases in the last column."""
    out = []
    for row in rows:
        value = row[-1]

        for w, xi in zip(row[:-1], x, strict=True):
            value = value + w * xi
        out.append(value)

    return out


def relu(x: list[algebraic.Scalar]) -> list[algebraic.Scalar]:
    """Retain positive algebraic entries and map the rest to rational zero."""
    return [v if algebraic.compare(v, _ZERO) > 0 else _ZERO for v in x]


def signs(x: list[algebraic.Scalar]) -> tuple[int, ...]:
    """Distinguish exact zeros from either sign without rounding the root."""
    return tuple(algebraic.compare(v, _ZERO) for v in x)


def matches_masks(
    first: tuple[int, ...], second: tuple[int, ...], b: BranchEvidence, j: int
) -> bool:
    """Require strict first gates and exactly one vanishing second preactivation."""
    if 0 in first or tuple(s > 0 for s in first) != b.u_mask or second[j] != 0:
        return False

    return all(
        s != 0 and (s > 0) == b.left_v[i] and (s > 0) == b.right_v[i]
        for i, s in enumerate(second)
        if i != j
    )
