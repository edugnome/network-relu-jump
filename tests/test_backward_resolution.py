"""Physical coordinate checks for backward cancellation, independent of AD."""

import math
from collections.abc import Callable
from fractions import Fraction
from itertools import product

import pytest
import torch
from block_cases import fp
from torch import Tensor

from relu_jump.events.detection import scan_segment
from relu_jump.hessian.analytic import predict_jump
from relu_jump.hessian.numeric import NumericalUnresolved
from relu_jump.hessian.reference import boundary_blocks, ordinary_blocks


def assert_entries(got: Tensor, want: Tensor) -> None:
    """Require every signed entry to agree within a fixed absolute tolerance."""
    torch.testing.assert_close(got, want, rtol=0, atol=1e-11)


def checked(fn: Callable[[], None], must_measure: bool) -> None:
    """Permit precision failures for optional measurements."""
    try:
        fn()

    except NumericalUnresolved as exc:
        assert not must_measure

        print(f"{fn.__name__}: {exc.status} ({exc})")

    else:
        print(f"{fn.__name__}: correct")


_ORDERS = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]


@pytest.mark.parametrize("standard_ce,order", tuple(product([True, False], _ORDERS)))
@pytest.mark.parametrize("exponent,signal", [(5, 8), (58, 8), (60, -16)])
def test_signed_ce_permutations_and_both_sides(
    standard_ce: bool, order: tuple[int, ...], exponent: int, signal: int
) -> None:
    """Permuted cancelling paths give physical signed blocks or explicit refusal."""

    n, b = 2**exponent, 256 if exponent == 60 else 128
    rows = ((signal, -signal), (n, -n + b), (-n, n + b))

    j = order.index(0)
    x, u = fp([0]), fp([[0, 1]])
    v = fp([rows[k] for k in order])
    a = fp([[1, 1, 1, -2 * b], [0, 0, 0, 0]])
    left, right = v.clone(), v.clone()

    left[j, -1] -= 1
    right[j, -1] += 1
    scan = scan_segment(x, u, left, u, right)
    assert scan.status == "eligible" and scan.roots[0].exact_time == Fraction(1, 2)

    def loss(z: Tensor) -> Tensor:
        """Both expressions compute cross-entropy for the second class."""
        if standard_ce:
            return torch.nn.functional.cross_entropy(z[None, :], torch.tensor([1]))
        return z.logsumexp(0) - z[1]

    def hand(active: bool, p: float) -> tuple[Tensor, Tensor]:
        """Derive branch Hessian and GGN entries from masks and class probability."""
        mask = [int(active or row != j) for row in range(3)]

        du = sum(rows[k][0] * m for k, m in zip(order, mask, strict=True))
        g = fp([[0] * 6, [du * p * (1 - p) * m for m in mask for _ in range(2)]])
        h = g.clone()

        h[1, ::2] += fp([p * m for m in mask])
        return h, g

    hp, gp = hand(True, 0.5)
    hm, gm = hand(False, 0.5)
    dh, dg = hp - hm, gp - gm
    eta = float((dh - dg).norm() / dh.norm())

    if signal == 8:
        assert eta == pytest.approx(1 / math.sqrt(105), abs=1e-15)

    def reference() -> None:
        """Compare both boundary limits and their jumps with hand-derived entries."""
        r = boundary_blocks(x, u, v, a, loss, j)

        pairs = [(r.active.h_uv, hp), (r.active.g_uv, gp)]
        pairs += [(r.inactive.h_uv, hm), (r.inactive.g_uv, gm)]
        pairs += [(r.delta_h, dh), (r.delta_g, dg)]

        for got, want in pairs:
            assert_entries(got, want)

        assert float(r.residual.norm() / r.delta_h.norm()) == pytest.approx(eta)

    def predictor() -> None:
        """Compare predicted bias/weight jumps and full residual with signed entries."""
        p = predict_jump(x, u, v, a, loss, j)
        assert p.delta_h_bw is not None and p.delta_g_bw is not None
        assert_entries(p.delta_h_bw, dh[1:, 2 * j : 2 * j + 1])
        assert_entries(p.delta_g_bw, dg[1:, 2 * j : 2 * j + 1])

        assert_entries(p.residual, dh - dg)

    def ordinary_plus() -> None:
        """Compare the active ordinary point with its nonuniform class probability."""
        r = ordinary_blocks(x, u, right, a, loss)
        h, g = hand(True, 1 / (1 + math.exp(-1)))
        assert_entries(r.h_uv, h)
        assert_entries(r.g_uv, g)

    def ordinary_minus() -> None:
        """Compare the inactive ordinary point with its equal-logit derivatives."""
        r = ordinary_blocks(x, u, left, a, loss)
        h, g = hand(False, 0.5)
        assert_entries(r.h_uv, h)
        assert_entries(r.g_uv, g)

    for fn in (reference, predictor, ordinary_plus, ordinary_minus):
        checked(fn, must_measure=exponent == 5)


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0)])
@pytest.mark.parametrize("method", ["predict", "reference"])
def test_loss_curvature_contraction_with_ordinary_size_jacobians(
    method: str, order: tuple[int, ...]
) -> None:
    """Cancelling loss curvature gives physical contractions or explicit refusal."""

    k = fp([[8, 2**58, -(2**58)][i] for i in order])

    def loss(z: Tensor) -> Tensor:
        """Combine diagonal cancelling curvature with a unit class-gradient term."""
        return 0.5 * (k * z.square()).sum() + z[order.index(0)]

    x, u, v, a = fp([0]), fp([[0, 1]]), fp([[1, -1]]), fp([[1], [1], [1]])

    def measure() -> None:
        """Require the surviving curvature contribution in predicted or full blocks."""
        if method == "predict":
            p = predict_jump(x, u, v, a, loss, 0)
            assert p.delta_g_bw is not None and p.delta_h_bw is not None
            assert_entries(p.delta_g_bw, fp([[8]]))

            assert_entries(p.delta_h_bw, fp([[9]]))

        else:
            b = boundary_blocks(x, u, v, a, loss, 0)
            assert_entries(b.active.g_uv, fp([[0, 0], [8, 8]]))
            assert_entries(b.active.h_uv, fp([[0, 0], [9, 8]]))

            assert (
                b.inactive.g_uv.count_nonzero() == b.inactive.h_uv.count_nonzero() == 0
            )

    checked(measure, must_measure=False)


@pytest.mark.parametrize("n", [32, 2**58])
@pytest.mark.parametrize("target", [0, 1])
def test_shared_readout_path_invariant_contrast(n: int, target: int) -> None:
    """Shared readout paths preserve class contrast or trigger numerical refusal."""
    x, u, v = fp([0]), fp([[0, 1]]), fp([[8, -8], [n, -n + 128]])
    alpha = 0.5 - (target == 0)

    for shared in (0, 1):
        a = fp([[1, shared, -128 * shared], [0, shared, -128 * shared]])

        def loss(z: Tensor) -> Tensor:
            """Evaluate target cross-entropy in the shared-path control."""
            return z.logsumexp(0) - z[target]

        def reference(a: Tensor = a) -> None:
            """Require shared paths to leave the signed boundary blocks unchanged."""
            b = boundary_blocks(x, u, v, a, loss, 0)
            assert_entries(b.active.g_uv, fp([[0] * 4, [2, 2, 0, 0]]))
            assert_entries(b.active.h_uv, fp([[0] * 4, [2 + alpha, 2, 0, 0]]))

            assert (
                b.inactive.h_uv.count_nonzero() == b.inactive.g_uv.count_nonzero() == 0
            )

        def predictor(a: Tensor = a) -> None:
            """Require shared paths to leave predicted bias/weight jumps unchanged."""
            p = predict_jump(x, u, v, a, loss, 0)
            assert p.delta_g_bw is not None and p.delta_h_bw is not None
            assert_entries(p.delta_g_bw, fp([[2]]))
            assert_entries(p.delta_h_bw, fp([[2 + alpha]]))

        for fn in (predictor, reference):
            checked(fn, must_measure=n == 32)


@pytest.mark.parametrize("offset", [32, 2**56])
def test_common_logit_offset_does_not_certify_small_loss_derivatives(
    offset: int,
) -> None:
    """Shared logit offsets preserve resolved nonzero loss derivatives."""
    x, u, v = fp([0]), fp([[0, 1]]), fp([[1, -1]])

    a = fp([[1, offset], [0, offset]])

    def loss(z: Tensor) -> Tensor:
        """Evaluate the second-class loss with the common offset intact."""
        return z.logsumexp(0) - z[1]

    def reference() -> None:
        """Require nonzero curvature and mixed-gradient entries despite the offset."""
        b = boundary_blocks(x, u, v, a, loss, 0)
        assert_entries(b.active.g_uv, fp([[0, 0], [0.25, 0.25]]))
        assert_entries(b.active.h_uv, fp([[0, 0], [0.75, 0.25]]))

    def predictor() -> None:
        """Require the predicted contrast and both jumps despite the common offset."""
        p = predict_jump(x, u, v, a, loss, 0)
        assert p.delta_g_bw is not None and p.delta_h_bw is not None
        assert_entries(p.alpha, torch.tensor(0.5, dtype=torch.float64))
        assert_entries(p.delta_g_bw, fp([[0.25]]))

        assert_entries(p.delta_h_bw, fp([[0.75]]))

    for fn in (reference, predictor):
        checked(fn, must_measure=offset == 32)
