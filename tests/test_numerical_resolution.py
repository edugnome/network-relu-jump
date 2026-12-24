"""Numerical counterexamples with independently derived reference values."""

import math
from collections.abc import Callable
from fractions import Fraction as F

import pytest
import torch
from block_cases import ce, fp
from torch import Tensor

from relu_jump.events.detection import scan_segment
from relu_jump.hessian.analytic import predict_jump
from relu_jump.hessian.reference import SideBlocks, boundary_blocks, ordinary_blocks


def unresolved(exc: ArithmeticError) -> None:
    """Require a numerical resolution failure on mathematically valid input."""
    from relu_jump.hessian.numeric import NumericalUnresolved

    assert isinstance(exc, NumericalUnresolved) and exc.status == "unresolved"
    assert not isinstance(exc, ValueError)
    print(f"unresolved: {exc}")


def quadratic(z: Tensor) -> Tensor:
    """Sum linear and half-squared logit terms to retain both loss derivatives."""
    return (z + 0.5 * z.square()).sum()


def cancellation_crossing() -> tuple[Tensor, Tensor, Tensor]:
    """Build a genuine crossing whose first-layer affine values suffer cancellation."""
    x = fp([1 + 2**-52])
    w = 3 * 2**51
    u = fp([[w, -w], [w, -w]])
    v = fp([[1, -1, 0]])

    v0, v1 = v.clone(), v.clone()
    v0[0, -1], v1[0, -1] = -1, 1
    event = scan_segment(x, u, v0, u, v1)
    assert event.status == "eligible" and event.roots[0].fraction == 0.5
    assert w * (F(x.item()) - 1) == F(3, 2)

    return x, u, v


@pytest.mark.parametrize("use_predictor", [False, True])
def test_true_boundary_slice_or_unresolved(use_predictor: bool) -> None:
    """A cancellation boundary yields physical bias/weight entries or refusal."""
    x, u, v = cancellation_crossing()

    try:
        if use_predictor:
            dh = predict_jump(x, u, v, fp([[1]]), quadratic, 0).delta_h_bw

        else:
            b = boundary_blocks(x, u, v, fp([[1]]), quadratic, 0)

            dh = b.bias_weight_slice(b.delta_h)

    except ArithmeticError as exc:
        unresolved(exc)
        return
    assert dh is not None

    torch.testing.assert_close(dh, fp([[2.5, 1.5], [-1.5, -0.5]]), atol=0, rtol=0)


def test_ce_ratio_or_unresolved_not_the_wrong_side_of_point_one() -> None:
    """Cancellation yields the correct cross-entropy ratio or an unresolved result."""
    x, u, v = cancellation_crossing()

    exact = math.sqrt(32 / (32 + 2 * 16**2 * (2 * 1.5**2 + 1)))
    assert exact == pytest.approx(0.105999788000636, abs=1e-15, rel=0)
    print(f"physical CE eta={exact:.15f}")

    try:
        b = boundary_blocks(x, u, v, fp([[8], [0]]), ce, 0)

    except ArithmeticError as exc:
        unresolved(exc)
        return

    measured = (b.residual.norm() / b.delta_h.norm()).item()
    assert measured == pytest.approx(exact, abs=1e-12, rel=0)


@pytest.mark.parametrize("measure", [boundary_blocks, predict_jump])
def test_no_standalone_phantom_boundary(measure: Callable) -> None:
    """Exact evaluation rejects a boundary created by rounding."""
    x, u = fp([1]), fp([[1, 2**-53]])
    v = fp([[2**53, -(2**53)]])
    assert 2**53 * (F(1) + F(2) ** -53) - 2**53 == 1

    with pytest.raises(ArithmeticError) as err:
        measure(x, u, v, fp([[1]]), torch.sum, 0)
    unresolved(err.value)


@pytest.mark.parametrize("method", ["boundary", "predict", "ordinary"])
def test_exact_kink_lost_in_rounded_mask_is_not_an_interior_point(method: str) -> None:
    """A true kink remains ineligible for the interior-point calculation."""
    x, u = fp([1]), fp([[1, 2**-53], [0, 1]])
    v, a = fp([[2**53, -1, -(2**53)]]), fp([[1]])
    assert 2**53 * (F(1) + F(2) ** -53) - 1 - 2**53 == 0

    with pytest.raises(ArithmeticError) as err:
        if method == "ordinary":
            ordinary_blocks(x, u, v, a, quadratic)

        else:
            (boundary_blocks if method == "boundary" else predict_jump)(
                x, u, v, a, quadratic, 0
            )

    unresolved(err.value)


@pytest.mark.parametrize("stage", ["U", "V", "readout"])
@pytest.mark.parametrize("method", ["predict", "boundary", "ordinary"])
def test_all_affine_values_checked_before_loss(stage: str, method: str) -> None:
    """Every affine stage must be accurate before the loss sees physical logits."""
    x, w = fp([1 + 2**-52]), 3 * 2**51
    offset = int(method == "ordinary")

    u = fp([[w, -w]]) if stage == "U" else fp([[1, 0]])
    v = fp([[0, offset], [w, -w] if stage == "V" else [1, 0]])
    a = fp([[0, w, -w] if stage == "readout" else [0, 1, 0]])

    def loss(z: Tensor) -> Tensor:
        """Reject inaccurate physical logits before evaluating a linear objective."""
        assert z.item() == 1.5, "loss evaluated at inaccurate physical logits"
        return z.sum()

    try:
        if method == "ordinary":
            ordinary_blocks(x, u, v, a, loss)

        else:
            (predict_jump if method == "predict" else boundary_blocks)(
                x, u, v, a, loss, 0
            )

    except ArithmeticError as exc:
        unresolved(exc)


@pytest.mark.parametrize("method", ["predict", "boundary", "ordinary"])
def test_finite_loss_overflowed_curvature_is_unresolved(method: str) -> None:
    """Curvature can overflow even at a finite loss."""
    x, u, v, a = fp([0]), fp([[0, 1]]), fp([[1, -1]]), fp([[1e200]])

    def loss(z: Tensor) -> Tensor:
        """Evaluate half the squared logit norm with unit loss curvature."""
        return 0.5 * z.square().sum()

    with pytest.raises(ArithmeticError) as err:
        if method == "ordinary":
            v[0, -1] += 2**-52

            target = a[:, 0] * (v[0, -1] + 1)
            ordinary_blocks(x, u, v, a, lambda z: loss(z - target))

        else:
            (predict_jump if method == "predict" else boundary_blocks)(
                x, u, v, a, loss, 0
            )

    unresolved(err.value)


def test_nonfinite_ggn_independently_of_mixed_h_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A nonfinite Gauss–Newton block invalidates the branch measurement."""

    monkeypatch.setattr(
        "relu_jump.hessian.reference.parameter_cross_hessian",
        lambda objective, u, v: u.new_zeros((u.numel(), v.numel())),
    )

    with pytest.raises(ArithmeticError, match="mixed G") as err:
        boundary_blocks(
            fp([0]), fp([[0, 1]]), fp([[1, -1]]), fp([[1e200]]), quadratic, 0
        )
    unresolved(err.value)


def huge_linear(z: Tensor) -> Tensor:
    """Apply a large linear slope to provoke backward coefficient overflow."""
    return (z * 2.0**700).sum()


def squared(z: Tensor) -> Tensor:
    """Evaluate half the squared logit norm with no linear gradient term."""
    return 0.5 * z.square().sum()


def huge_quadratic(z: Tensor) -> Tensor:
    """Scale the curved objective close to the binary64 upper range."""
    return (3 * 2.0**1022) * quadratic(z)


@pytest.mark.parametrize("field", ["alpha", "T1", "r", "T2 G", "T2 H"])
def test_predictor_fails_closed_on_overflow(field: str) -> None:
    """Overflow in any predicted coefficient or block produces explicit refusal."""
    x, u, v, a = fp([0]), fp([[0, 1]]), fp([[1, -1]]), fp([[1]])
    loss: Callable[[Tensor], Tensor] = torch.sum

    if field == "alpha":
        a[0, 0] = 2.0**700

        loss = huge_linear

    elif field == "T1":
        a[0, 0], x[0] = 2.0**300, 2.0**800

    elif field == "r":
        v[0, 0], v[0, 1], a[0, 0] = 2.0**600, -(2.0**600), 2.0**300

        loss = quadratic

    elif field == "T2 G":
        u[0, 1], v[0, 0], v[0, 1], a[0, 0] = 2.0**600, 2.0**-200, -(2.0**400), 2.0**320

        loss = squared

    else:
        loss = huge_quadratic
    with pytest.raises(ArithmeticError) as err:
        predict_jump(x, u, v, a, loss, 0)

    unresolved(err.value)


@pytest.mark.parametrize("measure", [boundary_blocks, predict_jump])
def test_lost_unit_at_genuine_kink_not_reported_as_zero(measure: Callable) -> None:
    """Losing a unit mixed term to cancellation triggers a precision failure."""
    x, u, v, a = fp([0]), fp([[0, 1]]), fp([[2**56, -(2**56)]]), fp([[1]])

    with pytest.raises(ArithmeticError) as err:
        measure(x, u, v, a, quadratic, 0)

    unresolved(err.value)


@pytest.mark.parametrize("field", ["delta_h", "delta_g", "residual"])
def test_finite_side_blocks_can_overflow_at_subtraction(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Subtracting finite branch matrices can overflow the jump or residual."""
    zero = torch.zeros(2, 2, dtype=torch.float64)

    big = torch.full_like(zero, 2.0**1023)
    active = SideBlocks(big if field != "delta_g" else zero, -big)
    inactive = SideBlocks(
        -big if field == "delta_h" else zero, big if field == "delta_g" else zero
    )

    sides = iter([active, inactive])
    monkeypatch.setattr(
        "relu_jump.hessian.reference._differentiate", lambda *args: next(sides)
    )

    with pytest.raises(ArithmeticError) as err:
        boundary_blocks(fp([0]), fp([[0, 1]]), fp([[1, -1]]), fp([[1]]), quadratic, 0)
    unresolved(err.value)


def test_example_zero_denominator_is_undefined_not_zero_relative_error() -> None:
    """A zero Hessian jump leaves the relative error undefined."""
    from relu_jump.hessian.example import measure

    data = dict(x=[0], U=[[0, 1]], V=[[1, -1]], readout=[[0, 0], [0, 0]])
    data.update(neuron=0, label=1)
    result = measure(data)

    assert result["eta"] is None
    assert result["M"] == [[0, 0], [0, 0]]
    assert result["M_G"] == result["E"] == result["M"]
