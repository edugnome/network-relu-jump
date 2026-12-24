"""Signed complete mixed blocks against coordinate and joint-Hessian oracles."""

from collections.abc import Callable

import pytest
import torch
from block_cases import ce, check_signed, fp, rectangular_case
from torch import Tensor

import relu_jump.hessian.reference as reference
from relu_jump.hessian.analytic import full_residual, predict_jump


def test_signed_rectangular_coordinates_then_spectrum() -> None:
    """Signed residual coordinates agree before their plateau spectrum is tested."""
    x, u, v, a, j = rectangular_case()
    pred = predict_jump(x, u, v, a, ce, j)
    ref = reference.boundary_blocks(x, u, v, a, ce, j, column_chunk=3)

    h = (u[:, :-1] @ x + u[:, -1]).relu()

    logits = a[:, :-1] @ (v[:, :-1] @ h + v[:, -1]).relu() + a[:, -1]
    ell_z = logits.softmax(0) - fp([0, 1, 0])
    alpha = ell_z @ a[:, j]
    assert pred.alpha.item() == pytest.approx(alpha.item())
    expected = u.new_zeros((15, 18))

    for i in [0, 2, 3, 4]:
        expected[3 * i : 3 * i + 3, 6 * j + i] = alpha * fp([1, -0.5, 1])
    check_signed(pred.residual, ref.residual)
    check_signed(ref.residual, expected)

    with pytest.raises(AssertionError):
        check_signed(-pred.residual, ref.residual)
    assert torch.allclose(
        torch.linalg.svdvals(-pred.residual), torch.linalg.svdvals(pred.residual)
    )

    s = torch.linalg.svdvals(ref.residual)
    assert torch.allclose(s[:4], (alpha.abs() * 1.5).expand(4), atol=1e-10)
    assert s[4:].max() < 1e-10
    assert ref.residual.norm().item() == pytest.approx(3 * abs(alpha.item()))
    assert torch.linalg.matrix_rank(ref.delta_g, atol=1e-10) <= 2

    row, col = 2, 6 * j

    message = (
        f"signed [U,V] ({row},{col}): delta_H={ref.delta_h[row, col].item():+.16e} "
        f"delta_G={ref.delta_g[row, col].item():+.16e} "
    )

    message += (
        f"E_ref={ref.residual[row, col].item():+.16e} "
        f"E_pred={pred.residual[row, col].item():+.16e} "
        f"error_F={(pred.residual - ref.residual).norm().item():.3e}"
    )

    print(message)


def test_mixed_columns_on_both_branches_and_ordinary_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both boundary limits and ordinary points use mixed-column differentiation."""
    x, u, v, a, j = rectangular_case()

    calls: list[Tensor] = []
    original = reference.parameter_cross_hessian

    def traced(
        objective: Callable[[Tensor, Tensor], Tensor], uu: Tensor, vv: Tensor
    ) -> Tensor:
        """Record each computed mixed block without changing the differentiator."""
        block = original(objective, uu, vv)
        calls.append(block)

        return block

    monkeypatch.setattr(reference, "parameter_cross_hessian", traced)
    b = reference.boundary_blocks(x, u, v, a, ce, j)
    assert len(calls) == 2
    assert torch.equal(calls[0], b.active.h_uv)
    assert torch.equal(calls[1], b.inactive.h_uv)

    near_v = v.clone()
    near_v[j, -1] += 1e-3
    near = reference.ordinary_blocks(x, u, near_v, a, ce)
    assert len(calls) == 3 and torch.equal(calls[2], near.h_uv)


def test_mixed_hessian_against_joint_flat_dense_oracle() -> None:
    """Both frozen-mask mixed blocks match a jointly flattened dense Hessian."""
    x, u, v, a, j = rectangular_case()
    ref = reference.boundary_blocks(x, u, v, a, ce, j)
    d = fp([1, 0, 1, 1, 1])
    xb = torch.cat((x, x.new_ones(1)))

    theta = torch.cat((u.flatten(), v.flatten()))
    split = u.numel()
    for gate, side in [(1, ref.active), (0, ref.inactive)]:
        mask = fp([1, gate, 0])

        def objective(t: Tensor, mask: Tensor = mask) -> Tensor:
            """Evaluate frozen-mask loss in joint row-major coordinates."""
            uu, vv = t[:split].reshape_as(u), t[split:].reshape_as(v)
            h = torch.cat((d * (uu @ xb), xb[-1:]))
            y = torch.cat((mask * (vv @ h), xb[-1:]))
            return ce(a @ y)

        dense = torch.autograd.functional.hessian(objective, theta)[:split, split:]
        check_signed(side.h_uv, dense)
        assert dense.dtype == torch.float64 and dense.shape == (15, 18)
        assert dense.min() < -0.01 and dense.max() > 0.01
        assert torch.count_nonzero(side.h_uv[:, 12:]) == 0

        if not gate:
            assert torch.count_nonzero(side.h_uv[:, 6:12]) == 0

        message = (
            f"gate={gate}: mixed H[2,0]={side.h_uv[2, 0].item():+.16e}; "
            f"joint dense={dense[2, 0].item():+.16e}; "
        )

        message += (
            f"error_F={(side.h_uv - dense).norm().item():.3e}; "
            f"inactive row nnz={side.h_uv[:, 12:].count_nonzero().item()}"
        )
        print(message)


def test_fixed_layer_and_mixed_loss_curvature() -> None:
    """Fixed-layer ReLU curvature vanishes while mixed-layer curvature can remain."""
    x, u, v, a = fp([2]), fp([[0.5, 0]]), fp([[1.5, -1.5]]), fp([[-1, 0]])
    h = (u[:, :-1] @ x + u[:, -1]).relu()

    for offset in [-1e-3, 1e-3]:
        inside = v.clone()
        inside[:, -1] += offset
        local = reference.fixed_input_relu_output_hessian(h, inside)
        assert local is not None

        check_signed(local, fp([[0, 0], [0, 0]]))
        assert torch.count_nonzero(local) == 0
    with pytest.raises(ValueError, match="nondifferentiable"):
        reference.fixed_input_relu_output_hessian(h, v)

    b = reference.boundary_blocks(x, u, v, a, torch.sum, 0)
    check_signed(b.residual, fp([[-2, 0], [-1, 0]]))


_U_OBJECTIVES = (lambda u, v: u.new_zeros(()), lambda u, v: u.square().sum())
_V_OBJECTIVES = (lambda u, v: v.sum(), lambda u, v: v.square().sum())


@pytest.mark.parametrize("objective", _U_OBJECTIVES + _V_OBJECTIVES)
def test_constant_objective_has_zero_mixed_columns(
    objective: Callable[[Tensor, Tensor], Tensor],
) -> None:
    """Objectives depending on at most one layer have zero mixed Hessian columns."""
    _, u, v, _, _ = rectangular_case()

    actual = reference.parameter_cross_hessian(objective, u, v)
    check_signed(actual, u.new_zeros((u.numel(), v.numel())))


def test_zero_alpha_even_with_resolvable_g_jump() -> None:
    """A zero loss gradient nulls the residual despite a nonzero GGN jump."""
    x, u, v, a, j = rectangular_case()
    h = (u[:, :-1] @ x + u[:, -1]).relu()
    target = a[:, :-1] @ (v[:, :-1] @ h + v[:, -1]).relu() + a[:, -1]

    def loss(z: Tensor) -> Tensor:
        """Evaluate squared error against the boundary's own logits."""
        return 0.5 * (z - target).square().sum()

    p = predict_jump(x, u, v, a, loss, j)
    b = reference.boundary_blocks(x, u, v, a, loss, j)
    assert p.alpha == 0 and b.delta_g.norm() > 0.1
    check_signed(p.residual, b.residual)
    check_signed(b.residual, torch.zeros_like(b.residual))


@pytest.mark.parametrize("k", [0, 1, 3])
def test_zero_x_with_bias_and_small_active_counts(k: int) -> None:
    """At zero input, only active first-layer bias rows contribute to the residual."""
    x, u = fp([0]), fp([[2, -1], [-3, -1], [0.5, -1]])
    u[:k, 1] = 1
    v = fp([[1, -2, 3, 0]])

    v[0, -1] = -v[0, :-1] @ u[:, 1].relu()
    a = fp([[-1, 0]])

    def loss(z: Tensor) -> Tensor:
        """Sum logits to retain mixed network curvature without loss curvature."""
        return z.sum()

    p = predict_jump(x, u, v, a, loss, 0)
    b = reference.boundary_blocks(x, u, v, a, loss, 0)
    zeros = torch.zeros_like(b.residual)
    expected = zeros.clone()

    for i in range(k):
        expected[2 * i + 1, i] = -1
    check_signed(p.residual, b.residual)
    check_signed(b.residual, expected)
    assert torch.linalg.matrix_rank(b.residual, atol=1e-10) == k

    no_bias = full_residual(x, u[:, 1] > 0, 0, 1, p.alpha, bias_u=False)
    check_signed(no_bias, b.residual[0::2, :])
    check_signed(no_bias, zeros[0::2, :])


def test_regular_boundary_without_any_bias() -> None:
    """Bias-free layers support the full residual and omit the bias–weight slice."""
    x, u = fp([2]), fp([[0.5], [1], [-0.25]])
    v, a = fp([[2, -1, 3], [1, 1, 1]]), fp([[0.5, 1], [-0.5, 2]])
    p = predict_jump(x, u, v, a, ce, 0)
    b = reference.boundary_blocks(x, u, v, a, ce, 0)

    assert p.residual.shape == (3, 6) and p.residual.norm() > 0
    check_signed(p.residual, b.residual)
    assert p.delta_h_bw is None and p.delta_g_bw is None
    with pytest.raises(ValueError, match="bias"):
        b.bias_weight_slice(b.delta_h)


def test_both_hidden_permutations_relabel_the_full_signed_operator() -> None:
    """Hidden-neuron permutations relabel signed jump coordinates consistently."""
    x, u, v, a, j = rectangular_case()
    pu, pv = [4, 2, 0, 3, 1], [1, 2, 0]
    uc, vc = [*pu, 5], [*pv, 3]
    other_u, other_v, other_a = u[pu], v[pv][:, uc], a[:, vc]

    rows = torch.arange(u.numel()).reshape_as(u)[pu].flatten()
    cols = torch.arange(v.numel()).reshape_as(v)[pv][:, uc].flatten()
    old = reference.boundary_blocks(x, u, v, a, ce, j)
    new = reference.boundary_blocks(x, other_u, other_v, other_a, ce, pv.index(j))
    pred = predict_jump(x, other_u, other_v, other_a, ce, pv.index(j))

    check_signed(new.delta_h, old.delta_h[rows][:, cols])
    check_signed(new.delta_g, old.delta_g[rows][:, cols])
    check_signed(pred.residual, new.residual)


def test_ordinary_relu_approaches_the_two_separate_limits() -> None:
    """Ordinary blocks converge separately to active and inactive boundary limits."""
    x, u, v, a, j = rectangular_case()
    ref = reference.boundary_blocks(x, u, v, a, ce, j)
    with pytest.raises(ValueError, match="boundary"):
        reference.ordinary_blocks(x, u, v, a, ce)

    direction = torch.zeros_like(v)
    direction[[0, j], -1] = fp([0.5, 1])
    for sign, limit in [(1, ref.active), (-1, ref.inactive)]:
        errors: list[Tensor] = []

        for eps in [1e-2, 1e-4, 1e-6]:
            near = reference.ordinary_blocks(x, u, v + sign * eps * direction, a, ce)

            errors.append(
                torch.stack(
                    [(near.h_uv - limit.h_uv).norm(), (near.g_uv - limit.g_uv).norm()]
                )
            )

        assert (errors[0] > 1e-5).all()
        assert (errors[1] < 0.02 * errors[0]).all()
        assert (errors[2] < 0.02 * errors[1]).all()


@pytest.mark.parametrize("func", [reference.boundary_blocks, predict_jump])
def test_non_boundary_multiple_switches_or_wrong_precision_rejected(
    func: Callable[..., object],
) -> None:
    """Boundary APIs reject inference mode, wrong dtype, and nonregular geometry."""
    x, u, v, a, j = rectangular_case()

    with torch.inference_mode(), pytest.raises(ValueError, match="inference"):
        func(x, u, v, a, ce, j)
    with pytest.raises(ValueError, match="float64"):
        func(x.float(), u, v, a, ce, j)
    off = v.clone()

    off[j, -1] += 1e-6
    with pytest.raises(ValueError, match="boundary"):
        func(x, u, off, a, ce, j)
    joint = v.clone()
    joint[0] = v[j]

    with pytest.raises(ValueError, match="boundary"):
        func(x, u, joint, a, ce, j)

    with pytest.raises(ValueError, match="boundary"):
        func(x * 0, u[:, :-1], v, a, ce, j)


@pytest.mark.parametrize("activation", ["linear", "relu", "leaky_relu", "tanh"])
def test_fixed_input_hessian_matches_neuron_blocks(activation):
    """Neuronwise Hessians match analytic blocks and size limits retain gradients."""
    from relu_jump.hessian.layer import analytic_hessian, measure_block

    x = torch.tensor([[1.0, -0.5], [-2.0, 0.25]], dtype=torch.float64)
    w = x.new_tensor([[0.5, 0.75], [-0.5, 1.0]])
    b = x.new_tensor([0.25, -0.125])

    measured = measure_block(x, w, b, activation)
    expected = analytic_hessian(x, w, b, activation)
    torch.testing.assert_close(measured.hessian, expected, rtol=1e-12, atol=1e-14)
    assert measured.spectral.rank == (4 if activation == "tanh" else 0)

    limited = measure_block(x, w, b, activation, max_params=5)
    assert limited.hessian is None and limited.spectral.rank is None
    assert torch.equal(limited.gradient, measured.gradient)
