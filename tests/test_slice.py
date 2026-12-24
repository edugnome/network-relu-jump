"""Signed bias/weight slices against full AD, including spectral degeneracies."""

import pytest
import torch
from block_cases import ce, check_signed, fp, rectangular_case
from torch import Tensor

from relu_jump.hessian.analytic import predict_jump
from relu_jump.hessian.reference import boundary_blocks


def test_t2_signed_hessian_and_ggn_slices_before_plateau() -> None:
    """Signed bias/weight jumps agree before testing their low-rank plateau update."""
    x, u, v, a, j = rectangular_case()
    pred = predict_jump(x, u, v, a, ce, j)
    ref = boundary_blocks(x, u, v, a, ce, j)

    ub, vw = [2, 5, 8, 11, 14], [6, 7, 8, 9, 10]

    dh = ref.delta_h[ub][:, vw]
    dg = ref.delta_g[ub][:, vw]
    check_signed(ref.bias_weight_slice(ref.delta_h), dh)
    check_signed(ref.bias_weight_slice(ref.delta_g), dg)
    check_signed(ref.inactive.h_uv[ub][:, vw], torch.zeros_like(dh))

    check_signed(ref.inactive.g_uv[ub][:, vw], torch.zeros_like(dg))
    assert pred.delta_h_bw is not None and pred.delta_g_bw is not None
    check_signed(pred.delta_h_bw, dh)
    check_signed(pred.delta_g_bw, dg)
    d = fp([1, 0, 1, 1, 1])

    check_signed(dh - dg, pred.alpha * torch.diag(d))
    assert dg.norm() > 1e-2 and torch.linalg.matrix_rank(dg, atol=1e-10) == 1
    active = [0, 2, 3, 4]
    b = dh[active][:, active]
    k = len(active)

    rank_update = b.T @ b - pred.alpha.square() * torch.eye(k, dtype=b.dtype)
    assert torch.linalg.matrix_rank(rank_update, atol=1e-10) <= 2
    s = torch.linalg.svdvals(b)
    assert ((s - pred.alpha.abs()).abs() < 1e-10).sum() >= k - 2
    assert torch.linalg.matrix_rank(b, atol=1e-10) >= k - 1


@pytest.mark.parametrize("linear_coefficient", [-1.0, 0.0])
def test_t2_plateau_can_exceed_lower_bound_and_slice_can_vanish(
    linear_coefficient: float,
) -> None:
    """Linear losses permit a larger plateau, while zero slope nulls the slice."""
    x, u, v, a, j = rectangular_case()

    def loss(z: Tensor) -> Tensor:
        """Select a single logit's linear contribution without adding loss curvature."""
        return linear_coefficient * z[1]

    pred = predict_jump(x, u, v, a, loss, j)
    ref = boundary_blocks(x, u, v, a, loss, j)
    dh = ref.bias_weight_slice(ref.delta_h)
    dg = ref.bias_weight_slice(ref.delta_g)
    assert pred.delta_h_bw is not None and pred.delta_g_bw is not None

    check_signed(pred.delta_h_bw, dh)
    check_signed(pred.delta_g_bw, dg)
    check_signed(dg, torch.zeros_like(dg))
    alpha = linear_coefficient * a[1, j].item()
    check_signed(dh, alpha * torch.diag(fp([1, 0, 1, 1, 1])))

    if alpha:
        s = torch.linalg.svdvals(dh)
        assert (torch.abs(s - abs(alpha)) < 1e-10).sum() == 4 > 4 - 2

    else:
        check_signed(dh, torch.zeros_like(dh))
