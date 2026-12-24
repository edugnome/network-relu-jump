"""Recover the part of the Hessian jump missing from the Gauss–Newton jump.

The two smooth outputs differ by the switching preactivation times a fixed
readout column. Only the product of the two layers' weight and activation
increments survives mixed differentiation. For fixed input X = [x; 1], add
alpha * dV[j, i] * X to row i of the approximate gradient response for each
active i. This recovers the exact response without forming M (Theorem 1).
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import torch
from torch import Tensor

from relu_jump.hessian import numeric


def full_residual(
    x: Tensor, first_mask: Tensor, j: int, width_v: int, alpha: Tensor,
    *, bias_u: bool = True, bias_v: bool = True,
) -> Tensor:  # fmt: skip
    """Return E, the coefficient matrix of α e_jᵀ dV D dU x̄.

    Pass the input x in its original coordinates. For a biased first layer the
    function appends 1 to form x̄. Supply the Boolean first-layer mask, the
    zero-based switch index j and the scalar FP64 loss derivative alpha with
    respect to the output of unit j at a regular boundary.

    The columns for weights V[j,i] of active units have disjoint support in U and
    common norm |alpha| ||x̄||. A positive common norm gives exact rank equal to
    the number of active units.
    """
    numeric.fp64(x, 1, "x")

    numeric.fp64(alpha, 0, "alpha")
    valid_mask = first_mask.dtype == torch.bool and first_mask.device.type == "cpu"
    valid_mask = valid_mask and first_mask.ndim == 1 and bool(first_mask.numel())
    if not valid_mask:
        raise ValueError("first_mask must be a nonempty Boolean CPU vector")

    if type(j) is not int or type(width_v) is not int or not 0 <= j < width_v:
        raise ValueError("invalid switching index or V width")
    m = first_mask.numel()
    xb = torch.cat((x, x.new_ones(1))) if bias_u else x
    coeff = x.new_zeros((m, xb.numel(), width_v, m + int(bias_v)))

    i = first_mask.nonzero().flatten()
    if i.numel():
        coeff[i, :, j, i] = numeric.finite(alpha * xb, "T1 coefficients")
    return coeff.reshape(m * xb.numel(), -1)


@dataclass(frozen=True)
class Prediction:
    """Full residual and both jumps on first biases × incoming weights of j."""

    alpha: Tensor
    residual: Tensor
    delta_h_bw: Tensor | None
    delta_g_bw: Tensor | None


def predict_jump(
    x: Tensor, u: Tensor, v: Tensor, readout: Tensor,
    loss: Callable[[Tensor], Tensor], j: int,
) -> Prediction:  # fmt: skip
    """Predict on affine U → ReLU → affine V → ReLU → fixed affine logits.

    The preactivation of second-layer unit j alone vanishes, both exactly
    on the stored parameters and in FP64. Each layer may have a final bias
    column. The bias/weight slice requires U biases and excludes the V bias.
    The loss maps a single output vector to a twice differentiable scalar.
    """

    if torch.is_inference_mode_enabled():
        raise ValueError("differentiation is unavailable in inference mode")
    z1, z2, logits = numeric.checked_point(x, u, v, readout)
    numeric.check_switch(z1, z2, v, j)
    values = x, z1, z2, logits, v, readout, loss, j

    bias_u = u.shape[1] == x.numel() + 1
    bias_v = v.shape[1] == z1.numel() + 1
    return _predict_local(*values, bias_u=bias_u, bias_v=bias_v)


def _predict_local(
    x: Tensor, z1: Tensor, z2: Tensor, logits: Tensor, v: Tensor, readout: Tensor,
    loss: Callable[[Tensor], Tensor], j: int, *, bias_u: bool, bias_v: bool,
    audit_physical_alpha: Callable[[Tensor, Tensor], None] | None = None,
) -> Prediction:  # fmt: skip
    """Predict the residual and bias–weight slices from local loss derivatives."""

    d = z1 > 0
    h = z1.relu()
    w = v[:, : h.numel()]
    a = readout[:, : z2.numel()]
    numeric.fp64(loss(logits), 0, "loss")

    ell_grad = torch.func.grad(loss)
    q = a[:, j]  # derivative of logits w.r.t. the independently varied output
    grad = numeric.finite(ell_grad(logits), "loss logit gradient")
    alpha = numeric.finite(q @ grad, "alpha")

    # Distinguish a vanished contraction from a zero given the AD gradient.
    numeric.audit_affine(
        q[None, :], [Fraction(y) for y in grad.tolist()], alpha[None], "alpha"
    )

    if audit_physical_alpha is not None:
        audit_physical_alpha(grad, alpha)
    residual = full_residual(x, d, j, v.shape[0], alpha, bias_u=bias_u, bias_v=bias_v)
    active = z2 > 0
    active[j] = True

    branch = numeric.BackwardBranch(x, h, v, readout, active)

    if not bias_u:
        branch.check(logits, grad, None)  # The residual needs only the loss gradient.
        return Prediction(alpha, residual, None, None)

    # r = J(logits,b,+)^T ℓ''(logits) q. The inactive branch ignores w_j.
    logit_hessian, c_hidden = _curvature_action(ell_grad, logits, q, a)
    r = numeric.finite(d * (w.T @ (active * c_hidden)), "r")

    # On active indices the bias–weight block is alpha*I + r*h^T. Its Gram
    # matrix differs from alpha²*I by rank at most two (Theorem 3).
    delta_g_bw = numeric.finite(torch.outer(r, h), "T2 delta G")
    delta_h_bw = numeric.checked_difference(
        delta_g_bw, -alpha * torch.diag(d), "T2 delta H"
    )

    numeric.checked_difference(delta_h_bw, delta_g_bw, "T2 delta H - delta G")

    branch.check(logits, grad, logit_hessian)
    return Prediction(alpha, residual, delta_h_bw, delta_g_bw)


def _curvature_action(
    ell_grad: Callable[[Tensor], Tensor], logits: Tensor, q: Tensor, a: Tensor
) -> tuple[Tensor, Tensor]:
    """Return the output loss Hessian K and AᵀKq for readout column q."""

    logit_hessian = numeric.finite(
        torch.func.jacrev(ell_grad)(logits), "loss logit Hessian"
    )

    c_q = numeric.finite(logit_hessian @ q, "T2 curvature action")
    c_hidden = numeric.finite(a.T @ c_q, "T2 readout contraction")
    return logit_hessian, c_hidden
