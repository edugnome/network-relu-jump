"""Differentiate the two smooth continuations of a ReLU network in FP64.

The selected unit passes its preactivation through on one branch and returns
zero on the other. Differentiate before imposing the boundary equation:
constraining parameter offsets to the boundary would discard normal directions.
The loss Hessian and the Jacobian product use separate differentiation graphs.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import torch
from torch import Tensor

from relu_jump.hessian import numeric
from relu_jump.hessian.layer import measure_block


def fixed_input_relu_output_hessian(
    x: Tensor, layer: Tensor, *, max_params: int = 256
) -> Tensor | None:
    """Differentiate the sum of one layer's ReLU outputs at fixed input x.

    Coordinates are grouped by neuron, with the bias last. A kink raises
    ValueError; layers above max_params return None.
    """
    numeric.fp64(x, 1, "x")
    numeric.fp64(layer, 2, "affine layer")

    if layer.shape[1] != x.numel() + 1:
        raise ValueError("expected a biased affine layer")
    if torch.is_inference_mode_enabled():
        raise ValueError("differentiation is unavailable in inference mode")
    # Audit the same contiguous weights and linear kernel as the layer operator.
    w = layer[:, :-1].contiguous()

    b = layer[:, -1].contiguous()
    xb = x.contiguous().unsqueeze(0)

    exact_x = [Fraction(y) for y in x.tolist()]
    actual = torch.nn.functional.linear(xb, w, b)[0]
    numeric.audit_affine(layer, exact_x, actual, "layer preactivation")

    with torch.enable_grad():
        measured = measure_block(xb, w, b, "relu", max_params=max_params)
    numeric.finite(measured.value, "layer output sum")
    numeric.finite(measured.gradient, "layer gradient")
    native = measured.hessian

    if native is None:
        return None
    numeric.finite(native, "layer Hessian")
    # Reorder [all weights, all biases] into one weight-and-bias row per neuron.
    i = torch.arange(layer.numel(), device=x.device)
    order = torch.cat((i[: w.numel()].reshape_as(w), i[w.numel() :, None]), 1).flatten()

    return native[order[:, None], order]


@dataclass(frozen=True)
class SideBlocks:
    """Mixed blocks H_UV and G_UV for one smooth loss function."""

    h_uv: Tensor
    g_uv: Tensor


@dataclass(frozen=True)
class BoundaryBlocks:
    """Two limits evaluated at identical arguments. Every jump is active−inactive."""

    active: SideBlocks
    inactive: SideBlocks
    _u_bias: slice | None
    _v_row_weights: slice

    delta_h: Tensor = field(init=False, repr=False)
    delta_g: Tensor = field(init=False, repr=False)
    residual: Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Form both signed differences and resolve their residual at FP64 scale."""
        hp, hm = self.active.h_uv, self.inactive.h_uv
        gp, gm = self.active.g_uv, self.inactive.g_uv
        dh = numeric.checked_difference(hp, hm, "delta H")
        dg = numeric.checked_difference(gp, gm, "delta G")

        e = numeric.checked_difference(dh, dg, "delta H - delta G", hp, hm, gp, gm)
        object.__setattr__(self, "delta_h", dh)
        object.__setattr__(self, "delta_g", dg)
        object.__setattr__(self, "residual", e)

    def bias_weight_slice(self, mixed: Tensor) -> Tensor:
        """Select biases of U × incoming weights (no bias) of the switching row."""
        if self._u_bias is None:
            raise ValueError("U has no bias coordinates for T2")
        if mixed.shape != self.active.h_uv.shape:
            raise ValueError("expected the full [U,V] mixed matrix")

        return mixed[self._u_bias, self._v_row_weights]


def parameter_cross_hessian(
    objective: Callable[[Tensor, Tensor], Tensor],
    u: Tensor,
    v: Tensor,
) -> Tensor:
    """Compute the mixed Hessian of a single-example loss, column by column.

    Differentiate each V-gradient entry with respect to U. Rows index U and
    columns index V, both in row-major order. Constant and unused derivatives
    contribute exact zeros.
    """

    if torch.is_inference_mode_enabled():
        raise ValueError("differentiation is unavailable in inference mode")
    numeric.fp64(u, 2, "U")
    numeric.fp64(v, 2, "V")

    with torch.enable_grad():
        uu = u.detach().clone().requires_grad_()
        vv = v.detach().clone().requires_grad_()
        loss = objective(uu, vv)
        numeric.fp64(loss, 0, "loss")

        h = u.new_zeros((u.numel(), v.numel()))
        if not loss.requires_grad:
            return h
        grad_v = torch.autograd.grad(loss, vv, create_graph=True, allow_unused=True)[0]

        if grad_v is not None:
            numeric.finite(grad_v, "loss gradient in V")
        if grad_v is None or not grad_v.requires_grad:
            return h
        grad_v_flat = grad_v.reshape(-1)

        for j in range(v.numel()):
            col = torch.autograd.grad(
                grad_v_flat[j], uu, retain_graph=True, allow_unused=True
            )[0]

            if col is not None:
                h[:, j] = col.reshape(-1)
        return numeric.finite(h, "mixed H")


def _differentiate(
    logits_fn: Callable[[Tensor, Tensor], Tensor], u: Tensor, v: Tensor,
    loss: Callable[[Tensor], Tensor], column_chunk: int | None,
    branch: numeric.BackwardBranch,
) -> SideBlocks:  # fmt: skip
    """Compute H and G independently, then check roundoff on this branch."""

    if torch.is_inference_mode_enabled():
        raise ValueError("differentiation is unavailable in inference mode")

    if column_chunk is not None and (type(column_chunk) is not int or column_chunk < 1):
        raise ValueError("column_chunk must be a positive integer or None")
    logits = numeric.finite(logits_fn(u, v), "branch logits")
    numeric.fp64(loss(logits), 0, "loss")

    def objective(uu: Tensor, vv: Tensor) -> Tensor:
        """Compose the fixed branch with the loss before taking mixed derivatives."""
        return loss(logits_fn(uu, vv))

    h_uv = parameter_cross_hessian(objective, u, v)
    g_uv, logit_hessian = _mixed_ggn(logits_fn, u, v, loss, logits)
    grad = numeric.finite(
        torch.autograd.functional.jacobian(loss, logits.detach()), "loss logit gradient"
    )

    branch.check(logits, grad, logit_hessian)
    return SideBlocks(h_uv.detach(), g_uv.detach())


def _mixed_ggn(logits_fn, u, v, loss, logits) -> tuple[Tensor, Tensor]:
    """Return the mixed Jacobian product and the output-space loss Hessian."""
    logit_hessian = numeric.finite(
        torch.autograd.functional.hessian(loss, logits.detach()), "loss logit Hessian"
    )

    ju, jv = torch.func.jacrev(logits_fn, argnums=(0, 1))(u, v)
    numeric.finite(ju, "logit Jacobian in U")
    numeric.finite(jv, "logit Jacobian in V")

    g_uv = (
        ju.reshape(logits.numel(), -1).T
        @ logit_hessian
        @ jv.reshape(logits.numel(), -1)
    )

    numeric.finite(g_uv, "mixed G")
    return g_uv, logit_hessian


def boundary_blocks(
    x: Tensor, u: Tensor, v: Tensor, readout: Tensor,
    loss: Callable[[Tensor], Tensor], j: int, *, column_chunk: int | None = 32,
) -> BoundaryBlocks:  # fmt: skip
    """Compute the mixed blocks of H± and J±ᵀ ℓ'' J± at the same boundary point.

    x excludes any bias; a layer includes bias iff it has one extra column.
    Only the preactivation of second-layer unit j vanishes, both exactly on
    the stored parameters and in FP64. The branches fix all other gates and
    vary U and V independently. Rows index U entries and columns index V entries.
    The backend processes one Hessian column at a time for any valid column_chunk.
    """
    first, second, _ = numeric.checked_point(x, u, v, readout)

    numeric.check_switch(first, second, v, j)
    mask_u = first > 0

    def side(is_active: bool) -> SideBlocks:
        """Fix the switching row while retaining the other gates at the boundary."""
        mask_v = second > 0
        mask_v[j] = is_active

        def logits(uu: Tensor, vv: Tensor) -> Tensor:
            """Evaluate the smooth extension as both layers vary independently."""
            h = numeric.affine_value(uu, x) * mask_u
            return numeric.affine_value(readout, numeric.affine_value(vv, h) * mask_v)

        branch = numeric.BackwardBranch(x, first.relu(), v, readout, mask_v)
        return _differentiate(logits, u, v, loss, column_chunk, branch)

    u_bias = slice(x.numel(), None, u.size(1)) if u.size(1) > x.numel() else None
    start = j * v.size(1)
    return BoundaryBlocks(
        side(True), side(False), u_bias, slice(start, start + u.size(0))
    )


def ordinary_blocks(
    x: Tensor, u: Tensor, v: Tensor, readout: Tensor,
    loss: Callable[[Tensor], Tensor], *, column_chunk: int | None = 32,
) -> SideBlocks:  # fmt: skip
    """Compute both mixed blocks at a point strictly inside an activation region.

    Use a sequence of interior points approaching the boundary from each side to
    compare ordinary ReLU derivatives with the two smooth limits. The backend
    evaluates one Hessian column at a time.
    """
    first, second, _ = numeric.checked_point(x, u, v, readout)

    if (first == 0).any() or (second == 0).any():
        raise ValueError("ordinary ReLU control is not defined on a boundary")

    def logits(uu: Tensor, vv: Tensor) -> Tensor:
        """Recompute the actual ReLU states for the interior comparison."""
        h = torch.relu(numeric.affine_value(uu, x))
        return numeric.affine_value(readout, torch.relu(numeric.affine_value(vv, h)))

    branch = numeric.BackwardBranch(x, first.relu(), v, readout, second > 0)
    return _differentiate(logits, u, v, loss, column_chunk, branch)
