"""Check fixed-event response ranges using independent full-coordinate AD.

M is the active-minus-inactive mixed Hessian jump, N denotes the corresponding
Gauss--Newton jump M_G, and E = M - N. Directional ratios use the same normalized
V perturbation, including its bias column.
"""

import json

import torch


def operators(k, loss_kind):
    """Use k active first-layer units, one inactive unit and a zero V switch.

    Flattened U coordinates index rows; flattened V coordinates index columns.
    The loss changes sensitivity or curvature without changing the boundary.
    """
    X = torch.tensor([1.0, -2.0, 1.0])
    U = torch.zeros(k + 1, len(X))
    U[:k, -1] = 1
    U[k, -1] = -1

    V = torch.zeros(2, k + 2)
    V[0, 0] = 1
    V[0, -1] = -1
    V[1, 0] = -1
    V[1, -1] = 2

    def fn(u, v, on):
        """Evaluate the common scalar output with one switch forced on or off."""
        a = v @ torch.cat([torch.relu(u @ X), torch.ones(1)])
        return a[1] + int(on) * a[0]

    def loss(z):
        """Select a linear or quadratic loss with fixed boundary sensitivity."""
        if loss_kind == "linear":
            return z
        return (z - int(loss_kind == "stationary")) ** 2 / 2

    def branch(on):
        """Return full-coordinate Hessian and GGN blocks for one smooth branch."""

        def q(u, v):
            """Differentiate physical U,V arrays on the chosen smooth branch."""
            return fn(u, v, on)

        z = q(U, V)
        assert z == 1
        h = torch.autograd.functional.hessian(lambda u, v: loss(q(u, v)), (U, V))[0][1]
        h = h.reshape(U.numel(), V.numel())

        du, dv = torch.autograd.functional.jacobian(q, (U, V))
        K = torch.autograd.functional.hessian(loss, z)
        return h, K * torch.outer(du.flatten(), dv.flatten())

    plus, minus = branch(True), branch(False)
    M, N = [x - y for x, y in zip(plus, minus, strict=True)]
    return M, N, M - N, V


def _response_range(k):
    """Exhibit unbounded response ratios along normalized V directions."""
    M, N, E, V = operators(k, "quadratic")
    assert torch.linalg.matrix_rank(M) == torch.linalg.matrix_rank(E) == k
    switch_columns = N[:, : V.shape[1]]
    assert torch.count_nonzero(switch_columns) == 0 and torch.count_nonzero(N) > 0

    # d0 selects bias columns, where E vanishes. u selects a switch weight
    # and its compensating bias, killing N while producing the same M response.
    d0 = torch.zeros_like(V)
    d0[:, -1] = 1
    u = torch.zeros_like(V)
    u[0, 0] = 1
    u[0, -1] = -1

    d0, u = d0.flatten(), u.flatten()
    y = N @ d0
    assert torch.count_nonzero(y) > 0 and torch.equal(E @ u, y)
    assert torch.equal(M @ d0, M @ u) and torch.count_nonzero(N @ u) == 0

    null_direction = d0 - u
    assert torch.count_nonzero(M @ null_direction) == 0
    assert torch.count_nonzero(E @ null_direction) > 0

    # M(d0-tu)=(1-t)y and E(d0-tu)=-ty, so the ratio covers [0,infinity).
    # Normalization preserves that ratio and keeps directions comparable.
    for t in (0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0 - 2**-10):
        d = d0 - t * u
        assert torch.equal(M @ d, (1 - t) * y) and torch.equal(E @ d, -t * y)

        d = d / d.norm()
        ratio = float((E @ d).norm() / (M @ d).norm())
        assert abs(ratio - t / (1 - t)) <= 1e-10 * max(1, ratio)


def _zero_curvature(k):
    """A linear loss gives zero Gauss–Newton jump and a nonzero residual."""
    M, N, E, V = operators(k, "linear")
    assert torch.count_nonzero(N) == 0
    assert torch.equal(E, M) and torch.count_nonzero(E) > 0


def _zero_sensitivity(k):
    """At zero sensitivity the Gauss–Newton jump equals the nonzero Hessian jump."""
    M, N, E, V = operators(k, "stationary")
    assert torch.count_nonzero(E) == 0
    assert torch.equal(M, N) and torch.count_nonzero(N) > 0


def main():
    """Report exact cancellation and directional-ratio controls over active widths."""
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)

    results = []
    for k in (1, 2, 3, 7, 12, 24):
        _response_range(k)
        _zero_curvature(k)
        _zero_sensitivity(k)

        results.append(k)

    summary = dict(
        k=results, nonzero_N_with_zero_switch_columns=6, normalized_directions=42
    )
    summary.update(exact_cancellations=6, linear_loss=6, zero_sensitivity=6)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable numerical checks")
    main()
