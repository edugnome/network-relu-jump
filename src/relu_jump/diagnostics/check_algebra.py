"""Compare differentiated mixed blocks with the analytical formulas.

Differentiate each branch in the original coordinates, with each bias last in its
row. H and G denote the active-minus-inactive jumps M and M_G in the paper. Their
difference is the residual E.
"""

import json
import math

import torch as T
from torch.func import hessian, jacrev


def _residual_spectrum(H, G, alpha, X, A, m, n, d, j, same):
    """Compare the AD residual and its singular values with disjoint active supports."""
    # Each active input occupies a disjoint row/column block alpha * X.
    # Orthogonal supports give identical nonzero singular values |alpha| ||X||.
    E = H - G
    rhs = T.zeros_like(H).reshape(m, d + 1, n, m + 1)
    for i in A:
        rhs[i, :, j, i] = alpha * X

    same(E, rhs.reshape_as(E), "E")
    sx = T.linalg.svdvals(E)
    tgt = T.zeros_like(sx)
    tgt[: len(A)] = abs(alpha) * X.norm()
    same(sx, tgt, "spectrum E")


def _bias_weight_identities(H, G, J, K, c, hidden, alpha, gate, A, m, n, d, j, same):
    """Verify bias-by-switch-weight identities and their rank-one correction."""

    def bw(a):
        """Extract U-bias rows and row-j V weights, excluding the V-bias column."""
        return a.reshape(m, d + 1, n, m + 1)[:, -1, j, :-1]

    r = J.T @ K @ c
    same(bw(G), T.outer(r, hidden), "G bw")
    same(bw(H), alpha * T.diag(gate) + T.outer(r, hidden), "H bw")

    # On active coordinates B = alpha I + r hᵀ. Its Gram matrix differs from
    # alpha² I by rank at most two, allowing up to two exceptional singular
    # values.
    B = bw(H)[A, :][:, A]
    sig = T.linalg.svdvals(B)
    assert (abs(sig - abs(alpha)) > 1e-10).sum().item() <= 2
    if abs(alpha) > 1e-9:
        assert T.linalg.matrix_rank(H, atol=1e-10).item() == len(A)

    if len(A) >= 2:
        w = T.zeros(m)
        w[A[0]] = 1
        w[A[1]] = -1

        # All active hidden values equal one, so this direction kills r h^T.
        same(bw(H) @ w, alpha * w, "direction")
        same(bw(G) @ w, T.zeros(m), "GN direction")


def _general_case(m, k, kind, same):
    """Exercise a prescribed active set under losses with different local curvature."""
    n, j, d = 3, 1, 3
    X = T.tensor([2.0, -0.5, 0.0, 1.0])

    U = T.randint(-3, 4, (m, d + 1)).double()
    V = T.randint(-3, 4, (n, m + 1)).double()
    A = T.randperm(m)[:k]

    gate = T.zeros(m)
    gate[A] = 1.0
    U[:, -1] = 2 * gate - 1 - U[:, :-1] @ X[:-1]
    hidden = T.relu(U @ X)
    V[:, -1] = T.tensor([-1.0, 0.0, 1.0]) - V[:, :-1] @ hidden

    read = T.randn(4, n)
    offset = T.randn(4)
    c = read[:, j]
    base = read @ T.tensor([0.0, 0.0, 1.0]) + offset
    weights = T.tensor([3.0, 1.0, -1.0, -4.0])

    def loss(z):
        """Vary loss curvature and sensitivity at the same boundary logits."""
        if kind == "linear":
            return z.sum()
        if kind == "indefinite":
            return (weights * z.square()).sum() + T.sin(z[0])

        if kind == "stationary":
            return ((z - base) ** 2).sum() / 2
        return T.logsumexp(z, 0) - z[0]

    p = jacrev(loss)(base)
    K = hessian(loss)(base)
    alpha = p @ c

    def evaluate(active):
        """Differentiate a fixed switch branch into mixed Hessian and GGN blocks."""

        def out(a, b):
            """Map U,V to logits with only switch j forced on or off."""
            pre = b @ T.cat((T.relu(a @ X), T.ones(1)))
            branch = T.stack((T.relu(pre[0]), pre[1] * active, T.relu(pre[2])))
            return read @ branch + offset

        J, R = jacrev(out, (0, 1))(U, V)
        G = J.flatten(1).T @ K @ R.flatten(1)
        H = jacrev(jacrev(lambda u, v: loss(out(u, v)), 0), 1)(U, V).reshape_as(G)
        return H, G, J[:, :, -1]

    # Both smooth branches are evaluated at the same zero switch argument.
    Hp, Gp, J = evaluate(1)
    Hm, Gm, _ = evaluate(0)
    H = Hp - Hm
    G = Gp - Gm

    _residual_spectrum(H, G, alpha, X, A, m, n, d, j, same)
    _bias_weight_identities(H, G, J, K, c, hidden, alpha, gate, A, m, n, d, j, same)


def _sharp_slice(same):
    """Exhibit a rank k - 1 weight slice that gains one rank from the bias column."""
    for k in range(2, 31):
        w = -2 * T.eye(k)[0]
        b = T.ones(k)
        q = T.tensor(2.0)

        def loss_slice(a, v):
            """Evaluate the softplus bilinear loss on the active bias/weight slice."""
            return T.nn.functional.softplus(T.dot(a, v[:-1]) + v[-1])

        H = jacrev(jacrev(loss_slice, 0), 1)(b, T.cat([w, q[None]]))
        B = H[:, :-1]
        expected = T.tensor([math.sqrt(k) / 2] + [0.5] * (k - 2) + [0.0])
        same(T.linalg.svdvals(B), expected, "sharp")
        assert T.linalg.matrix_rank(H) == k and T.linalg.matrix_rank(B) == k - 1


def _stationary_limit(same):
    """CE sensitivity vanishes continuously while its curvature stays nonzero."""

    for k in (1, 2, 4):
        for eps in (0.0, -0.25, 1e-2, 1e-4):
            z = T.tensor([0.0, 0.0, eps])
            c = T.tensor([-1.0, 0.0, 1.0])
            b = T.ones(k)

            v = T.cat([T.ones(k), T.tensor([-float(k)])])

            def loss_limit(a, w):
                """Vary log-sum-exp sensitivity along the fixed readout direction."""
                return T.logsumexp(z + (a @ w[:-1] + w[-1]) * c, 0)

            H = jacrev(jacrev(loss_limit, 0), 1)(b, v)
            e = math.exp(eps)
            alpha = (e - 1) / (2 + e)
            beta = (1 + e) / (2 + e) - alpha**2

            # The weight columns are alpha I + beta 11^T; the bias column
            # is beta 1. Divide their full Frobenius norms, including that bias.
            E = H - beta
            eta = E.norm() / H.norm()
            denominator = math.sqrt((k + 1) * beta**2 + 2 * alpha * beta + alpha**2)
            same(eta, abs(alpha) / denominator, "eta limit")

            if eps == 0:
                assert T.linalg.matrix_rank(H) == 1


def _unbounded_ratio(same):
    """One active unit permits arbitrary residual/full-block norm ratios."""
    for t in (0.25, 1.0, 2.0, 32.0):

        def loss_scalar(b, y):
            """Retain the output bias in a scalar bilinear softplus loss."""
            return T.nn.functional.softplus(b * y[0] + y[1])

        H = jacrev(jacrev(loss_scalar, 0), 1)(T.tensor(t), T.tensor([-2.0 / t, 2.0]))
        E = H - T.tensor([-0.5, -0.5 / t])
        same(E.norm() / H.norm(), t, "no upper bound")


def main():
    """Run fixed-seed algebraic controls and report their largest absolute errors."""
    T.set_num_threads(1)
    T.set_default_dtype(T.float64)
    T.manual_seed(444)
    peak: dict[str, float] = {}

    def same(x, y, key):
        """Accumulate entrywise discrepancies and enforce the absolute 2e-10 cutoff."""
        err = (x - y).abs().max().item() if x.numel() else 0.0
        peak[key] = max(peak.get(key, 0.0), err)
        assert err <= 2e-10, (key, err)

    ncase = 0
    for m in [1, 2, 3, 5, 8]:
        for k in range(m + 1):
            for kind in ["linear", "indefinite", "ce", "stationary"]:
                _general_case(m, k, kind, same)

                ncase += 1

    _sharp_slice(same)
    _stationary_limit(same)
    _unbounded_ratio(same)
    summary = dict(general=ncase, sharp=29, limit=12, unbounded=4, worst_absolute=peak)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable numerical checks")
    main()
