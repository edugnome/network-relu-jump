"""Check the Frobenius error bound by automatic differentiation in FP64.

In the family with second-layer bias q = 2 and k > 1 active inputs, eta
approaches the supremum sqrt(k/(k-1)) from below as ||h|| grows.
"""

import json
import math

import torch as t
from torch.func import jacrev


def blocks(x, u, v, head, offset, j):
    """Differentiate two smooth branches at one shared zero switch argument."""

    def outputs(on):
        """Construct a physical output map for the specified switch branch."""

        def f(first, second):
            """Force switch j while other gates follow preactivation signs."""
            h = t.relu(first @ x)
            s = second[:, :-1] @ h + second[:, -1]
            mask = s > 0

            mask[j] = on
            return head @ (mask * s) + offset

        return f

    def ce(z):
        """Evaluate cross-entropy with the second class as target."""
        return t.logsumexp(z, 0) - z[1]

    z = outputs(True)(u, v)
    t.testing.assert_close(z, outputs(False)(u, v), rtol=0, atol=1e-12)
    curvature = jacrev(jacrev(ce))(z)

    def mixed(on):
        """Differentiate a full U,V branch with both bias columns retained."""
        f = outputs(on)
        a, b = jacrev(f, (0, 1))(u, v)
        g = a.flatten(1).T @ curvature @ b.flatten(1)

        h = jacrev(jacrev(lambda p, q: ce(f(p, q)), 0), 1)(u, v)
        return h.reshape_as(g), g

    hp, gp = mixed(True)
    hm, gm = mixed(False)
    jump = hp - hm
    residual = jump - (gp - gm)
    return jump, residual


def _sharp_family():
    """Compare the limiting family with its closed-form Frobenius ratio."""
    examples, largest = 0, 0.0

    for k in (1, 2, 3, 5, 9, 12, 19, 24):
        for scale in (0.125, 0.5, 1.0, 2.0, 8.0, 32.0):
            h = t.full((k,), scale / math.sqrt(k))
            u = t.stack((t.zeros_like(h), h), dim=1)

            v = t.cat((-2 * h / scale**2, t.tensor([2.0]))).unsqueeze(0)
            jump, e = blocks(
                t.tensor([0.0, 1.0]), u, v, t.tensor([[1.0], [0.0]]), t.zeros(2), 0
            )

            assert t.linalg.matrix_rank(jump) == t.linalg.matrix_rank(e) == k
            actual = (e.norm() / jump.norm()).item()
            # Here scale = ||h||. The rank-one correction cancels one weight
            # direction, and the bias column contributes scale**-2.
            expected = math.sqrt(k / (k - 1 + scale**-2))

            largest = max(largest, abs(actual - expected))
            assert math.isclose(actual, expected, rel_tol=1e-12)
            if k > 1:
                assert actual < math.sqrt(k / (k - 1))
            examples += 1

    return examples, largest


def _other_paths():
    """Test the bound with additional live paths and one inactive first-layer unit."""
    general = 0

    for k in range(2, 10):
        for _ in range(5):
            # Dyadic preactivations place one switch exactly on the boundary;
            # the other live paths and one inactive input retain their roles.
            x = t.tensor([0.25, -2.0, 1.0])
            h = t.arange(1, k + 2).double() / 4

            h[0] = -1
            u = t.randint(-2, 3, (k + 1, 3)).double()
            u[:, -1] += h - u @ x
            v = t.randint(-3, 4, (4, k + 2)).double() / 4

            v[:, -1] = t.tensor([1.0, 0.0, -0.5, 1.0]) - v[:, :-1] @ h.relu()
            jump, e = blocks(x, u, v, t.randn(3, 4), t.randn(3), 1)
            assert t.linalg.matrix_rank(jump, atol=1e-10) == k
            assert 0 < (e.norm() / jump.norm()).item() < math.sqrt(k / (k - 1))
            general += 1

    return general


def main():
    """Check the limiting family and networks with several active paths."""
    t.set_default_dtype(t.float64)
    t.set_num_threads(1)
    t.manual_seed(101)

    examples, largest = _sharp_family()
    general = _other_paths()

    summary = dict(
        family=examples, other_paths=general, max_absolute_difference=largest
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable numerical checks")
    main()
