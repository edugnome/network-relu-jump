"""Fold a linear input shortcut into the readout bias at a fixed input.

Compare full derivatives, reduced derivatives and the analytical formula at the
same dyadic boundary. Folding preserves both mixed blocks because the shortcut
contributes the same constant to both branches.
"""

import json
import sys
from pathlib import Path

import torch

from relu_jump.hessian.analytic import predict_jump
from relu_jump.hessian.reference import boundary_blocks


def ten(x):
    """Construct binary64 arrays for the dyadic shortcut control."""
    return torch.tensor(x, dtype=torch.float64)


def _native_errors(x, u, v, a, s, loss, b):
    """Compare native full-parameter AD with both folded smooth branch blocks."""
    xb = torch.cat((x, ten([1])))
    errs = []
    theta = torch.cat((u.flatten(), v.flatten()))
    n = u.numel()

    common = None

    for gate, side in [(1, b.active), (0, b.inactive)]:

        def native(th):
            """Use flattened bias-last U,V in the native shortcut graph."""
            uu, vv = th[:n].reshape_as(u), th[n:].reshape_as(v)
            h = (uu @ xb).relu()
            z = vv[:, :-1] @ h + vv[:, -1]
            m = ten([gate, 1])

            return a[:, :-1] @ (z * m) + a[:, -1] + s @ x

        logits = native(theta)
        full = torch.autograd.functional.hessian(lambda th: loss(native(th)), theta)[
            :n, n:
        ]

        jj = torch.func.jacrev(native)(theta)
        K = torch.func.hessian(loss)(logits)
        gg = jj[:, :n].T @ K @ jj[:, n:]

        errs.append(
            [float((full - side.h_uv).abs().max()), float((gg - side.g_uv).abs().max())]
        )
        assert common is None or torch.equal(common, logits)
        common = logits

    assert max(v for pair in errs for v in pair) < 2e-14
    return errs


def _folded_case(x, u, v, heads, skips, use):
    """Compare folded and native blocks at the midpoint, with or without a shortcut."""
    a0, a1 = heads
    s0, s1 = skips

    t = 0.5
    a = (1 - t) * a0 + t * a1
    s = (1 - t) * s0 + t * s1 if use else torch.zeros_like(s0)

    eff = a.clone()
    eff[:, -1] += s @ x
    # At fixed x, affine interpolation commutes with folding the shortcut.

    folds = [head.clone() for head in (a0, a1)]
    if use:
        for dest, skip in zip(folds, (s0, s1)):
            dest[:, -1] += skip @ x

    assert torch.equal(eff, (folds[0] + folds[1]) / 2)

    def loss(z):
        """Evaluate cross-entropy for the second class at the shared boundary."""
        return torch.nn.functional.cross_entropy(z[None, :], torch.tensor([1]))

    b = boundary_blocks(x, u, v, eff, loss, 0)
    p = predict_jump(x, u, v, eff, loss, 0)
    errs = _native_errors(x, u, v, a, s, loss, b)
    expected = abs(p.alpha.item()) * torch.cat((x, ten([1]))).norm().item()
    sv = torch.linalg.svdvals(b.residual)

    assert (
        max(abs(sv[i].item() - expected) for i in (0, 1)) < 1e-13
        and sv[2:].max() < 1e-13
    )

    row = dict(alpha=p.alpha.item(), k=2, expected_sigma=expected)
    row.update(sigma_first3=sv[:3].tolist(), native_vs_folded_HG_max_abs_by_side=errs)
    return row


def main(out):
    """Export shortcut-folding errors and the resulting change in sensitivity alpha."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    x = ten([1, 0.5])
    xb = torch.cat((x, ten([1])))
    u = ten([[1, 0, 0], [0, 1, 0.5]])
    v = ten([[1, -1, 0], [0.25, 0.5, 0.5]])
    v0, v1 = v.clone(), v.clone()

    v0[0, -1] = -0.5
    v1[0, -1] = 0.5
    a0 = ten([[0.5, 1, 0.25], [-0.5, 0.5, -0.125]])
    a1 = ten([[1, 1, 0.25], [0, 0.5, -0.125]])
    s0 = ten([[0.125, 0.25], [0, -0.25]])

    s1 = ten([[0.375, 0.125], [-0.5, -0.25]])
    results = {}

    assert (
        torch.equal((v0 + v1) * 0.5, v)
        and ((v[:, :-1] @ (u @ xb).relu()) + v[:, -1])[0] == 0
    )

    for use in [False, True]:
        results["skip" if use else "plain"] = _folded_case(
            x, u, v, (a0, a1), (s0, s1), use
        )

    assert abs(results["skip"]["alpha"] - results["plain"]["alpha"]) > 1e-4
    with out.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
