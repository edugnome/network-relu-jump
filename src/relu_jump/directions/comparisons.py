"""Compare the observed step with other increments and equal-length random controls.

sphere samples the whole sphere. normal holds the projection of row j onto
[h; 1] fixed, preserving (Qh + v)[j]. row also fixes the remaining rows,
so the entire vector Qh + v and hence M_Gξ are unchanged. other rescales
the remaining 63 increments from the same training window.
"""

import hashlib
import math
import sys

# isort: split
from decimal import Decimal as D
from fractions import Fraction as F
from typing import Any

import torch

from relu_jump.hessian import compact
from relu_jump.hessian.precision import _Z, _Arithmetic, _binary

# Pool two independent batches of N directions per random control. A union bound
# over 324 events and three controls gives simultaneous DKW bands for the
# empirical CDFs at family error 0.05. Matrix intervals track numerical error
# separately.
N = 8192
DKW = math.sqrt(math.log(2 * 324 * 3 / 0.05) / (4 * N))


def norm_boxes(left, right, intervals):
    """Outward Frobenius norms for spherical RMS normalization."""

    ar = _Arithmetic()
    pairs = zip(left.flatten().tolist(), right.flatten().tolist(), strict=True)
    inc = (ar.scalar(F(y) - F(x)) for x, y in pairs)
    step = ar.sqrt(ar.total(ar.square(x) for x in inc))

    lo, hi = intervals["delta_h"]
    total = _Z
    for a, b in zip(lo.flatten().tolist(), hi.flatten().tolist(), strict=True):
        if a or b:
            total = ar.add(total, ar.square((D.from_float(a), D.from_float(b))))

    return list(_binary(ar.sqrt(total))), list(_binary(step))


def seed(row, block):
    """Derive a local RNG seed per training step and independent sample half."""
    parts = ["direction-check-20261218", row["network"], row["dataset"]]
    parts.extend([row["seed"], row["step_before"], str(block)])
    text = "|".join(parts)
    digest = hashlib.sha256(text.encode()).digest()[:8]

    return int.from_bytes(digest, "big") & (2**63 - 1)


def rescale(d, norm):
    """Give every nonzero direction in the batch the observed step length."""
    lengths = torch.linalg.vector_norm(d, dim=1, keepdim=True)
    assert bool((lengths > 0).all())
    return d * (norm / lengths)


def matched(z, d, axis, sl):
    """Preserve d's switching normal; row also fixes other rows and row norm.

    axis is normalized [h,1] in the switching V row sl. Its orthogonal
    complement leaves that row's preactivation derivative unchanged.
    """

    proj = d[sl] @ axis
    fixed = proj * axis
    orth = z.clone()
    orth[:, sl] -= (z[:, sl] @ axis)[:, None] * axis

    residual = d.clone()
    residual[sl] -= fixed
    normal = rescale(orth, residual.norm())
    normal[:, sl] += fixed

    row = d.expand(z.size(0), -1).clone()
    row[:, sl] = fixed + rescale(orth[:, sl], residual[sl].norm())
    return normal, row, float(residual.norm()), float(residual[sl].norm())


def matrices(intervals):
    """Use CE midpoint matrices with a numerical sensitivity envelope."""

    result = {}

    for name, field in [("M", "delta_h"), ("G", "delta_g"), ("E", "residual")]:
        lo, hi = intervals[field]
        mat = (lo + hi) / 2
        assert bool(((lo <= mat) & (mat <= hi)).all())

        radius = float(torch.maximum(mat - lo, hi - mat).norm())
        scale = float(mat.norm())
        # Empirical FP64 allowance for matrix products and norms.
        extra = 16 * sys.float_info.epsilon * sum(mat.shape) * scale
        result[name] = (mat, radius + extra)

    return result


def images(B, directions):
    """Return errors, bounds and response norms for a batch of row directions."""
    M, mr = B["M"]
    E, er = B["E"]
    H = (directions @ M.T).norm(dim=1)
    V = (directions @ E.T).norm(dim=1)

    sizes = directions.norm(dim=1)
    dl, dh = H - mr * sizes, H + mr * sizes
    assert bool((dl > 0).all()), "unresolved control denominator"
    R = V / H

    lower = (V - er * sizes).clamp_min(0) / dh
    upper = (V + er * sizes) / dl
    assert bool(((lower <= R) & (R <= upper) & torch.isfinite(upper)).all())
    return R, lower, upper, H, V, dl / (M.norm() * sizes)


def median(x):
    """Average the two central values for an even number of directions."""
    v = x.sort().values
    return float((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2)


def _pct(x):
    """Return the fraction of directions satisfying a Boolean comparison."""
    return float(x.to(torch.float64).mean())


def describe(result, obs, eta, B, length):
    """Summarize dimensionless ratios, response norms and finite-sample CDF bands."""

    v, lo, hi, h, e, delta = (torch.cat(x) for x in zip(*result, strict=True))
    assert len(v) in (63, 2 * N)
    obs_lo, obs_hi = obs

    q = torch.quantile(v, torch.tensor([0.05, 0.5, 0.95], dtype=v.dtype))
    assert math.isclose(float(q[1]), median(v), rel_tol=1e-14)

    rv: dict[str, Any] = dict(
        n=len(v), q05=float(q[0]), q50=float(q[1]), q95=float(q[2])
    )
    rv.update(q50_lo=median(lo), q50_hi=median(hi))

    rv.update(below=int((v < sum(obs) / 2).sum()), equal=int((v == sum(obs) / 2).sum()))
    rv.update(below_min=int((hi < obs_lo).sum()), below_max=int((lo < obs_hi).sum()))

    rv.update(below_eta=int((v < sum(eta) / 2).sum()))
    rv.update(
        below_eta_min=int((hi < eta[0]).sum()), below_eta_max=int((lo < eta[1]).sum())
    )

    rv.update(max_width=float((hi - lo).max()), min_scale=float(delta.min()))
    rv.update(min_norm=float(h.min()), mean_H2=float(h.square().mean()))
    rv.update(mean_E2=float(e.square().mean()))

    rv.update(
        median_H=float(h.median()) if len(h) == 63 else median(h), median_E=median(e)
    )

    if len(result) == 2:
        rv.update(
            half=[dict(q50=median(b[0]), cdf=_pct(b[0] < sum(obs) / 2)) for b in result]
        )
        rv.update(band_lo=_pct(hi < obs_lo) - DKW, band_hi=_pct(lo < obs_hi) + DKW)

    # For isotropic radius-length directions E||A d||²=||A||F² length²/dim.
    for key, mat in (("H", "M"), ("E", "E")):
        a = B[mat][0]
        rv[key + "_moment_ratio"] = rv["mean_" + key + "2"] / (
            float(a.square().sum()) * length**2 / a.shape[1]
        )

    return rv


def _actual_record(r, obs, B, d, axis, sl, length):
    """Verify the actual response and express both norms in spherical RMS units."""
    R0 = tuple(float(obs["R_" + a]) for a in ("lo", "hi"))
    eta = tuple(float(r["eta_" + a]) for a in ("lo", "hi"))
    ar = images(B, d[None, :])
    assert ar[1][0] <= R0[0] <= R0[1] <= ar[2][0]

    assert abs(float(ar[0][0]) - float(obs["R"])) <= 1e-9 * float(obs["R"])
    assert abs(float(B["E"][0].norm() / B["M"][0].norm()) - float(r["eta"])) < 1e-11
    assert all(t > 0 for t in R0 + eta)

    identity = ("event_key", "series", "network", "dataset", "seed", "selection_rank")
    location = ("step_before", "example_id", "neuron")
    status = ("direction", "matrix_status", "k")
    ans = {a: r[a] for a in identity + location + status}

    ans.update(R=float(obs["R"]), R_lo=R0[0], R_hi=R0[1])
    ans.update(eta=float(r["eta"]), eta_lo=eta[0], eta_hi=eta[1])
    ans.update(actual_H=float(ar[3][0]), actual_E=float(ar[4][0]), rho_step=length)

    ans.update(normal_share=float(abs(d[sl] @ axis) / length))
    ans.update(row_share=float(d[sl].norm() / length))

    h_rms = float(ar[3][0] / B["M"][0].norm() / length) * math.sqrt(len(d))
    e_rms = float(ar[4][0] / B["E"][0].norm() / length) * math.sqrt(len(d))
    ans.update(actual_H_over_rms=h_rms, actual_E_over_rms=e_rms)
    ans.update(dimension=len(d), seeds=[seed(r, b) for b in (0, 1)])

    error = abs(
        ans["R"] / ans["eta"] - ans["actual_E_over_rms"] / ans["actual_H_over_rms"]
    )
    assert error <= 1e-8
    return ans, R0, eta


def _geometry_error(ds, d, axis, sl, length, kind, B, max_geom, max_g):
    """Track drift in the constraints defining each family of directions."""
    max_geom = max(max_geom, float((ds.norm(dim=1) - length).abs().max() / length))
    if kind != "sphere":
        normal_error = float(((ds[:, sl] - d[sl]) @ axis).abs().max() / length)
        max_geom = max(max_geom, normal_error)

    if kind == "row":
        row_error = float((ds[:, sl].norm(dim=1) - d[sl].norm()).abs().max() / length)
        max_geom = max(max_geom, row_error)
        G = B["G"][0]
        assert G.norm() > 0

        # G's switching-row columns depend only on [h,1]. Orthogonal rotation
        # preserves G d because all other rows are fixed by the row control.
        difference = ((ds[:, sl] - d[sl]) @ G[:, sl].T).norm(dim=1).max()
        max_g = max(max_g, float(difference / (length * G.norm())))

    return max_geom, max_g


def window_steps(states):
    """Flatten each augmented second-layer increment in chronological order."""
    steps = torch.stack([state[1].flatten() for state in states]).diff(dim=0)
    lengths = steps.norm(dim=1)

    if len(steps) != 64 or not bool(((lengths > 0) & torch.isfinite(lengths)).all()):
        raise ValueError("expected 64 finite nonzero second-layer increments")
    return steps


def other_steps(blocks, steps, index):
    """Apply the same crossing operators to the other 63 steps at the observed length."""
    assert len(steps) == 64 and 0 <= index < 64
    others = torch.cat((steps[:index], steps[index + 1 :]))
    return images(blocks, rescale(others, float(steps[index].norm())))


def _sample_controls(ans, B, d, axis, sl, length):
    """Draw two independent batches for each of the three random controls."""
    samples: dict[str, list] = {"sphere": [], "normal": [], "row": []}
    max_geom = max_g = float(0)

    for state in ans["seeds"]:
        generator = torch.Generator().manual_seed(state)
        z = torch.randn((N, len(d)), generator=generator, dtype=d.dtype)

        n, row, a, b = matched(z, d, axis, sl)
        ans.update(normal_radius=a / length, row_radius=b / length)

        for kind, ds in [("sphere", rescale(z, length)), ("normal", n), ("row", row)]:
            max_geom, max_g = _geometry_error(
                ds, d, axis, sl, length, kind, B, max_geom, max_g
            )
            samples[kind].append(images(B, ds))

    assert max_geom < 1e-12 and max_g < 1e-12
    ans.update(geom_error=max_geom, G_error=max_g)
    return samples


def compute(r, idx, states, all_steps, point, measured, obs):
    """Compare a verified event to random controls and the 63 other window steps.

    Pool two independent batches of 8192 directions before taking the median
    for each random control. Local generators leave the training RNG untouched.
    """

    assert 0 <= idx < 64 and len(all_steps) == 64
    B = matrices(measured["matrix_intervals"])
    m = len(point.h_exact)
    j = point.j
    sl = slice(j * (m + 1), (j + 1) * (m + 1))

    dtype = all_steps.dtype
    h = torch.tensor(
        [compact.coefficient(t, "activation") for t in point.h_exact] + [1.0],
        dtype=dtype,
    )

    axis = h / h.norm()
    d = all_steps[idx]

    length = float(d.norm())
    assert length > 0
    ans, R0, eta = _actual_record(r, obs, B, d, axis, sl, length)

    samples = _sample_controls(ans, B, d, axis, sl, length)
    samples["other"] = [other_steps(B, all_steps, idx)]
    ans["control"] = {
        kind: describe(v, R0, eta, B, length) for kind, v in samples.items()
    }

    ans["M_norm"], ans["step_norm"] = norm_boxes(
        states[idx][1], states[idx + 1][1], measured["matrix_intervals"]
    )
    return ans
