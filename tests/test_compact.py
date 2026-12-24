"""Compare compact derivatives with independent full bias-last derivatives."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from math import sqrt

import pytest
import torch
from block_cases import fp, rectangular_case
from torch import Tensor

from relu_jump.events import schema
from relu_jump.events.algebraic import root_value
from relu_jump.events.detection import scan_segment
from relu_jump.hessian.compact import Point, direct, lift, prepare
from relu_jump.hessian.numeric import NumericalUnresolved


@dataclass(frozen=True)
class Case:
    """Hold segment endpoints, input, and target for compact boundary controls."""

    x: Tensor

    u0: Tensor
    v0: Tensor
    a0: Tensor

    u1: Tensor
    v1: Tensor
    a1: Tensor

    label: int

    def event(self) -> schema.EventRecord:
        """Scan the endpoints and attach provenance to their eligible crossing."""
        s = scan_segment(self.x, self.u0, self.v0, self.u1, self.v1)
        assert s.status == "eligible"
        sha = "0" * 64

        source = schema.Provenance(sha, sha, sha, sha, sha, sha, sha, "3.12", "test")

        segment = schema.SegmentID("synthetic", "test", 1, 0, 0, 1)

        tolerance = schema.MeasurementTolerances()

        return s.to_record(
            segment, phase="pilot", provenance=source, measurement=tolerance
        )

    def point(self, event=None, skip0=None, skip1=None) -> Point:
        """Prepare exact-root geometry with an optional record and native skip path."""
        start = self.x, self.u0, self.v0, self.a0

        finish = self.u1, self.v1, self.a1
        record = self.event() if event is None else event
        return prepare(*start, *finish, record, self.label, skip0=skip0, skip1=skip1)


def raw(point: Point) -> dict[str, Tensor]:
    """Return compact blocks only after observing their unchecked-FP64 warning."""
    with pytest.warns(RuntimeWarning, match="unchecked FP64"):
        return direct(point)


def dyadic(q: int = 3) -> Case:
    """Supply a rectangular midpoint crossing with a variable number of classes."""
    x, u, v, a, j = rectangular_case()
    v0, v1 = v.clone(), v.clone()
    v0[j, -1] -= 0.25
    v1[j, -1] += 0.25

    if q > 3:
        extra = [[(k - 3) / 8, -k / 16, k / 8, -k / 4] for k in range(3, q)]
        a = torch.cat((a, fp(extra)))

    return Case(x, u, v0, a - 0.125, u, v1, a + 0.125, q - 2)


def irrational() -> Case:
    """Supply a quadratic-root crossing with changing two-class readout."""
    x = fp([0.5])
    u0, u1 = fp([[0, 0.25]]), fp([[0, 1.25]])
    v0, v1 = fp([[-0.25, -0.4375], [1, 0]]), fp([[0.75, -0.4375], [1, 0]])

    a0 = fp([[1, 0.5, -0.5], [-1, 0.25, 0.125]])
    a1 = fp([[2, 0.5, 0], [0, -0.25, 0.125]])
    return Case(x, u0, v0, a0, u1, v1, a1, 1)


def physical(
    c: Case, t: float, j: int, skip: Tensor | None = None
) -> dict[str, Tensor]:
    """Differentiate full physical affine continuations for both frozen masks."""

    u, v, a = (
        (1 - t) * lo + t * hi for lo, hi in ((c.u0, c.u1), (c.v0, c.v1), (c.a0, c.a1))
    )
    xb = torch.cat((c.x, c.x.new_ones(1)))
    mu = u @ xb > 0

    mv = v[:, :-1] @ (u @ xb).relu() + v[:, -1] > 0
    skip_x = 0 if skip is None else skip @ c.x
    out: dict[str, Tensor] = {}

    def loss(z: Tensor) -> Tensor:
        """Evaluate the case's target cross-entropy on physical logits."""
        return z.logsumexp(0) - z[c.label]

    def logits(up: Tensor, vp: Tensor) -> Tensor:
        """Evaluate fixed-mask bias-last logits with an optional skip."""
        h = mu * (up @ xb)
        s = vp[:, :-1] @ h + vp[:, -1]
        return a[:, :-1] @ (mv * s) + a[:, -1] + skip_x

    def objective(up: Tensor, vp: Tensor) -> Tensor:
        """Compose physical logits with the case's cross-entropy objective."""
        return loss(logits(up, vp))

    for on, name in ((True, "active"), (False, "inactive")):
        mv[j] = on
        z = logits(u, v)
        hh = torch.autograd.functional.hessian(objective, (u, v))[0][1]
        ju, jv = torch.autograd.functional.jacobian(logits, (u, v))

        k = torch.autograd.functional.hessian(loss, z)
        out["h_" + name] = hh.reshape(u.numel(), v.numel())
        out["g_" + name] = ju.flatten(1).T @ k @ jv.flatten(1)
    out["delta_h"] = out["h_active"] - out["h_inactive"]
    out["delta_g"] = out["g_active"] - out["g_inactive"]

    out["residual"] = out["delta_h"] - out["delta_g"]
    return out


def close(a: Tensor, b: Tensor, atol: float = 3e-14) -> None:
    """Require signed tensors to agree under tight mixed tolerances."""
    torch.testing.assert_close(a, b, atol=atol, rtol=2e-14)


def test_lift_preserves_representable_entries_with_extreme_input_ratios() -> None:
    """Lifting retains tiny physical entries despite extreme input-coordinate ratios."""
    big, small = 2.0**600, 2.0**-600
    full = lift(fp([[big, -big]]), fp([big, small]))
    assert torch.equal(full, fp([[big, -big], [small, -small], [1, -1]]))


@pytest.mark.parametrize("q", [3, 10])
def test_full_physical_lift_norm_svd_and_t2_bias_slice(q: int) -> None:
    """Compact blocks lift to full signed blocks with matching norms and spectra."""
    c = dyadic(q)
    p = c.point()
    full = physical(c, 0.5, p.j)

    with torch.no_grad():
        blocks = raw(p)
    assert set(blocks) == set(full) and len(blocks) == 7
    for name, small in blocks.items():
        assert small.shape == (5, 18) and not small.requires_grad

        big = lift(small, p.x)
        close(big, full[name])
        close(small.norm(), full[name].norm())
        s = torch.linalg.svdvals(small)
        close(torch.cat((s, s.new_zeros(10))), torch.linalg.svdvals(full[name]))

    z = fp([float(v) for v in p.z_exact if isinstance(v, F)])
    probs = z.softmax(0)
    probs[c.label] -= 1
    alpha = probs @ ((c.a0 + c.a1) / 2)[:, p.j]

    dh, dg = (
        lift(blocks[k], p.x)[[2, 5, 8, 11, 14], 6:11] for k in ("delta_h", "delta_g")
    )
    assert abs(alpha) > 1e-2 and dg.norm() > 1e-2
    close(dh - dg, alpha * fp([1, 0, 1, 1, 1]).diag())

    close(dh, full["delta_h"][[2, 5, 8, 11, 14], 6:11])
    close(dg, full["delta_g"][[2, 5, 8, 11, 14], 6:11])


@pytest.mark.parametrize("reverse", [False, True])
def test_irrational_changing_head_and_native_skip_both_limits(reverse: bool) -> None:
    """Quadratic-root limits include changing readouts and class-dependent skips."""
    c = irrational()
    e = c.event()
    assert isinstance(e.exact_time, schema.QuadraticTime)

    assert e.branches.boundary_residual > 0

    t = root_value(e.exact_time)
    r0, r1 = fp([[-0.25], [0.5]]), fp([[0.75], [0.25]])
    ref = physical(c, sqrt(0.5), 0, (1 - sqrt(0.5)) * r0 + sqrt(0.5) * r1)
    if reverse:
        c = Case(c.x, c.u1, c.v1, c.a1, c.u0, c.v0, c.a0, c.label)

        r0, r1 = r1, r0
    p = c.point(skip0=r0, skip1=r1)

    assert p.h_exact == (F(1, 4) + t,)
    assert p.w_exact == ((F(-1, 4) + t,), (F(1),))
    assert p.a_exact == ((F(1) + t, F(1, 2)), (F(-1) + t, F(1, 4) + F(-1, 2) * t))

    assert p.z_exact == (F(-1, 2) + F(3, 2) * t, F(3, 16))
    assert p.u_mask == (True,) and p.v_mask == (False, True)
    got, plain = raw(p), raw(c.point())
    for name in ref:
        close(lift(got[name], p.x), ref[name])

    for name in ("h_active", "g_active", "h_inactive", "g_inactive"):
        assert (got[name] - plain[name]).abs().max() > 1e-4

    common = raw(c.point(skip0=fp([[1], [1]]), skip1=fp([[-1], [-1]])))
    for name in plain:
        close(common[name], plain[name])


def test_nonzero_delta_h_with_zero_residual() -> None:
    """Class-gradient cancellation can leave equal nonzero Hessian and GGN jumps."""
    u = fp([[0, 1]])
    a = fp([[1, 0], [-1, 0], [0, 0]])
    c = Case(fp([0]), u, fp([[1, -2]]), a, u, fp([[1, 0]]), a, 2)
    blocks = raw(c.point())

    close(blocks["delta_g"], fp([[2 / 3, 2 / 3]]))
    close(blocks["delta_h"], blocks["delta_g"])
    close(blocks["residual"], fp([[0, 0]]))


def test_exact_h_does_not_inherit_the_old_forward_kernel_rejection() -> None:
    """Exact hidden values drive compact blocks despite rounded forward cancellation."""
    x, w = fp([1 + 2.0**-52]), 3 * 2**51
    u, a = fp([[w, -w], [w, -w]]), fp([[1, 0], [0, 0]])
    p = Case(x, u, fp([[1, -1, -1]]), a, u, fp([[1, -1, 1]]), a, 1).point()
    assert p.h_exact == (F(3, 2), F(3, 2))

    assert (u[:, :-1] @ x + u[:, -1]).tolist() == [2, 2]
    length = torch.cat((x, fp([1]))).norm()
    want = 0.25 * length * torch.outer(fp([1, -1]), fp([1.5, 1.5, 1]))
    close(raw(p)["g_active"], want)


def test_zero_even_on_geometrically_switching_event() -> None:
    """A zero readout makes every block zero despite a genuine geometric switch."""
    c = dyadic()
    c = replace(c, a0=c.a0 * 0, a1=c.a1 * 0)
    assert all(torch.count_nonzero(a) == 0 for a in raw(c.point()).values())


@pytest.mark.parametrize("tamper", ["digest", "root", "mask", "probes", "direction"])
def test_rescan_rejects_tampered_record(tamper: str) -> None:
    """Preparation rejects records with altered identity, root, or branch evidence."""
    c = irrational()
    e = c.event()
    b = e.branches

    if tamper == "digest":
        c.u0[0, 0] = -0.0

    elif tamper == "root":
        e = replace(e, exact_time=F(e.event_id.fraction))

    elif tamper == "mask":
        e = replace(e, branches=replace(b, u_mask=(False,)))

    elif tamper == "probes":
        e = replace(
            e,
            branches=replace(b, left_probes=(b.left_probes[0] / 2, *b.left_probes[1:])),
        )

    else:
        branches = replace(b, left_v=b.right_v, right_v=b.left_v)
        e = replace(e, direction="active-to-inactive", branches=branches)

    with pytest.raises(ValueError):
        c.point(e)


_BAD_LAYERS = ("dtype", "head0", "head1", "state", "shape")
_BAD_TARGET = ("label", "bool")
_BAD_SKIPS = ("single", "skip0", "skip1", "extra_bias")


@pytest.mark.parametrize("bad", _BAD_LAYERS + _BAD_TARGET + _BAD_SKIPS)
def test_malformed_inputs_are_not_precision_failures(bad: str) -> None:
    """Invalid layers, labels and skip paths raise input errors."""
    c = irrational()
    e = c.event()
    r0: Tensor | None = fp([[0], [1]])

    r1 = fp([[2], [-1]])

    if bad == "dtype":
        c = replace(c, x=c.x.float())

    elif bad == "head0":
        c.a0[0, -1] = float("inf")

    elif bad == "head1":
        c = replace(c, a1=c.a1.float())

    elif bad == "state":
        c.v1[0, -1] = float("nan")

    elif bad == "shape":
        c = replace(c, a0=c.a0[:, :-1], a1=c.a1[:, :-1])

    elif bad == "label":
        c = replace(c, label=2)

    elif bad == "bool":
        c = replace(c, label=True)

    elif bad == "single":
        r0 = None

    elif bad == "skip0":
        assert r0 is not None

        r0[0, 0] = float("nan")

    elif bad == "skip1":
        r1 = r1.float()

    else:
        r1 = fp([[0, 0], [1, 1]])

    with pytest.raises(ValueError):
        c.point(e, r0, r1)


def test_exact_geometry_survives_coefficient_refusal_and_nonfinite_loss() -> None:
    """Exact geometry remains available when numerical coefficients or loss fail."""
    c = irrational()
    c.a0[0, 0], c.a1[0, 0] = 0, 2.0**-1074
    p = c.point()
    assert p.a_exact[0][0] != 0

    with pytest.raises(NumericalUnresolved):
        direct(p)
    c.a0[:, -1] = c.a1[:, -1] = fp([1e308, -1e308])
    c.a1[0, 0] = 1

    with pytest.raises(NumericalUnresolved):
        direct(c.point())
    c = dyadic()
    c.a0[0, 0] = c.a1[0, 0] = 1.7e308
    c.a0[0, -1] = c.a1[0, -1] = 1.7e308

    p = c.point()
    assert isinstance(p.z_exact[0], F) and p.z_exact[0] > F(1.8e307) * 10
    with pytest.raises(NumericalUnresolved, match="common logits"):
        direct(p)


def test_block_overflow_never_escapes_as_a_raw_matrix() -> None:
    """Derivatives can overflow at finite class scores."""
    u, a = fp([[0, 1]]), fp([[1e200, 0], [0, 0]])
    p = Case(fp([0]), u, fp([[1, -2]]), a, u, fp([[1, 0]]), a, 1).point()
    assert p.z_exact == (F(0), F(0))

    with pytest.raises(NumericalUnresolved, match="nonfinite"):
        direct(p)


@pytest.mark.parametrize("n", [32, 2**58])
def test_v_permutation_and_8_plus_n_minus_n_negative_control(n: int) -> None:
    """Path permutations preserve resolved jumps and expose unchecked cancellation."""
    x, u = fp([0]), fp([[0, 1]])
    v = fp([[8, -9], [n, -n + 128], [-n, n + 128]])
    a = fp([[1, 1, 1, -256], [0, 0, 0, 0]])

    right = v.clone()
    right[0, -1] += 2
    for order in ((0, 1, 2), (1, 2, 0)):
        order_v = list(order)
        head = a[:, [*order, 3]]

        p = Case(x, u, v[order_v], head, u, right[order_v], head, 1).point()
        assert p.z_exact == (F(0), F(0)) and p.j == order.index(0)
        blocks = raw(p)
        cols = [2 * order.index(i) + b for i in range(3) for b in (0, 1)]
        g = fp([[2, 2, 2, 2, 2, 2]])

        h = fp([[2.5, 2, 2, 2, 2, 2]])
        err = (blocks["delta_g"][:, cols] - g).abs().max().item()
        eta = (blocks["residual"].norm() / blocks["delta_h"].norm()).item()
        print(f"N={n} order={order} raw delta G peak error={err:g} raw eta={eta:.16g}")

        if n == 32:
            close(blocks["delta_g"][:, cols], g)
            close(blocks["delta_h"][:, cols], h)

            assert eta == pytest.approx(105**-0.5)

        else:
            assert all(torch.isfinite(m).all() for m in blocks.values())


def test_compact_graph_does_not_dispatch_full_or_predictor_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compact differentiation remains independent of full-block and predictor code."""
    from relu_jump.hessian import analytic, bridge, reference

    def forbidden(*args, **kwargs):
        """Fail if compact differentiation dispatches a full-block or predictor path."""
        raise AssertionError("compact graph used a full block or prediction")

    monkeypatch.setattr(analytic, "_predict_local", forbidden)
    monkeypatch.setattr(bridge, "measure_event", forbidden)
    monkeypatch.setattr(reference, "boundary_blocks", forbidden)
    monkeypatch.setattr(reference, "_differentiate", forbidden)

    point = dyadic().point()
    result = raw(point)
    assert result["h_active"].shape == (5, 18)
    assert result["delta_h"].norm() > 0


@pytest.mark.parametrize("bad", ["mutable", "float", "field", "shape", "gate", "index"])
def test_point_rejects_inconsistent_exact_geometry(bad: str) -> None:
    """Exact points reject mutable, inconsistent, or foreign-field geometry."""
    from typing import Any

    p = irrational().point()
    changes: dict[str, Any] = {}
    if bad == "mutable":
        changes["h_exact"] = list(p.h_exact)

    elif bad == "float":
        changes["h_exact"] = (float(1),)

    elif bad == "field":
        other = root_value(schema.QuadraticTime(F(0), F(3, 2), 1))
        changes["z_exact"] = (other, p.z_exact[1])

    elif bad == "shape":
        changes["a_exact"] = p.a_exact[:1]

    elif bad == "gate":
        changes["v_mask"] = (True, True)

    else:
        changes["j"] = True

    with pytest.raises(ValueError):
        replace(p, **changes)


def test_point_owns_a_detached_copy_of_its_input() -> None:
    """Prepared points retain detached input storage after the source is mutated."""
    c = dyadic()
    p = c.point()
    saved = p.x.clone()
    c.x.fill_(8)

    assert torch.equal(p.x, saved)
    assert p.x.data_ptr() != c.x.data_ptr()
    assert not p.x.requires_grad
