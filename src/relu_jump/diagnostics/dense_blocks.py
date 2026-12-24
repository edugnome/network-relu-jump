"""Compare reduced and full-coordinate derivatives along selected directions.

Check the forward residual at the first selected event's recorded FP64 root.
Compare signed contractions along dense unit vectors and a coordinate axis.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy


def sha(p):
    """Compute an artifact digest before reading archived numerical data."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    """Decode JSON metadata for a run or completion receipt."""
    return json.loads(p.read_bytes())


def _mixed_blocks(logits, label, z0):
    """Differentiate a two-scalar perturbation graph into mixed H and GGN entries."""

    def loss(z):
        """Evaluate CE for the fixed label along the perturbation graph."""
        return cross_entropy(z[None, :], label)

    J = torch.autograd.functional.jacobian(logits, z0)
    K = torch.autograd.functional.hessian(loss, logits(z0))
    g = float(J[:, 0] @ K @ J[:, 1])
    h = float(torch.autograd.functional.hessian(lambda y: loss(logits(y)), z0)[0, 1])
    return g, h


def _direction_errors(point, masks, x, label, matrices):
    """Compare native AD contractions with compact blocks along three directions."""
    U, V, A, R, xb, rad = point
    mask, vmask, j = masks

    gen = torch.Generator().manual_seed(927531)

    deltas: dict[str, float] = {}
    observed: dict[str, bool] = {}

    for n in range(3):
        du = torch.randn(U.shape, generator=gen, dtype=x.dtype)
        dv = torch.randn(V.shape, generator=gen, dtype=x.dtype)

        du /= du.norm()
        dv /= dv.norm()
        if n == 2 and mask.any():
            # This bias/weight coordinate resolves the switching contribution.
            ii = int(mask.nonzero()[0, 0])
            du.zero_()

            du[ii, -1] = 1.0
            dv.zero_()
            dv[j, ii] = 1.0
        z0 = x.new_zeros(2)
        native = {}

        for gate, name in ((0, "inactive"), (1, "active")):
            m2 = vmask.clone()
            m2[j] = gate

            def logits(uv):
                """Perturb physical U,V arrays with both layer masks fixed."""
                uu = U + uv[0] * du
                vv = V + uv[1] * dv
                hh = (uu @ xb) * mask

                hidden = (vv[:, :-1] @ hh + vv[:, -1]) * m2
                return A[:, :-1] @ hidden + A[:, -1] + R @ x

            g, h = _mixed_blocks(logits, label, z0)
            native["g_" + name] = g
            native["h_" + name] = h

        native["delta_h"] = native["h_active"] - native["h_inactive"]
        native["delta_g"] = native["g_active"] - native["g_inactive"]
        native["residual"] = native["delta_h"] - native["delta_g"]

        for k, v in native.items():
            direct = float(((du @ xb) / rad) @ matrices[k] @ dv.flatten())

            err = abs(v - direct)
            deltas[k] = max(deltas.get(k, 0), err)
            observed[k] = observed.get(k, True) and err <= 1e-9 + 1e-7 * abs(v)

    return deltas, observed


def _boundary(event, cand, endpoints, probes, ident):
    """Interpolate the recorded FP64 root and require consistent masks and zero gate."""
    e, seg, t, j = event
    a, b = endpoints
    masks = cand["geometry"]["branches"]

    idx = probes["probe_ids"].index(seg["example"])
    x = probes["probe_x"][idx]
    label = probes["probe_y"][idx : idx + 1]
    assert int(label) == e["label"]
    xb = torch.cat((x, x.new_ones(1)))

    rad = xb.norm()

    U, V, A = (torch.lerp(a[k], b[k], t) for k in ("U", "V", "A"))

    R = (
        torch.lerp(a["R"], b["R"], t)
        if ident["has_skip"]
        else x.new_zeros((A.size(0), len(x)))
    )

    mask = x.new_tensor(masks["u_mask"])
    vmask = x.new_tensor(masks["left_v"])
    h = (U @ xb) * mask

    pre = V[:, :-1] @ h + V[:, -1]
    res = abs(float(pre[j]))
    assert res < 1e-10 and (U @ xb > 0).tolist() == masks["u_mask"]
    return (U, V, A, R, xb, rad), (mask, vmask, j), x, label, res


def observe(d, c):
    """Differentiate both physical branches at the first selected event."""
    m = read(d / "manifest.json")
    done = read(c / "complete.json")

    assert (
        sha(d / "manifest.json") == done["manifest_sha256"]
        and m["identity"]["binding_id"] == done["binding_id"]
    )

    ident = m["identity"]
    f = m["files"]

    def verified(name):
        """Resolve a manifest-listed artifact only after checking its digest."""
        p = d / name
        assert sha(p) == f[name]
        return p

    def tensors(name):
        """Load an authenticated tensor artifact on CPU with weights-only decoding."""
        return torch.load(verified(name), weights_only=True, map_location="cpu")

    probes = tensors("probe.pt")
    selected = [json.loads(s) for s in verified("measurement/events.jsonl").open()]
    tag = d.name

    if not selected:
        return dict(slot=tag, tested=False, reason="rank 1 has no checked matrices")

    version = "compact" if "compact" in selected[0] else "v2"
    if selected[0][version]["matrix_status"] != "checked_fp64":
        return dict(slot=tag, tested=False, reason="rank 1 has no checked matrices")

    e = selected[0]
    assert e["selection_rank"] == 1
    eid = e["event_id"]
    seg = eid["segment"]
    t, j = eid["fraction"], eid["neuron"]

    steps = seg["step_before"], seg["step_after"]
    endpoints = [tensors(f"endpoints/{step}.pt") for step in steps]

    candidates = [
        json.loads(line) for line in verified("measurement/candidates.jsonl").open()
    ]

    [cand] = [s for s in candidates if s["selection_rank"] == 1]
    assert cand["event_key"] == e["event_key"]

    point, masks, x, label, res = _boundary(
        (e, seg, t, j), cand, endpoints, probes, ident
    )

    matrices = tensors(
        "measurement/" + e["compact" if "compact" in e else "v2"]["compact"]["path"]
    )

    deltas, observed = _direction_errors(point, masks, x, label, matrices)
    result = dict(slot=tag, event_key=e["event_key"], tested=True)
    result.update(all_agree=all(observed.values()), max_abs_by_block=deltas)

    result["rounded_root_abs_residual"] = res
    return result


def main(root, out):
    """Export directional comparisons for the first seed in each cell."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    torch.set_num_threads(1)
    slots = read(root / "source/design/design.json")["fit_slots"]
    res = []

    for slot in slots:
        if slot["seed"] % 1000 == 1:
            tag = slot["cell_id"].replace("/", "-") + "-" + str(slot["seed"])
            res.append(observe(root / "results" / tag, root / "claims" / tag))

    with out.open("x") as f:
        json.dump(res, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")

    overview = []
    for r in res:
        worst = max(r.get("max_abs_by_block", {}).values(), default=None)
        overview.append((r["slot"], r.get("all_agree"), worst))
    print(overview)

    assert not any(r.get("all_agree") is False for r in res)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
