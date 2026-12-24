"""Compare the GGN jump and residual for the admitted fixed-panel measurements.

Their Frobenius cosine gives the sign of the cross term in the squared norm
of the Hessian jump. The summary groups events by relative residual norm.
"""

import hashlib
import io
import json
import statistics
from pathlib import Path

import torch

COLUMNS = ("ggn_jump_to_residual", "cos_GE", "absolute_alpha", "p_true")


def _checked(root, name, expected):
    """Read only a contained, canonical artifact path with the expected checksum."""
    path = root / name
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"invalid path: {name}")

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"checksum mismatch: {name}")
    return raw


def _event(event, blocks):
    """Recover eta and the GGN/residual cosine from signed archived blocks."""
    h, g, e = (blocks[k] for k in ("delta_h", "delta_g", "residual"))
    if not torch.equal(e, h - g):
        raise ValueError("inconsistent signed residual")

    nh, ng, ne = (a.norm().item() for a in (h, g, e))
    metrics = event["metrics"]
    eta = ne / nh
    if not abs(eta - metrics["eta_f"]) < 2e-14:
        raise ValueError("inconsistent relative residual norm")

    logits = event["diagnostics"]["common_logits"]
    prob = torch.tensor(logits, dtype=torch.float64).softmax(0)
    label = event["label"]
    cos = torch.sum((g / ng) * (e / ne)).item() if ne and ng else None

    row = dict(key=event["event_key"], eta=eta, absolute_alpha=abs(metrics["alpha"]))
    row.update(ggn_jump_to_residual=ng / ne if ne else None, cos_GE=cos)
    row.update(correct=int(prob.argmax()) == label, p_true=float(prob[label]))
    return row


def _rows(run, binding, name, seed):
    """Yield measured events after checking the completion receipt and block digests."""
    root = run / "results/official" / f"{name}-{seed}"
    receipt = binding / "attempts" / name / str(seed) / "completed.json"
    checksum = json.loads(receipt.read_bytes())["manifest_sha256"]
    manifest = json.loads(_checked(root, "manifest.json", checksum))

    files = manifest["files"]
    journal = "measurement/events.jsonl"
    events = _checked(root, journal, files[journal])

    for event in map(json.loads, events.splitlines()):
        if event["blocks"] is None:
            continue

        path = "measurement/" + event["blocks"]["path"]
        raw = _checked(root, path, files[path])
        blocks = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        yield dict(task=name, seed=seed, **_event(event, blocks))


def _summary(rows):
    """Summarize each quantity over the events where it is defined."""
    result: dict = {"n": len(rows)}
    if not rows:
        return result

    for col in COLUMNS:
        values = [r[col] for r in rows if r[col] is not None]
        if values:
            middle = statistics.median(values)
            result[col] = dict(min=min(values), median=middle, max=max(values))

    result["correct_at_root"] = sum(r["correct"] for r in rows)
    return result


def main(run, out):
    """Export norm geometry above and below the fixed eta threshold by dataset."""
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)

    run = run.resolve()
    binding = run / "binding/accepted-v1"
    study = json.loads((binding / "binding.json").read_bytes())["study"]

    table, summary = [], {}
    for name, seeds in study["slots"].items():
        rows = [r for seed in seeds for r in _rows(run, binding, name, seed)]
        table.extend(rows)

        summary[name] = {
            "all": _summary(rows),
            "above_threshold": _summary([r for r in rows if r["eta"] > 0.10]),
            "at_or_below_threshold": _summary([r for r in rows if r["eta"] <= 0.10]),
        }

    for filename, obj in [("events.json", table), ("summary.json", summary)]:
        with (out / filename).open("x") as fp:
            json.dump(obj, fp, indent=2, sort_keys=True, allow_nan=False)
            fp.write("\n")
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]), Path(sys.argv[2]))
