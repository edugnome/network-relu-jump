"""Measure accuracy on the full test set at the first saved checkpoint.

Match the reconstructed features to the archived examples for each run.
"""

import csv
import hashlib
import json
import statistics
import sys

# isort: split
from pathlib import Path

import torch

from relu_jump.experiments import grid


def sha(p):
    """Compute the digest of a checkpoint or run manifest."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    """Decode a JSON artifact from its stored bytes."""
    return json.loads(p.read_bytes())


def _digits_test(folder, config, src):
    """Recover the 450 held-out digit rows in the registered split order."""
    raw = grid._raw(folder / "digits.csv.gz", src["digits.csv.gz"])
    split = grid._verified(config / "digits-split-v1.json", src["digits-split-v1.json"])
    ids = json.loads(split)["test"]
    assert len(ids) == len(set(ids)) == 450

    rows = [
        list(map(int, line)) for line in csv.reader(raw.decode("ascii").splitlines())
    ]
    table = torch.tensor(rows, dtype=torch.long)[ids]
    return table[:, :-1].double() / 16, table[:, -1], ids


def test_data(inputs, config, panel):
    """Reconstruct the full test features, labels and original row identifiers."""
    ds = panel["dataset"]
    folder = inputs / panel["input_directory"]
    src = panel["source_sha256"]

    if ds == "digits":
        return _digits_test(folder, config, src)

    images = grid._idx(folder, src, "t10k", True)
    labels = grid._idx(folder, src, "t10k", False)
    u = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8).reshape(
        10000, 28, 28
    )

    x = torch.cat([grid.idx_features(piece) for piece in u.split(512)])

    y = torch.frombuffer(bytearray(labels[8:]), dtype=torch.uint8).long()
    return x, y, list(range(10000))


def _check_phase(root, phase, binding):
    """Require the archived binding associated with the requested calibration phase."""

    if phase == "CAL2":
        assert (
            binding
            == "8d3f815a7b3e9206751fe711e7d508d972486a4ff7d5fa292639f1d3ad9738b3"
        )

    else:
        assert (
            phase == "CAL3"
            and read(root / "build/assessment/decision.json")["binding"] == binding
        )


def _wanted_slots(cfg, ds, phase):
    """Select dataset slots belonging to the requested calibration subset."""
    wanted = []
    for row in cfg["slots"]:
        if row["phase"] != "calibration" or not row["cell_id"].endswith("/" + ds):
            continue

        extended = row["cell_id"].startswith("C/") or ds == "kmnist"
        if extended == (phase == "CAL3"):
            wanted.append(row)
    return wanted


def _restore_model(a, seed, s):
    """Restore bias-last endpoint arrays, including a shortcut only when specified."""
    model = grid.make_model(a, seed=seed)
    model.eval()

    for module, name in [(model.u, "U"), (model.v, "V"), (model.head, "A")]:
        module.weight.copy_(s[name][:, :-1])
        module.bias.copy_(s[name][:, -1])

    if a == "C":
        assert model.skip is not None
        model.skip.weight.copy_(s["R"])

    else:
        assert model.skip is None and s.get("R") is None

    return model


def _score_slot(root, binding, slot, panel, test):
    """Score one authenticated first-window checkpoint on the complete test set."""
    ds, x, y, probe_pos = test
    a, _ = slot["cell_id"].split("/")
    seed = slot["seed"]

    tag = f"{a}-{ds}-{seed}"
    d, c = root / "results" / tag, root / "claims" / tag

    complete = read(c / "complete.json")
    assert (
        complete["binding_id"] == binding
        and sha(d / "manifest.json") == complete["manifest_sha256"]
    )

    m = read(d / "manifest.json")
    assert (
        m["identity"]["panel_sha256"] == panel["panel_sha256"]
        and m["identity"]["slot"] == slot
    )

    def load(rel):
        """Load a manifest-listed CPU checkpoint only after matching its digest."""
        assert sha(d / rel) == m["files"][rel]
        return torch.load(d / rel, weights_only=True, map_location="cpu")

    pro = load("probe.pt")
    assert list(pro["probe_ids"]) == [row["row"] for row in panel["rows"]]
    assert torch.equal(x[probe_pos], pro["probe_x"]) and torch.equal(
        y[probe_pos], pro["probe_y"]
    )

    step = 300 if ds == "digits" else 12500
    s = load(f"endpoints/{step}.pt")
    assert s["step"] == step
    model = _restore_model(a, seed, s)
    logits = model(x)

    count = int((logits.argmax(1) == y).sum())
    record = dict(cell=slot["cell_id"], seed=seed, step=step, n_test=len(y))
    record.update(correct=count, accuracy=count / len(y))
    record["cross_entropy"] = torch.nn.functional.cross_entropy(logits, y).item()
    return record


def _records(root, cfg, phase, binding):
    """Join registered probe positions to full test sets before scoring each slot."""
    records = []

    for ds in ("digits", "fashion_mnist", "kmnist"):
        wanted = _wanted_slots(cfg, ds, phase)
        if not wanted:
            continue

        panel = cfg["panels"][ds + "/test"]
        x, y, ids = test_data(root / "inputs", root / "baseline/configs", panel)
        index = {r: i for i, r in enumerate(ids)}
        panel_rows = [row["row"] for row in panel["rows"]]
        probe_pos = [index[r] for r in panel_rows]

        for slot in wanted:
            records.append(
                _score_slot(root, binding, slot, panel, (ds, x, y, probe_pos))
            )

    return records


@torch.no_grad()
def main(root, source_grid, phase, out):
    """Export test accuracy for the saved checkpoints."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks.")

    torch.set_num_threads(1)
    assert (
        sha(source_grid)
        == "02710694f64bbd9b2d2efe4de2746f8393738f01b621e2a9888edc12244fd654"
    )

    cfg = read(source_grid)
    binding = read(root / "binding.json")["binding_id"]
    _check_phase(root, phase, binding)

    records = _records(root, cfg, phase, binding)
    assert len(records) == (12 if phase == "CAL2" else 15)
    grouped = {}

    for cell in sorted({row["cell"] for row in records}):
        grouped[cell] = statistics.median(
            row["accuracy"] for row in records if row["cell"] == cell
        )

    obj = dict(binding=binding, phase=phase, descriptive_only=True, fit=False)
    obj.update(cell_median_full_test_accuracy=grouped, rows=records)
    with out.open("x") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")

    print(grouped)


if __name__ == "__main__":
    root, source = (Path(s).resolve() for s in sys.argv[1:3])
    main(root, source, sys.argv[3], Path(sys.argv[4]))
