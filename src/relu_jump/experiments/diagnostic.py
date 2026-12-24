"""Verify recordings, repeat measurements or retrain the diagnostic networks.

The 20 diagnostic runs use 32 fixed examples per dataset. The 27 runs in the
article use 40 examples per dataset, four from each class.
"""

import argparse
import json
import multiprocessing
import sys

# isort: split
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from relu_jump.archive import bundles


def _panel(folder, manifest):
    """Read the fixed examples after authenticating the whole recording."""
    from relu_jump.archive import checkpoints
    from relu_jump.archive.recordings import Probe

    sample = checkpoints.load(folder / "probe.pt")
    window = (*manifest["window"], manifest["expected_final_step"])
    return Probe(sample["x"], sample["y"], tuple(sample["ids"]), window)


def _training_recording(folder, name, inputs, config, ident, training):
    """Rebuild and save a diagnostic trajectory from authenticated training inputs."""
    from relu_jump.archive import checkpoints

    data = training.load_dataset(name, inputs, bundles.ROOT)
    first, last, _ = checkpoints.window(data, config)
    layout = checkpoints.layout(first, last)
    folder.mkdir()

    checkpoints.save_probe(folder, layout, ident, data)
    saved = checkpoints.train_window(folder, layout, ident, data, config, training)
    return data, layout, saved


def _compare_files(tag, hashes, expected):
    """Reject a rebuilt file inventory with any missing, extra, or differing hash."""
    if hashes == expected:
        return

    bad = sorted(
        key
        for key in hashes.keys() | expected.keys()
        if hashes.get(key) != expected.get(key)
    )

    raise ValueError(
        f"{tag}: reproduction differs in {len(bad)} files, starting with {bad[0]}"
    )


def _measure(measurement, name, seed, config, data, states, provenance, dest):
    """Pass the fixed diagnostic panel and checkpoints to the measurement writer."""
    args = dict(name=name, seed=seed, config=config)
    args.update(probe_x=data.probe_x, probe_y=data.probe_y, probe_ids=data.probe_ids)
    args.update(states=states, provenance=provenance, out=dest)
    return measurement.measure_seed(**args)


def _run(task):
    """Replay measurements or retrain one diagnostic recording and compare files."""
    from relu_jump.archive import checkpoints

    from . import measurement, training

    tag, manifest, config, inputs, output = task
    name, seed = manifest["cohort"], manifest["seed"]
    ident = dict(binding_id=bundles.BINDING, cohort=name, seed=seed)
    widths = tuple(config["cohorts"][name]["widths"])
    # The target provenance differs from the runtime and source hashes below.
    provenance = manifest["provenance"]

    with TemporaryDirectory(dir=output) as temp:
        folder = Path(temp) / tag

        if inputs is None:
            bundles.unpack(tag, manifest, folder)
            data = _panel(folder, manifest)
            layout = manifest["outputs"]
            dest = output / tag

        else:
            data, layout, saved = _training_recording(
                folder, name, inputs, config, ident, training
            )
            dest = folder / "measurement"

        states = checkpoints.materialize(folder, layout, ident, data, widths)
        summary = _measure(
            measurement, name, seed, config, data, states, provenance, dest
        )

        if inputs is None:
            hashes, expected = _measurement_files(dest, manifest)

        else:
            checkpoints.seal_run(folder, layout, ident, data, config, saved, provenance)
            hashes = checkpoints.index(folder)
            expected = bundles.expected_files(manifest)

        _compare_files(tag, hashes, expected)
        result = dict(run=tag, files=len(hashes))
        result.update(counts=summary["counts"], checkpoints=len(states))

        if inputs is not None:
            archive = output / (tag + ".tar.xz")
            bundles.pack(folder, archive, expected)
            result["archive_sha256"] = bundles.sha(archive.read_bytes())

        return result


def _measurement_files(dest, manifest):
    """Extract matching measurement-only hash inventories from a diagnostic run."""
    from relu_jump.archive import checkpoints

    hashes = {
        "measurement/" + key: value for key, value in checkpoints.index(dest).items()
    }

    expected = {
        key: value
        for key, value in manifest["files"].items()
        if key.startswith("measurement/")
    }

    return hashes, expected


def _output(args, inputs):
    """Create a fresh output directory outside source data and supplied inputs."""
    protected = [bundles.ROOT / name for name in ("data", "results", "src")]

    if inputs is not None:
        protected.append(inputs)
        if not inputs.is_dir():
            raise ValueError("missing training inputs")

    out = args.output.resolve()
    if args.output.is_symlink() or any(
        out.is_relative_to(path.resolve()) for path in protected
    ):
        raise ValueError("choose a new output directory outside the reference data")

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    return out


def _process(tasks, workers, integrity):
    """Process recordings serially or in spawned, runtime-configured workers."""
    if workers == 1:
        return list(map(_run, tasks))

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, context, integrity.configure_runtime) as pool:
        return list(pool.map(_run, tasks))


def _compute(args, config, selected):
    """Configure bounded CPU workers and write independent runtime/source evidence."""
    import os

    # Set worker limits before importing numerical libraries.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

    from relu_jump.archive import identity, integrity

    if not 1 <= args.jobs <= 4:
        raise ValueError("use 1–4 workers")

    inputs = getattr(args, "inputs", None)
    out = _output(args, inputs)
    tasks = [(tag, doc, config, inputs, out) for tag, doc in selected.items()]
    workers = min(args.jobs, len(tasks))
    integrity.configure_runtime()

    results = _process(tasks, workers, integrity)

    summary = dict(action=args.action, target=bundles.BINDING)
    summary.update(
        runtime=identity.runtime_identity(),
        sources=identity.source_hashes(bundles.ROOT),
    )

    summary["runs"] = results
    identity.store_new(out / "summary.json", identity.encode(summary))

    files = sum(result["files"] for result in results)
    print(
        f"{args.action}: {len(results)} runs; {files} identical files; {out / 'summary.json'}"
    )


def _parser():
    """Build byte-verification, checkpoint-replay, and retraining command parsers."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump diagnostic", description=__doc__
    )
    actions = parser.add_subparsers(dest="action", required=True)

    descriptions = (
        ("verify", "check archive and member hashes without torch"),
        ("replay", "recompute measurements from checkpoints without fitting"),
        ("retrain", "rebuild the recordings from the two source datasets"),
    )

    for key, description in descriptions:
        sub = actions.add_parser(key, help=description)
        sub.add_argument(
            "--run", help="one recording, e.g. digits-101 (default: all 20)"
        )

        if key == "retrain":
            sub.add_argument("--inputs", type=Path, required=True)

        if key != "verify":
            sub.add_argument("--output", type=Path, required=True, help="new directory")
            sub.add_argument("--jobs", type=int, default=1, help="CPU workers (1–4)")

    return parser


def _verify(manifests):
    """Authenticate diagnostic archive members without importing numerical code."""
    for tag, doc in manifests.items():
        bundles.unpack(tag, doc)
    files = [key for doc in manifests.values() for key in doc["files"]]
    result = dict(runs=len(manifests), files=len(files) + len(manifests))

    result["checkpoints"] = sum(key.startswith("endpoints/") for key in files)
    result["blocks"] = sum(key.startswith("measurement/blocks/") for key in files)
    print(json.dumps(result))


def main(argv=None):
    """Dispatch verification or numerical reproduction for selected recordings."""
    parser = _parser()
    args = parser.parse_args(argv)
    config, manifests = bundles.records()

    if args.run is not None:
        if args.run not in manifests:
            parser.error("unknown diagnostic run")
        manifests = {args.run: manifests[args.run]}

    if args.action == "verify":
        _verify(manifests)
    else:
        if sys.version_info < (3, 12):
            parser.error("use Python 3.12 with PyTorch for this calculation")

        _compute(args, config, manifests)
