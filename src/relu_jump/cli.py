"""Reproduce the paper tables, examine a ReLU boundary or repeat training."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .reporting import paper, verify

# Command names and module paths keep the reporting commands independent of torch.
COMMANDS = {
    "tables": ("reporting.details", "export detailed CSV and TeX tables"),
    "smoke": ("diagnostics.smoke", "run or replay six synthetic controls"),
    "grid": ("experiments.grid", "plan network/data pairs and runs"),
}

COMMANDS |= {
    "check-responses": ("diagnostics.check_responses", "check direction quantiles"),
    "diagnostic": ("experiments.diagnostic", "verify, replay or retrain 20 runs"),
    "archive": ("archive.recordings", "verify a full external archive"),
}

COMMANDS |= {
    "compare": ("experiments.compare", "recompute the fixed article sample"),
    "population": ("experiments.population", "measure errors across each window"),
    "check-population": ("diagnostics.population_ad", "check step errors by AD"),
}

LIGHTWEIGHT = ("reproduce", "verify-data", "tables", "diagnostic", "-h", "--help")
FORMULAS = ("algebra", "bound", "range")
ERRORS = (OSError, ValueError, TypeError, KeyError, FloatingPointError, ImportError)


def _measurement_options(commands):
    """Accept one boundary description and an optional new result file."""
    block = commands.add_parser(
        "measure", help="compute the mixed block at a supplied boundary point"
    )

    fields = "JSON with x, U, V, readout, neuron and label"
    block.add_argument("--input", type=Path, required=True, help=fields)
    block.add_argument(
        "--output", type=Path, help="new JSON file (default: standard output)"
    )


def _training_options(commands):
    """Let callers repeat selected runs or distribute all runs across CPUs."""
    train = commands.add_parser(
        "train", help="repeat training on source data and check the recorded results"
    )
    train.add_argument("--inputs", type=Path, required=True, help="source datasets")

    train.add_argument(
        "--output", type=Path, required=True, help="new results directory"
    )
    runs = "run ID, e.g. A-digits-11001 (repeatable; default: all)"
    train.add_argument("--run", action="append", default=[], help=runs)

    train.add_argument(
        "--jobs", type=int, default=1, help="CPU worker processes (1–47)"
    )


def _parser():
    """Parse the common commands and advertise modules with their own parsers."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump", description=__doc__, allow_abbrev=False
    )
    commands = parser.add_subparsers(dest="command")

    help_text = "check the saved data and print the four paper tables (default)"
    report = commands.add_parser("reproduce", help=help_text)
    report.add_argument(
        "--output", type=Path, help="write tables.txt in a new directory"
    )

    commands.add_parser(
        "verify-data", help="verify error intervals, spectra and control medians"
    )
    _measurement_options(commands)
    _training_options(commands)

    checks = commands.add_parser(
        "check-formulas", help="verify the algebra on examples"
    )
    checks.add_argument("example", choices=(*FORMULAS, "all"), nargs="?", default="all")

    for key, (_, help_text) in COMMANDS.items():
        commands.add_parser(key, help=help_text)
    return parser


def _measure(args):
    """Write one JSON result to stdout or create an exclusive output file."""
    from .hessian.example import measure

    result = measure(json.loads(args.input.read_text(encoding="utf-8")))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output is None:
        print(text)
        return

    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        print(text, file=stream)


def _run(args):
    """Dispatch built-in commands, isolating each formula check in a process."""
    if args.command in (None, "reproduce"):
        paper.reproduce(getattr(args, "output", None))
    elif args.command == "verify-data":
        from .reporting.stability import check

        print(json.dumps(check(), indent=2))
    elif args.command == "measure":
        _measure(args)
    elif args.command == "check-formulas":
        names = FORMULAS if args.example == "all" else (args.example,)

        # Each numerical check controls its own RNG and default dtype.
        for name in names:
            module = f"relu_jump.diagnostics.check_{name}"
            subprocess.run([sys.executable, "-B", "-m", module], check=True)
    elif args.command == "train":
        verify.verify_hashes(verify.DATA)

        from .experiments.reproduce import repeat

        repeat(args.inputs, args.output, args.jobs, args.run)


def main(argv=None):
    """Run the selected command, defaulting to the four article tables."""
    from importlib import import_module

    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    command = argv[0] if argv else "reproduce"

    if command not in LIGHTWEIGHT and sys.version_info < (3, 12):
        parser.error("Use Python 3.12 for numerical experiments.")
    if not __debug__ and command not in ("-h", "--help"):
        parser.error("Run without -O to enable numerical checks.")

    try:
        if command in COMMANDS:
            module, _ = COMMANDS[command]
            return import_module("." + module, __package__).main(argv[1:])

        _run(parser.parse_args(argv))
    except (*ERRORS, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0
