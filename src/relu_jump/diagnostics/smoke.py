"""Measure fixed synthetic CE controls or replay an authenticated result bundle."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from relu_jump.diagnostics.synthetic import replay, run


def _parser() -> argparse.ArgumentParser:
    """Define separate commands for new measurements and authenticated bundle replay."""
    parser = argparse.ArgumentParser(
        prog="python -m relu_jump smoke", description=__doc__
    )

    sub = parser.add_subparsers(dest="action", required=True)
    smoke = sub.add_parser("run", help="measure the six fixed pilot controls")
    default_config = Path(__file__).resolve().parents[1] / "config/smoke.toml"
    smoke.add_argument("--config", type=Path, default=default_config)

    verify = sub.add_parser(
        "replay", help="rescan and remeasure an existing smoke bundle"
    )
    verify.add_argument("--input", type=Path, required=True)

    verify.add_argument(
        "--source-root", type=Path, help="relocated source snapshot to verify"
    )

    verify.add_argument(
        "--config", type=Path, help="relocated original configuration to verify"
    )

    for cmd in (smoke, verify):
        cmd.add_argument(
            "--out", type=Path, required=True, help="a new output directory"
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch smoke commands, returning one for input or replay failures."""
    args = _parser().parse_args(argv)
    try:
        if args.action == "run":
            run(args.config, args.out)

        else:
            replay(
                args.input, args.out, source_root=args.source_root, config=args.config
            )

    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"{args.action} failed: {exc}", file=sys.stderr)
        return 1

    print(f"{args.action}: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
