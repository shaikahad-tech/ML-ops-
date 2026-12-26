"""Backward-compatible wrapper for the canonical training CLI."""

from __future__ import annotations

import argparse
import sys

from mlops.config import add_common_args


def cli_main(argv: list[str]) -> int:
    """Resolve the canonical CLI lazily so legacy imports stay lightweight."""
    from mlops.cli import main

    return main(argv)


def build_parser() -> argparse.ArgumentParser:
    """Return the legacy train-only parser for callers that still use it."""
    parser = argparse.ArgumentParser(description="Run the churn-prediction training pipeline.")
    add_common_args(parser)
    parser.add_argument("--n-samples", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if not args or args[0] != "train":
        args.insert(0, "train")
    return cli_main(args)


if __name__ == "__main__":
    sys.exit(main())
