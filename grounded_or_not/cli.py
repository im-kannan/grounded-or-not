"""Command-line entry point for Grounded or Not."""

import argparse
import json
from pathlib import Path
import sys

from .verification import verify_answer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check answer claims against a reference text file."
    )
    parser.add_argument("--reference", required=True, type=Path, help="Reference text file")
    parser.add_argument("--answer", required=True, type=Path, help="AI answer text file")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Read the input files, print JSON results, and return a process status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        reference = args.reference.read_text(encoding="utf-8")
        answer = args.answer.read_text(encoding="utf-8")
    except OSError as error:
        print(f"Error reading input file: {error}", file=sys.stderr)
        return 2

    results = verify_answer(reference, answer)
    print(json.dumps([result.to_dict() for result in results], indent=2))
    return 0
