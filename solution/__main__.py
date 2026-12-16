"""Command-line entry point for `python -m solution`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command and options documented in docs/BUILD.md."""
    parser = argparse.ArgumentParser(
        prog="python -m solution", description="FIPL support ticket assistant"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Build the search index", allow_abbrev=False)
    index.add_argument("--tickets", type=Path, required=True, help="Historical ticket JSON")

    predict = commands.add_parser("predict", help="Analyse tickets", allow_abbrev=False)
    predict.add_argument("--input", type=Path, required=True, help="Ticket input JSONL")
    predict.add_argument("--output", type=Path, required=True, help="Prediction output JSONL")

    evaluate = commands.add_parser("evaluate", help="Compute metrics", allow_abbrev=False)
    evaluate.add_argument("--gold", type=Path, required=True, help="Practice records with gold labels")
    evaluate.add_argument("--out", type=Path, required=True, help="Metrics output JSON")

    view = commands.add_parser("view", help="Show a ticket for a viewer", allow_abbrev=False)
    view.add_argument("--predictions", type=Path, required=True, help="Prediction JSONL")
    view.add_argument("--ticket-id", required=True, help="Ticket to show")
    view.add_argument(
        "--role", required=True, choices=("client", "support", "functional", "developer")
    )
    view.add_argument("--user", help="Developer viewing the ticket")
    view.add_argument("--assigned-to", help="Developer assigned to the ticket")

    args = parser.parse_args(argv)
    if args.command == "view" and args.role != "developer":
        if args.user is not None or args.assigned_to is not None:
            view.error("--user and --assigned-to apply only to the developer role")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Report the implementation status without producing output artifacts."""
    args = parse_args(argv)
    print(f"{args.command}: not implemented in Milestone 1.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
