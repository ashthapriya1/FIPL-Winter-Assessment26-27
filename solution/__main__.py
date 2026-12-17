"""Command-line entry point for `python -m solution`."""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import RETRIEVAL_INDEX_PATH, VIEWER_ROLES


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
        "--role", required=True, choices=VIEWER_ROLES
    )
    view.add_argument("--user", help="Developer viewing the ticket")
    view.add_argument("--assigned-to", help="Developer assigned to the ticket")

    args = parser.parse_args(argv)
    if args.command == "view" and args.role != "developer":
        if args.user is not None or args.assigned_to is not None:
            view.error("--user and --assigned-to apply only to the developer role")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command."""
    args = parse_args(argv)
    if args.command == "index":
        from .data_loader import DataLoadError
        from .retriever import HybridRetriever

        try:
            index = HybridRetriever(args.tickets, index_path=RETRIEVAL_INDEX_PATH)
        except (DataLoadError, OSError) as error:
            print(f"index: {error}", file=sys.stderr)
            return 1
        print(
            f"Index {index.index_status} with {index.source_count} sources "
            f"({index.mode}): {index.index_path}"
        )
        return 0

    if args.command == "predict":
        from .data_loader import DataLoadError
        from .prediction_io import predict_jsonl

        try:
            return asyncio.run(predict_jsonl(args.input, args.output))
        except (DataLoadError, OSError) as error:
            print(f"predict: {error}", file=sys.stderr)
            return 1

    if args.command == "view":
        from .access_control import ViewError, build_ticket_view, load_prediction

        try:
            prediction = load_prediction(args.predictions, args.ticket_id)
            view = build_ticket_view(prediction, role=args.role, user=args.user, assigned_to=args.assigned_to)
        except ViewError as error:
            print(f"view: {error}", file=sys.stderr)
            return 1
        print(json.dumps(view, ensure_ascii=True))
        return 0

    from .data_loader import DataLoadError
    from .evaluation import EvaluationError, evaluate

    try:
        return asyncio.run(evaluate(args.gold, args.out))
    except (DataLoadError, EvaluationError, OSError) as error:
        print(f"evaluate: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
