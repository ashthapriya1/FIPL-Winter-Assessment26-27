"""Measure prompt characters on a deterministic synthetic batch without API calls."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .prediction_smoke import synthetic_tickets
from .prompts import SYSTEM_INSTRUCTIONS, build_prompt, gemini_analysis_schema, ticket_text
from .retriever import HybridRetriever


def main() -> None:
    instructions = len(SYSTEM_INSTRUCTIONS)
    schema = len(json.dumps(gemini_analysis_schema(), separators=(",", ":")))
    # Use the existing offline keyword path to make source selection reproducible.
    # The temporary index keeps this measurement isolated from application caches.
    with TemporaryDirectory() as folder, patch(
        "solution.retriever._load_embedding_model", side_effect=ImportError,
    ):
        retriever = HybridRetriever(index_path=Path(folder) / "retrieval.npz")
        print("Ticket   System   Data   Schema   Total characters")
        totals = []
        for ticket in synthetic_tickets():
            query = "\n".join(ticket_text(ticket).values())
            sources = retriever.search(query, portal_module=ticket["module"])
            data = len(build_prompt(ticket, sources))
            total = instructions + data + schema
            totals.append(total)
            print(f"{ticket['ticket_id']:8} {instructions:6} {data:6} {schema:7} {total:10}")
        print(f"Mean total characters: {sum(totals) / len(totals):.2f}")


if __name__ == "__main__":
    main()
