"""Run synthetic searches with `python -m solution.retrieval_smoke`."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .retriever import HybridRetriever

QUERIES = (
    ("Supplier bill won't post. FIN-AP-217 appeared on screen.", "finance"),
    ("How do I make the printed petty cash voucher show the full reason?", None),
    ("Orders still go to a supplier contact who left.", "sales"),
)


def _print_results(retriever: HybridRetriever) -> None:
    for query, module in QUERIES:
        results = retriever.search(query, top_k=3, portal_module=module)
        print(f"\n{query} [{retriever.mode}]")
        if not results:
            print("  No matching sources")
        for result in results:
            print(f"  {result.id:15} {result.relevance:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keyword-only", action="store_true", help="Use an isolated index without loading embeddings",
    )
    args = parser.parse_args()
    if args.keyword_only:
        with TemporaryDirectory() as folder, patch(
            "solution.retriever._load_embedding_model", side_effect=ImportError,
        ):
            _print_results(HybridRetriever(index_path=Path(folder) / "retrieval.npz"))
    else:
        _print_results(HybridRetriever())


if __name__ == "__main__":
    main()
