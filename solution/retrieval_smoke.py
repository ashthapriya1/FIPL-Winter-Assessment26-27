"""Run synthetic searches with `python -m solution.retrieval_smoke`."""

from .retriever import HybridRetriever

QUERIES = (
    ("Supplier bill won't post. FIN-AP-217 appeared on screen.", "finance"),
    ("How do I make the printed petty cash voucher show the full reason?", None),
    ("Orders still go to a supplier contact who left.", "sales"),
)


def main() -> None:
    retriever = HybridRetriever()
    for query, module in QUERIES:
        results = retriever.search(query, top_k=3, portal_module=module)
        print(f"\n{query} [{retriever.mode}]")
        if not results:
            print("  No matching sources")
        for result in results:
            print(f"  {result.id:15} {result.relevance:.3f}")


if __name__ == "__main__":
    main()
