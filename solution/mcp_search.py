"""Select public guidance without copying any retrieved text into MCP results."""

from math import isfinite

from .prompts import prepare_evidence, supported_actions
from .public_content import PUBLIC_ACTIONS
from .retriever import HybridRetriever, tokenize
from .schemas import prediction_modules

# Disregard generic words shared by otherwise unrelated support queries.
_COMMON_TERMS = frozenset(
    "a an and are at by can for from how i in is it my of on or the to we what with you".split()
)


def public_search(
    retriever: HybridRetriever, query: str, module_hint: str | None, top_k: int,
) -> list[dict]:
    """Expose reviewed actions backed by relevant passages from known module notes."""
    public_modules = {f"MOD-{name.upper()}": name for name in prediction_modules() if name != "other"}
    candidates = retriever.search(query, portal_module=module_hint, top_k=15)
    query_terms = set(tokenize(query)) - _COMMON_TERMS
    results = []
    seen = set()
    for source in candidates:
        module = public_modules.get(source.id)
        if (
            source.source_type != "module_note"
            or module is None
            or source.metadata.get("module") != module
            or source.metadata.get("resolved_by_role") is not None
            or source.id in seen
            or not isfinite(source.relevance)
            or not 0 < source.relevance <= 1
        ):
            continue
        passages = prepare_evidence({"description": query}, [source])[source.id].passages
        for text in passages.values():
            if len(query_terms.intersection(tokenize(text))) < 2:
                continue
            actions = supported_actions(text)
            if actions:
                results.append({
                    "source_id": source.id,
                    "source_type": "module_note",
                    "relevance": float(source.relevance),
                    "summary": PUBLIC_ACTIONS[actions[0]][0],
                })
                seen.add(source.id)
                break
        if len(results) == top_k:
            break
    return results
