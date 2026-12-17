"""Verify evidence selections and track why they were or were not used."""

import re
from dataclasses import dataclass

from .prompts import PromptEvidence
from .retriever import Evidence

SOURCE_ID = re.compile(r"T-[0-9]{4,6}|MOD-[A-Z0-9_]+")


@dataclass(frozen=True)
class GroundedEvidence:
    source: Evidence
    passage: str
    from_resolution: bool
    actions: list[str]


def grounding_trace(sources: list[Evidence]) -> dict:
    return {
        "retrieval_status": "candidates_retrieved" if sources else "no_sources_retrieved",
        "retrieved": [
            {"id": source.id, "relevance": source.relevance}
            for source in sources if SOURCE_ID.fullmatch(source.id)
        ],
        "model_selections": None,
        "accepted_citation_ids": [],
        "rejections": [],
    }


def reject(trace: dict, reason: str, source: Evidence | None = None) -> None:
    entry = {"reason": reason}
    if source is not None and SOURCE_ID.fullmatch(source.id):
        entry["id"] = source.id
    if entry not in trace["rejections"]:
        trace["rejections"].append(entry)


def verify_evidence(
    items: list[dict], sources: list[Evidence], trace: dict, prepared: dict[str, PromptEvidence],
) -> list[GroundedEvidence]:
    """Bind each selection to a real retrieved source and a real passage."""
    trace["model_selections"] = len(items)
    if not items and sources:
        reject(trace, "model_omitted_evidence")
    retrieved = {source.id: source for source in sources}
    verified = []
    for item in items:
        source_id = item["id"].strip().upper()
        if not SOURCE_ID.fullmatch(source_id):
            reject(trace, "invalid_source_id_format")
            continue
        source = retrieved.get(source_id)
        if source is None:
            reject(trace, "source_not_retrieved")
            continue
        if item["source_type"] != source.source_type:
            reject(trace, "source_type_mismatch", source)
            continue
        visible = prepared[source.id]
        passages = visible.passages
        ref = item.get("support_ref", "").strip().casefold()
        excerpt = " ".join(item.get("excerpt", "").split())
        actions = item.get("public_actions", [])
        valid_excerpt = bool(excerpt and 8 <= len(excerpt) <= 500 and (
            excerpt in " ".join(visible.context.split())
            or any(excerpt in " ".join(text.split()) for text in passages.values())
        ))
        if excerpt and not valid_excerpt:
            reject(trace, "invalid_quote_discarded", source)
        if ref and ref not in passages:
            reject(trace, "unknown_passage_reference", source)
        if ref in passages:
            verified.append(GroundedEvidence(source, passages[ref], True, actions))
            continue
        if valid_excerpt:
            matching_passage = next(
                (text for text in passages.values() if excerpt in " ".join(text.split())), None
            )
            verified.append(GroundedEvidence(
                source, matching_passage or excerpt, matching_passage is not None, actions
            ))
        else:
            reject(trace, "no_verified_passage", source)
    return verified
