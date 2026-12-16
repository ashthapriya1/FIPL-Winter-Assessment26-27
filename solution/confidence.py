"""Combine model assessment with measurable evidence and input quality."""


def solution_confidence(
    assessment: float, relevance: float, *, clear: bool, has_plan: bool
) -> float:
    """Return a bounded ranking heuristic for the reliability of a proposed fix."""
    if not clear or not has_plan:
        return 0.0
    return round(0.35 * assessment + 0.65 * relevance, 3)
