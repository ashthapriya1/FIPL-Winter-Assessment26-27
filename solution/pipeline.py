"""Turn a validated ticket into one schema-valid prediction."""

import logging
from time import perf_counter

from jsonschema import ValidationError
from jsonschema.validators import Draft202012Validator

from .analysis_response import AnalysisResponseError, parse_analysis, schema_diagnostic
from .confidence import solution_confidence
from .grounding import GroundedEvidence, grounding_trace, reject, verify_evidence
from .llm_service import TICKET_BUDGET_SECONDS, GeminiService, ModelFailure
from .prompts import (
    SYSTEM_INSTRUCTIONS,
    PromptEvidence,
    analysis_schema,
    build_prompt,
    gemini_analysis_schema,
    prepare_evidence,
    supported_actions,
    ticket_text,
)
from .public_content import (
    ACTION_CONTEXT_CUES, DIRECT_SUMMARY, MISSING_INFORMATION, PUBLIC_ACTIONS, TECHNICAL_SUMMARY,
    clarification_template,
)
from .retriever import Evidence, HybridRetriever
from .schemas import validate_prediction
from .telemetry import NO_API_CALL, UNREPORTED_USAGE, Usage, make_telemetry

LOGGER = logging.getLogger(__name__)

FALLBACK_REASON = "The assistant could not complete this assessment. A support person should review the ticket."
SPECIFIC_ACTION_CUES = {
    "contact_finance_controller": "finance controller",
    "ask_credit_controller": "credit controller",
    "review_approval": "approval history",
    "preview_again": "fresh preview",
}


def _manual_prediction(ticket_id: str) -> dict:
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": FALLBACK_REASON},
        "clarity": {
            "is_clear": False,
            "missing_information": [],
            "suggested_rewrite": clarification_template([]),
        },
        "classification": {"module": "other"},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
    }


def _developer_source(source: Evidence) -> bool:
    return source.source_type == "ticket" and source.metadata.get("resolved_by_role") == "developer"


def _technical_fix(item: GroundedEvidence) -> dict | None:
    source = item.source
    root_cause = source.metadata.get("root_cause", "")
    steps = [step for step in source.metadata.get("resolution_steps", ()) if step.strip()]
    if item.from_resolution and root_cause.strip() and steps:
        return {
            "root_cause_hypothesis": f"A similar historical ticket reported this cause: {root_cause}",
            "fix_steps": steps,
        }
    return None


def _public_plan(verified: list[GroundedEvidence], trace: dict) -> tuple[list[str], list[Evidence]]:
    steps: dict[str, Evidence] = {}
    for item in verified:
        source = item.source
        if source.source_type == "ticket" and source.metadata.get("resolved_by_role") not in (
            "functional", "support"
        ):
            reject(trace, "safety_filtered_public_source", source)
            continue
        if not item.from_resolution:
            reject(trace, "no_resolution_passage", source)
            continue
        supported = supported_actions(item.passage)
        actions = [action for action in item.actions if action in supported]
        if not item.actions:
            # Recover a missing action label only when a verified passage has
            # exactly one specific, reviewed action cue.
            passage = " ".join(item.passage.casefold().split())
            matches = [
                action for action in supported
                if action in ACTION_CONTEXT_CUES
                or (action in SPECIFIC_ACTION_CUES and SPECIFIC_ACTION_CUES[action] in passage)
            ]
            if len(matches) == 1:
                actions = matches
        if not actions:
            reject(trace, "no_supported_public_action", source)
        for action in actions:
            steps.setdefault(PUBLIC_ACTIONS[action][0], source)
    selected = list(steps.items())[:3]
    used = {source.id: source for _, source in selected}
    return [wording for wording, _ in selected], list(used.values())


def _citations(used: list[Evidence]) -> list[dict]:
    return [
        {
            "id": source.id,
            "source_type": source.source_type,
            "relevance": source.relevance,
            "quote": None,
        }
        for source in used
    ]


def _apply_analysis(
    ticket_id: str, analysis: dict, sources: list[Evidence], trace: dict, prepared: dict[str, PromptEvidence],
) -> dict:
    result = _manual_prediction(ticket_id)
    verified = verify_evidence(analysis["evidence"], sources, trace, prepared)
    developer_evidence = [item for item in verified if _developer_source(item.source)]
    kind = analysis["request_kind"]
    support = kind == "support"
    blockers = analysis["missing_information"]
    clear = analysis["is_clear"] and not blockers
    needs_developer = analysis["requires_technical_team"] or bool(developer_evidence)
    assessment = analysis["assessment_confidence"]

    optional = list(dict.fromkeys(analysis.get("optional_information", [])))
    public_plan = None
    only_optional = False
    if not clear and support and optional and not blockers:
        if needs_developer:
            only_optional = any(_technical_fix(item) is not None for item in developer_evidence)
        else:
            public_plan = _public_plan(verified, trace)
            only_optional = bool(public_plan[0])
    clear = clear or only_optional
    missing = [] if clear else list(dict.fromkeys(blockers or ["workflow", "symptom"]))
    details = [MISSING_INFORMATION[key] for key in missing]
    result["debug"] = {"grounding": trace}
    if only_optional:
        result["debug"]["clarity_status"] = "only_optional_information"
    if optional:
        result["debug"]["optional_information"] = [
            MISSING_INFORMATION[key] for key in optional if key not in missing
        ]
    result["clarity"]["suggested_rewrite"] = None if clear else clarification_template(details)
    result["clarity"].update(is_clear=clear, missing_information=details)
    result["classification"]["module"] = analysis["module"]
    result["requires_technical_team"] = needs_developer

    used = []
    if support and needs_developer:
        result["visibility"] = "technical_restricted"
        result["solution"] = {"summary": TECHNICAL_SUMMARY, "steps": [], "audience": "client"}
        if clear:
            for item in developer_evidence:
                fix = _technical_fix(item)
                if fix is not None:
                    result["technical_solution"] = fix
                    used = [item.source]
                    break
                reject(trace, "no_supported_technical_fix", item.source)
        if not used and developer_evidence:
            # The historical developer role is used for routing even without a supported repair.
            used = [developer_evidence[0].source]
        if result["technical_solution"] is None:
            reject(trace, "no_technical_resolution" if clear else "blocking_information")
    elif support and clear:
        steps, used = public_plan if public_plan is not None else _public_plan(verified, trace)
        if steps:
            result["visibility"] = "direct"
            result["solution"] = {
                "summary": DIRECT_SUMMARY,
                "steps": steps,
                "audience": "client",
            }

    has_plan = result["visibility"] == "direct" or result["technical_solution"] is not None
    if kind == "out_of_scope":
        reason = "This request needs human review because it falls outside standard ERP troubleshooting."
    elif not support:
        reason = "There is not enough information to determine whether this is a standard ERP support request."
    elif not clear:
        reason = "This appears to be an ERP support issue. More details are needed to offer reliable guidance."
    elif needs_developer:
        reason = "This ERP support issue needs review by the technical team."
    elif not has_plan:
        reason = "This appears to be an ERP support issue, but the available sources do not support a reliable solution."
    else:
        reason = "This ERP support issue has relevant guidance in the support history."

    result["solvable_by_ai"] = {
        "value": support,
        "confidence": round(assessment * (1.0 if clear else 0.6), 3),
        "reason": reason,
    }
    result["citations"] = _citations(used)
    trace["accepted_citation_ids"] = [source.id for source in used]
    for item in verified:
        if item.source.id not in trace["accepted_citation_ids"]:
            reject(trace, "verified_but_not_used", item.source)
    result["similar_ticket_ids"] = [source.id for source in used if source.source_type == "ticket"]
    result["confidence"] = solution_confidence(
        assessment, max((source.relevance for source in used), default=0.0),
        clear=clear, has_plan=has_plan,
    )
    if result["visibility"] == "manual" and support:
        result["debug"]["status"] = "insufficient_evidence" if clear else "needs_clarification"
    return result


class PredictionPipeline:
    """Reuse the batch's retriever and Gemini client across ticket predictions."""

    def __init__(
        self, retriever: HybridRetriever | None, model: GeminiService, *, initial_failure: str | None = None
    ):
        self.retriever = retriever
        self.model = model
        self.initial_failure = initial_failure
        self._analysis_validator = Draft202012Validator(analysis_schema())

    def _finish(self, result: dict, started: float, usage: Usage, status: str | None = None) -> dict:
        settings = self.model.settings
        result["telemetry"], usage_status = make_telemetry(
            started, settings.model, usage, settings.input_price, settings.output_price
        )
        debug = result.setdefault("debug", {})
        debug["usage_status"] = usage_status
        if status is not None:
            debug["status"] = status
        try:
            validate_prediction(result)
        except ValidationError:
            # Keep observed timing and usage even when the assembled answer fails validation.
            fallback = _manual_prediction(result["ticket_id"])
            fallback["telemetry"] = result["telemetry"]
            fallback["debug"] = {"status": "prediction_schema_failure", "usage_status": usage_status}
            if "grounding" in debug:
                trace = debug["grounding"]
                trace["accepted_citation_ids"] = []
                reject(trace, "prediction_schema_failure")
                fallback["debug"]["grounding"] = trace
            validate_prediction(fallback)
            result = fallback
        result["telemetry"]["latency_ms"] = round((perf_counter() - started) * 1000, 3)
        return result

    def failure_prediction(self, ticket_id: str, started: float, status: str) -> dict:
        """Recover from an unexpected batch error when usage cannot be observed."""
        return self._finish(_manual_prediction(ticket_id), started, UNREPORTED_USAGE, status)

    async def predict(self, ticket: dict) -> dict:
        """Analyze one input that has already passed the incoming ticket schema."""
        started = perf_counter()
        ticket_id = ticket["ticket_id"]
        fallback = _manual_prediction(ticket_id)
        if self.initial_failure or not self.model.settings.api_key:
            status = self.initial_failure or "missing_api_key"
            return self._finish(fallback, started, NO_API_CALL, status)

        if self.retriever is None:
            return self._finish(fallback, started, NO_API_CALL, "retrieval_failure")
        query = "\n".join(ticket_text(ticket).values())
        portal_module = (ticket.get("module") or "")[:80] or None
        try:
            sources = self.retriever.search(query, portal_module=portal_module)
        except Exception as error:
            # Retrieval is an independent dependency. Do not expose its raw data in predictions.
            LOGGER.warning("Retrieval failed (%s)", type(error).__name__)
            return self._finish(fallback, started, NO_API_CALL, "retrieval_failure")
        trace = grounding_trace(sources)
        fallback["debug"] = {"grounding": trace}
        prepared = prepare_evidence(ticket, sources)

        try:
            reply = await self.model.analyze(
                build_prompt(ticket, sources, prepared=prepared), SYSTEM_INSTRUCTIONS, gemini_analysis_schema(),
                deadline=started + TICKET_BUDGET_SECONDS,
            )
        except ModelFailure as error:
            return self._finish(fallback, started, error.usage, error.reason)

        try:
            analysis = parse_analysis(reply.text, reply.finish_reason)
            self._analysis_validator.validate(analysis)
        except AnalysisResponseError as error:
            diagnostic = error.details
        except ValidationError as error:
            diagnostic = schema_diagnostic(error)
        else:
            result = _apply_analysis(ticket_id, analysis, sources, trace, prepared)
            return self._finish(result, started, reply.usage)

        diagnostic["finish_reason"] = reply.finish_reason
        fallback["debug"]["analysis_validation"] = diagnostic
        LOGGER.warning(
            "Gemini output rejected ticket_id=%r category=%s path=%s constraint=%s "
            "expected_type=%s actual_type=%s exception=%s finish_reason=%s",
            ticket_id, diagnostic["category"], diagnostic["path"], diagnostic["constraint"],
            diagnostic["expected_type"], diagnostic["actual_type"], diagnostic["exception"],
            diagnostic["finish_reason"],
        )
        return self._finish(fallback, started, reply.usage, "invalid_model_response")
