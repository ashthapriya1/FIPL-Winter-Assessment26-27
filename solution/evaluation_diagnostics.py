"""Summarize a saved evaluation run without calling any prediction service."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from jsonschema import ValidationError

from .config import PRACTICE_TICKETS_PATH
from .data_loader import DataLoadError
from .evaluation import load_evaluation_data
from .evaluation_metrics import EvaluationError, GoldLabels, score_evaluation
from .schemas import validate_prediction

_MANUAL_STATUSES = {
    "needs_clarification", "insufficient_evidence", "missing_api_key", "invalid_config",
    "retrieval_failure", "invalid_model_response", "prediction_schema_failure",
    "evaluation_prediction_invalid", "evaluation_ticket_id_mismatch", "evaluation_prediction_failed",
    "api_authentication", "api_quota_exhausted", "api_rate_limited", "api_timeout",
    "api_model_not_found", "api_temporary_service", "api_invalid_request",
    "api_connection_failed", "api_failure", "api_client_unavailable",
}
_GROUNDING_REASONS = {
    "verified_but_not_used", "no_supported_public_action", "model_omitted_evidence",
    "invalid_source_id_format", "source_not_retrieved", "source_type_mismatch",
    "invalid_quote_discarded", "unknown_passage_reference", "no_verified_passage",
    "safety_filtered_public_source", "no_resolution_passage", "no_supported_technical_fix",
    "no_technical_resolution", "blocking_information", "prediction_schema_failure",
}


def read_predictions(path: Path) -> list[dict]:
    """Validate saved JSONL and avoid printing contents of rejected rows."""
    predictions = []
    with path.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                prediction = json.loads(line.decode("utf-8"))
                validate_prediction(prediction)
            except (ValueError, RecursionError, ValidationError):
                raise EvaluationError(f"Saved prediction on line {number} is invalid") from None
            predictions.append(prediction)
    return predictions


def _retrieval_coverage(labels: list[GoldLabels], predictions: list[dict]) -> dict:
    expected_count = observed_count = hits = 0
    recalls = []
    for label, prediction in zip(labels, predictions, strict=True):
        expected = set(label.relevant_source_ids)
        if not expected:
            continue
        expected_count += 1
        grounding = prediction.get("debug", {}).get("grounding")
        trace = grounding.get("retrieved") if isinstance(grounding, dict) else None
        if not isinstance(trace, list):
            continue
        observed_count += 1
        retrieved = {
            item["id"] for item in trace if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        matched = len(retrieved & expected)
        hits += bool(matched)
        recalls.append(matched / len(expected))
    return {
        "eligible_tickets": expected_count,
        "tickets_with_trace": observed_count,
        "tickets_without_trace": expected_count - observed_count,
        "hit_tickets": hits,
        "hit_rate_on_observed": hits / observed_count if observed_count else None,
        "mean_recall_on_observed": sum(recalls) / observed_count if observed_count else None,
    }


def summarize_run(gold_path: Path, run_dir: Path) -> dict:
    _, labels = load_evaluation_data(gold_path)
    predictions = read_predictions(run_dir / "predictions.jsonl")
    scores = score_evaluation(labels, predictions)
    manual_reasons: Counter[str] = Counter()
    for row in scores.tickets:
        if row["visibility"] != "manual":
            continue
        status = row["status"]
        reason = status if status in _MANUAL_STATUSES else "other_manual"
        if status is None:
            reason = "manual_review"
        manual_reasons[reason] += 1

    rejections: Counter[str] = Counter()
    for prediction in predictions:
        grounding = prediction.get("debug", {}).get("grounding")
        records = grounding.get("rejections") if isinstance(grounding, dict) else None
        if isinstance(records, list):
            for record in records:
                reason = record.get("reason") if isinstance(record, dict) else None
                if isinstance(reason, str) and reason in _GROUNDING_REASONS:
                    rejections[reason] += 1

    diagnostics = scores.diagnostics
    latency_fields = (
        "latency_measured_tickets", "average_latency_ms", "median_latency_ms",
        "p95_latency_ms", "within_15_seconds_percentage",
    )
    latencies = [row["latency_ms"] for row in scores.tickets if row["latency_ms"] is not None]
    return {
        "evaluated_tickets": diagnostics["evaluated_tickets"],
        "preliminary_metrics": scores.metrics,
        "module_classification_accuracy": diagnostics["module_classification_accuracy"],
        "retrieval_coverage": _retrieval_coverage(labels, predictions),
        "manual_routing_reasons": dict(sorted(manual_reasons.items())),
        "grounding_rejections": dict(sorted(rejections.items())),
        "latency": {
            **{key: diagnostics[key] for key in latency_fields},
            "min_ms": min(latencies, default=None),
            "max_ms": max(latencies, default=None),
        },
        "failures": diagnostics["failures"],
        "known_cost_subtotal_usd": diagnostics["known_cost_subtotal_usd"],
        "unknown_cost_predictions": diagnostics["unknown_cost_predictions"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing index/evaluation run directory")
    parser.add_argument("--gold", type=Path, default=PRACTICE_TICKETS_PATH, help="Matching evaluation dataset")
    args = parser.parse_args()
    try:
        summary = summarize_run(args.gold, args.run_dir)
    except (DataLoadError, EvaluationError, OSError) as error:
        print(f"evaluation diagnostics: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
