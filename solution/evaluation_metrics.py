"""Deterministic scoring for predictions that have already been generated."""

from dataclasses import asdict, dataclass
from math import ceil, fsum, isfinite
from statistics import median


class EvaluationError(ValueError):
    """An evaluation cannot produce a trustworthy result."""


@dataclass(frozen=True)
class GoldLabels:
    ticket_id: str
    solvable_by_ai: bool
    is_clear: bool
    requires_technical_team: bool
    relevant_source_ids: tuple[str, ...]
    module: str | None = None


@dataclass(frozen=True)
class ConfusionMatrix:
    tp: int
    fp: int
    tn: int
    fn: int

    @classmethod
    def compare(cls, expected: list[bool], actual: list[bool]) -> "ConfusionMatrix":
        pairs = list(zip(expected, actual, strict=True))
        return cls(
            tp=sum(gold and pred for gold, pred in pairs),
            fp=sum(not gold and pred for gold, pred in pairs),
            tn=sum(not gold and not pred for gold, pred in pairs),
            fn=sum(gold and not pred for gold, pred in pairs),
        )

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else 1.0


@dataclass
class EvaluationScores:
    metrics: dict
    diagnostics: dict
    tickets: list[dict]


_VALIDATION_FAILURES = {
    "invalid_model_response", "prediction_schema_failure",
    "evaluation_prediction_invalid", "evaluation_ticket_id_mismatch",
}
_OTHER_FAILURES = {"missing_api_key", "invalid_config", "retrieval_failure", "evaluation_prediction_failed"}


def _failure_kind(status: str | None) -> str | None:
    if status in _VALIDATION_FAILURES:
        return "validation"
    if status and status.startswith("api_"):
        return "api"
    if status in _OTHER_FAILURES:
        return "other"
    return None


def _measurement(value: object) -> float | int | None:
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and value >= 0 and isfinite(value):
        return value
    return None


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _ticket_diagnostic(label: GoldLabels, prediction: dict) -> dict:
    telemetry = prediction.get("telemetry") or {}
    debug = prediction.get("debug") or {}
    status = debug.get("status")
    status = status if isinstance(status, str) else None
    cited = {citation["id"] for citation in prediction["citations"]}
    return {
        "ticket_id": label.ticket_id,
        "visibility": prediction["visibility"],
        "status": status,
        "failure_kind": _failure_kind(status),
        "solvability_correct": label.solvable_by_ai == prediction["solvable_by_ai"]["value"],
        "clarity_correct": label.is_clear == prediction["clarity"]["is_clear"],
        "technical_routing_correct": label.requires_technical_team == prediction["requires_technical_team"],
        "module_correct": (
            label.module == prediction["classification"]["module"] if label.module is not None else None
        ),
        "citation_hit": bool(cited.intersection(label.relevant_source_ids)) if label.relevant_source_ids else None,
        "latency_ms": _measurement(telemetry.get("latency_ms")),
        "input_tokens": _token_count(telemetry.get("input_tokens")),
        "output_tokens": _token_count(telemetry.get("output_tokens")),
        "cost_usd": _measurement(telemetry.get("cost_usd")),
        "usage_status": debug.get("usage_status"),
    }


def score_evaluation(labels: list[GoldLabels], predictions: list[dict]) -> EvaluationScores:
    """Score an ordered, one-to-one match of gold labels to predictions."""
    expected_ids = [label.ticket_id for label in labels]
    if not expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise EvaluationError("Scoring requires a non-empty dataset with unique gold ticket IDs")
    if [prediction.get("ticket_id") for prediction in predictions] != expected_ids:
        raise EvaluationError("Prediction ticket IDs do not match the gold dataset in order")

    tickets = [_ticket_diagnostic(label, prediction) for label, prediction in zip(labels, predictions)]
    matrices = {
        "solvability": ConfusionMatrix.compare(
            [label.solvable_by_ai for label in labels],
            [prediction["solvable_by_ai"]["value"] for prediction in predictions],
        ),
        "clarity_unclear": ConfusionMatrix.compare(
            [not label.is_clear for label in labels],
            [not prediction["clarity"]["is_clear"] for prediction in predictions],
        ),
        "technical_routing": ConfusionMatrix.compare(
            [label.requires_technical_team for label in labels],
            [prediction["requires_technical_team"] for prediction in predictions],
        ),
    }
    count = len(tickets)
    eligible = [row["citation_hit"] for row in tickets if row["citation_hit"] is not None]
    module_matches = [row["module_correct"] for row in tickets if row["module_correct"] is not None]
    latencies = sorted(row["latency_ms"] for row in tickets if row["latency_ms"] is not None)
    costs = [row["cost_usd"] for row in tickets if row["cost_usd"] is not None]
    within_target = sum(value <= 15_000 for value in latencies)
    total_cost = fsum(costs) if len(costs) == count else None
    metrics = {
        "solvability_accuracy": (matrices["solvability"].tp + matrices["solvability"].tn) / count,
        "clarity_f1": matrices["clarity_unclear"].f1,
        "technical_routing_f1": matrices["technical_routing"].f1,
        "citation_hit_rate": sum(eligible) / len(eligible) if eligible else 0.0,
        "avg_cost_usd_per_ticket": total_cost / count if total_cost is not None else None,
    }
    failures = {
        kind: sum(row["failure_kind"] == kind for row in tickets)
        for kind in ("api", "validation", "other")
    }
    diagnostics = {
        "evaluated_tickets": count,
        "successful_predictions": count - sum(failures.values()),
        "api_or_validation_failures": failures["api"] + failures["validation"],
        "failures": failures,
        "manual_predictions": sum(row["visibility"] == "manual" for row in tickets),
        "legitimate_manual_predictions": sum(
            row["visibility"] == "manual" and row["failure_kind"] is None for row in tickets
        ),
        "module_classification_accuracy": sum(module_matches) / len(module_matches) if module_matches else None,
        "module_labeled_tickets": len(module_matches),
        "citation_eligible_tickets": len(eligible),
        "confusion_matrices": {
            name: {**asdict(matrix), "precision": matrix.precision, "recall": matrix.recall, "f1": matrix.f1}
            for name, matrix in matrices.items()
        },
        "latency_measured_tickets": len(latencies),
        "average_latency_ms": fsum(latencies) / len(latencies) if latencies else None,
        "median_latency_ms": median(latencies) if latencies else None,
        "p95_latency_ms": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "within_15_seconds_tickets": within_target,
        "within_15_seconds_percentage": 100 * within_target / count if len(latencies) == count else None,
        "total_estimated_cost_usd": total_cost,
        "known_cost_subtotal_usd": fsum(costs) if costs else None,
        "unknown_cost_predictions": count - len(costs),
        "incomplete_usage_predictions": sum(row["usage_status"] == "incomplete" for row in tickets),
    }
    for field in ("input_tokens", "output_tokens"):
        values = [row[field] for row in tickets if row[field] is not None]
        diagnostics[f"total_reported_{field}"] = sum(values) if values else None
        diagnostics[f"unknown_{field}_predictions"] = count - len(values)

    rounded_metrics = {name: round(value, 4) if value is not None else None for name, value in metrics.items()}
    return EvaluationScores(rounded_metrics, diagnostics, tickets)
