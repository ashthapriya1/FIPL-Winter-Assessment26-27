"""Run the assignment's evaluation and publish validated submission metrics."""

import json
import logging
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from time import perf_counter

from jsonschema import ValidationError

from .config import PROJECT_ROOT
from .data_loader import load_practice_records
from .evaluation_metrics import EvaluationError, EvaluationScores, GoldLabels, score_evaluation
from .pipeline import PredictionPipeline
from .prediction_io import _build_pipeline, close_pipeline
from .schemas import is_ticket_id, prediction_modules, validate_metrics, validate_prediction

ARTIFACT_ROOT = PROJECT_ROOT / "index" / "evaluation"
LOGGER = logging.getLogger(__name__)


def load_evaluation_data(path: Path) -> tuple[list[dict], list[GoldLabels]]:
    """Validate the dataset and return inputs and scoring labels independently."""
    records = load_practice_records(path)
    if not records:
        raise EvaluationError("The evaluation dataset must contain at least one ticket")

    tickets = []
    labels = []
    seen = set()
    for number, record in enumerate(records, start=1):
        ticket = record["input"]
        ticket_id = ticket["ticket_id"]
        location = f"record {number}"
        if not is_ticket_id(ticket_id):
            raise EvaluationError(f"{location}: invalid ticket ID")
        if ticket_id in seen:
            raise EvaluationError(f"{location}: duplicate ticket ID {ticket_id}")
        seen.add(ticket_id)

        gold = record["gold"]
        for field in ("solvable_by_ai", "is_clear", "requires_technical_team"):
            if type(gold.get(field)) is not bool:
                raise EvaluationError(f"{location}: gold.{field} must be a boolean")
        source_ids = gold.get("relevant_source_ids")
        if not isinstance(source_ids, list) or not all(
            isinstance(source, str) and source.strip() for source in source_ids
        ):
            raise EvaluationError(f"{location}: gold.relevant_source_ids must be a list of nonempty strings")
        if "ticket_id" in gold and gold["ticket_id"] != ticket_id:
            raise EvaluationError(f"{location}: gold ticket ID does not match the input ticket ID")
        module = gold.get("module")
        if module is not None and module not in prediction_modules():
            raise EvaluationError(f"{location}: gold.module is not an assignment module")
        tickets.append(ticket)
        labels.append(GoldLabels(
            ticket_id=ticket_id, solvable_by_ai=gold["solvable_by_ai"], is_clear=gold["is_clear"],
            requires_technical_team=gold["requires_technical_team"],
            relevant_source_ids=tuple(source_ids), module=module,
        ))
    return tickets, labels


async def _predict_ticket(pipeline: PredictionPipeline, ticket: dict) -> dict:
    started = perf_counter()
    ticket_id = ticket["ticket_id"]
    try:
        prediction = await pipeline.predict(dict(ticket))
    except Exception as error:
        LOGGER.warning("Evaluation prediction failed for %s (%s)", ticket_id, type(error).__name__)
        return pipeline.failure_prediction(ticket_id, started, "evaluation_prediction_failed")
    try:
        validate_prediction(prediction)
        # Reject non-finite numbers before writing an internal JSONL record.
        json.dumps(prediction, allow_nan=False)
    except (ValidationError, TypeError, ValueError, RecursionError):
        return pipeline.failure_prediction(ticket_id, started, "evaluation_prediction_invalid")
    if prediction["ticket_id"] != ticket_id:
        return pipeline.failure_prediction(ticket_id, started, "evaluation_ticket_id_mismatch")
    return prediction


async def _predict_batch(pipeline: PredictionPipeline, tickets: list[dict]) -> tuple[list[dict], str | None]:
    """The prediction stage receives only ticket inputs."""
    predictions = []
    count = len(tickets)
    consecutive_invalid = 0
    for number, ticket in enumerate(tickets, start=1):
        prediction = await _predict_ticket(pipeline, ticket)
        predictions.append(prediction)
        status = prediction.get("debug", {}).get("status")
        consecutive_invalid = consecutive_invalid + 1 if status == "api_invalid_request" else 0
        if number < count:
            if status == "api_quota_exhausted":
                return predictions, "Gemini reported an exhausted quota"
            if consecutive_invalid >= 2:
                return predictions, "Gemini rejected two consecutive requests as invalid"
        if number == 1 or number % 5 == 0 or number == count:
            print(f"evaluate: processed {number}/{count} tickets", file=sys.stderr, flush=True)
    return predictions, None


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")


def _write_artifacts(run_dir: Path, predictions: list[dict], scores: EvaluationScores) -> None:
    _write_jsonl(run_dir / "predictions.jsonl", predictions)
    _write_jsonl(run_dir / "tickets.jsonl", scores.tickets)
    (run_dir / "diagnostics.json").write_text(
        json.dumps(scores.diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _publish_metrics(output_path: Path, document: dict) -> None:
    try:
        validate_metrics(document)
    except ValidationError:
        raise EvaluationError("Generated metrics failed the assignment schema") from None
    output = json.dumps(document, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=output_path.parent, mode="w", encoding="utf-8", newline="\n", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(output)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


async def evaluate(gold_path: Path, output_path: Path) -> int:
    """Evaluate once with the same prediction configuration as the predict CLI."""
    resolved_output = output_path.resolve()
    if resolved_output == gold_path.resolve() or "report.md" in (
        output_path.name.casefold(), resolved_output.name.casefold(),
    ):
        raise EvaluationError("The metrics output must be separate from the dataset and report")
    candidate_name = os.getenv("CANDIDATE_NAME", "").strip()
    if not candidate_name:
        raise EvaluationError("Set CANDIDATE_NAME to the name for metrics.json before evaluating")

    tickets, labels = load_evaluation_data(gold_path)
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=ARTIFACT_ROOT))
    print(f"evaluate: predicting {len(tickets)} tickets", file=sys.stderr, flush=True)
    pipeline = _build_pipeline()
    try:
        setup_failed = pipeline.initial_failure is not None or not pipeline.model.settings.api_key
        predictions, stop_reason = await _predict_batch(pipeline, tickets)
    finally:
        await close_pipeline(pipeline)

    if stop_reason is not None:
        _write_jsonl(run_dir / "predictions.jsonl", predictions)
        (run_dir / "diagnostics.json").write_text(json.dumps({
            "status": "aborted", "requested_tickets": len(tickets),
            "processed_tickets": len(predictions), "reason": stop_reason,
        }, indent=2) + "\n", encoding="utf-8")
        raise EvaluationError(
            f"{stop_reason}. Stopped after {len(predictions)}/{len(tickets)} tickets. "
            f"Partial internal artifacts: {run_dir}. No new metrics were published."
        )

    scores = score_evaluation(labels, predictions)
    _write_artifacts(run_dir, predictions, scores)
    diagnostics = scores.diagnostics
    print(
        f"Evaluated {len(tickets)} tickets. {diagnostics['successful_predictions']} completed, "
        f"{diagnostics['manual_predictions']} manual, {diagnostics['api_or_validation_failures']} API/validation "
        f"failures, {diagnostics['failures']['other']} other failures."
    )
    print(f"Internal artifacts: {run_dir}")
    if setup_failed:
        raise EvaluationError("The prediction pipeline could not start normally. No new metrics were published.")
    if diagnostics["unknown_cost_predictions"]:
        raise EvaluationError(
            f"Estimated cost is unknown for {diagnostics['unknown_cost_predictions']} tickets. "
            "The official average requires a known cost for every ticket. No new metrics were published."
        )

    _publish_metrics(output_path, {
        "schema_version": "1.0",
        "candidate_name": candidate_name,
        "dataset": gold_path.name,
        "n_tickets": len(tickets),
        "metrics": scores.metrics,
    })
    print(f"Wrote validated metrics to {output_path}")
    return 0
