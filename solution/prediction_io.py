"""Run the prediction pipeline over a JSONL file."""

import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .data_loader import DataLoadError, iter_ticket_inputs
from .llm_service import GeminiService, GeminiSettings
from .pipeline import PredictionPipeline
from .retriever import HybridRetriever

LOGGER = logging.getLogger(__name__)


def _build_pipeline(
    *, retriever_factory: Callable[[], HybridRetriever] = HybridRetriever,
) -> PredictionPipeline:
    try:
        settings = GeminiSettings.from_environment()
    except ValueError as error:
        LOGGER.warning("Gemini configuration error (%s). Tickets will go to manual review.", error)
        return PredictionPipeline(None, GeminiService(GeminiSettings()), initial_failure="invalid_config")

    model = GeminiService(settings)
    if not settings.api_key:
        LOGGER.warning("MODEL_API_KEY is missing. Tickets will go to manual review.")
        return PredictionPipeline(None, model)
    try:
        retriever = retriever_factory()
    except Exception as error:
        LOGGER.warning("Could not open retrieval index (%s). Tickets will go to manual review.", type(error).__name__)
        return PredictionPipeline(None, model, initial_failure="retrieval_failure")
    return PredictionPipeline(retriever, model)


async def close_pipeline(pipeline: PredictionPipeline) -> None:
    try:
        await pipeline.model.aclose()
    except (OSError, RuntimeError) as error:
        LOGGER.warning("Could not close Gemini client (%s)", type(error).__name__)


async def predict_jsonl(input_path: Path, output_path: Path) -> int:
    """Write valid tickets in order and report any rejected input lines."""
    if input_path.resolve() == output_path.resolve():
        raise DataLoadError("The input and output paths must refer to different files")

    invalid = 0
    written = 0
    manual = 0
    pipeline = None

    def report_invalid(error: DataLoadError) -> None:
        nonlocal invalid
        invalid += 1
        print(f"predict: {error}", file=sys.stderr)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=output_path.parent, mode="w", encoding="utf-8", newline="\n",
            suffix=".jsonl", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            for ticket in iter_ticket_inputs(input_path, on_error=report_invalid):
                if pipeline is None:
                    pipeline = _build_pipeline()
                started = perf_counter()
                try:
                    prediction = await pipeline.predict(ticket)
                except Exception as error:
                    LOGGER.warning("Prediction failed unexpectedly (%s)", type(error).__name__)
                    prediction = pipeline.failure_prediction(
                        ticket["ticket_id"], started, "prediction_pipeline_failure",
                    )
                output.write(json.dumps(prediction, ensure_ascii=True, allow_nan=False) + "\n")
                written += 1
                manual += prediction["visibility"] == "manual"
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if pipeline is not None:
            await close_pipeline(pipeline)
    print(f"Wrote {written} predictions ({manual} manual, {invalid} invalid input lines) to {output_path}")
    return 1 if invalid else 0
