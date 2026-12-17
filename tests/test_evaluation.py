import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jsonschema import ValidationError

from solution import __main__ as cli
from solution import evaluation
from solution import evaluation_diagnostics
from solution.evaluation_metrics import ConfusionMatrix, EvaluationError, GoldLabels, score_evaluation
from solution.llm_service import GeminiService, GeminiSettings, ProviderFailure
from solution.pipeline import PredictionPipeline
from solution.schemas import validate_metrics, validate_prediction


def prediction(
    ticket_id, *, solvable=False, clear=True, technical=False, module="finance",
    citations=(), latency=75, cost=0.0, input_tokens=10, output_tokens=5, status=None,
):
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": solvable, "confidence": 0.7, "reason": "Synthetic result."},
        "clarity": {
            "is_clear": clear, "missing_information": [],
            "suggested_rewrite": None if clear else "Add the affected workflow.",
        },
        "requires_technical_team": technical,
        "classification": {"module": module},
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [{"id": source_id} for source_id in citations],
        "confidence": 0.0,
        "telemetry": {
            "latency_ms": latency, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": cost, "model": "mock-model",
        },
        "debug": {"status": status} if status else {},
    }


def record(ticket_id="T-99001", **gold_overrides):
    return {
        "input": {
            "ticket_id": ticket_id, "created_at": "2026-12-01T10:00:00Z",
            "client_id": "C-SYNTHETIC", "subject": "Training request", "description": "Please train our team.",
        },
        "gold": {
            "solvable_by_ai": False, "is_clear": True, "requires_technical_team": False,
            "relevant_source_ids": [], "module": "other",
            **gold_overrides,
        },
    }


def write_dataset(path, *records):
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_perfect_predictions_and_incorrect_predictions():
    labels = [
        GoldLabels("T-99001", True, False, True, ("MOD-INVENTORY",)),
        GoldLabels("T-99002", False, True, False, ("T-99099",)),
    ]
    perfect = [
        prediction("T-99001", solvable=True, clear=False, technical=True, citations=("MOD-INVENTORY",)),
        prediction("T-99002", citations=("T-99099",)),
    ]
    missed = [
        prediction("T-99001"),
        prediction("T-99002", solvable=True, clear=False, technical=True),
    ]
    assert score_evaluation(labels, perfect).metrics == {
        "solvability_accuracy": 1.0, "clarity_f1": 1.0, "technical_routing_f1": 1.0,
        "citation_hit_rate": 1.0, "avg_cost_usd_per_ticket": 0.0,
    }
    assert score_evaluation(labels, missed).metrics == {
        "solvability_accuracy": 0.0, "clarity_f1": 0.0, "technical_routing_f1": 0.0,
        "citation_hit_rate": 0.0, "avg_cost_usd_per_ticket": 0.0,
    }


def test_mixed_classifications_citations_cost_and_latency_are_calculated_by_hand():
    labels = [
        GoldLabels("T-99001", True, False, True, ("T-98901", "MOD-FINANCE"), "finance"),
        GoldLabels("T-99002", False, False, False, ("MOD-SALES",), "sales"),
        GoldLabels("T-99003", True, True, True, (), None),
        GoldLabels("T-99004", False, True, False, ("MOD-INVENTORY",), "finance"),
    ]
    predictions = [
        prediction("T-99001", solvable=True, clear=False, technical=True, citations=("MOD-FINANCE",), latency=500, cost=0.001),
        prediction("T-99002", solvable=True, technical=True, citations=("MOD-FINANCE",), latency=2_500, cost=0.002),
        prediction("T-99003", clear=False, technical=True, citations=("MOD-FINANCE",), latency=15_000),
        prediction("T-99004", citations=("MOD-INVENTORY",), latency=20_000, cost=0.004),
    ]
    result = score_evaluation(labels, predictions)
    assert result.metrics == {
        "solvability_accuracy": 0.5, "clarity_f1": 0.5, "technical_routing_f1": 0.8,
        "citation_hit_rate": 0.6667, "avg_cost_usd_per_ticket": 0.0018,
    }
    assert result.diagnostics["confusion_matrices"]["clarity_unclear"] == {
        "tp": 1, "fp": 1, "tn": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5,
    }
    assert result.diagnostics["confusion_matrices"]["technical_routing"]["precision"] == pytest.approx(2 / 3)
    assert result.diagnostics["confusion_matrices"]["technical_routing"]["recall"] == 1.0
    assert result.diagnostics["module_classification_accuracy"] == pytest.approx(2 / 3)
    assert result.diagnostics["average_latency_ms"] == 9_500
    assert result.diagnostics["median_latency_ms"] == 8_750
    assert result.diagnostics["p95_latency_ms"] == 20_000
    assert result.diagnostics["within_15_seconds_percentage"] == 75
    assert result.diagnostics["total_estimated_cost_usd"] == pytest.approx(0.007)
    assert result.diagnostics["total_reported_input_tokens"] == 40
    assert [row["citation_hit"] for row in result.tickets] == [True, False, None, True]


def test_zero_denominators_use_assignment_conventions():
    empty_positive = ConfusionMatrix.compare([False], [False])
    missed_positive = ConfusionMatrix.compare([True], [False])
    false_alarm = ConfusionMatrix.compare([False], [True])
    assert (empty_positive.precision, empty_positive.recall, empty_positive.f1) == (0.0, 0.0, 1.0)
    assert (missed_positive.precision, missed_positive.recall, missed_positive.f1) == (0.0, 0.0, 0.0)
    assert (false_alarm.precision, false_alarm.recall, false_alarm.f1) == (0.0, 0.0, 0.0)
    result = score_evaluation([GoldLabels("T-99001", False, True, False, ())], [prediction("T-99001")])
    assert result.metrics["citation_hit_rate"] == 0.0
    assert result.diagnostics["module_classification_accuracy"] is None
    with pytest.raises(EvaluationError, match="non-empty"):
        score_evaluation([], [])


def test_unavailable_telemetry_is_not_assumed_free_or_fast():
    labels = [
        GoldLabels("T-99001", False, True, False, ()),
        GoldLabels("T-99002", False, True, False, ()),
        GoldLabels("T-99003", False, True, False, ()),
    ]
    partial = prediction("T-99002", cost=-1, input_tokens=-1, output_tokens=12)
    partial["debug"]["usage_status"] = "incomplete"
    absent = prediction("T-99003")
    del absent["telemetry"]
    result = score_evaluation(labels, [prediction("T-99001", cost=0.004), partial, absent])
    assert result.metrics["avg_cost_usd_per_ticket"] is None
    assert result.diagnostics["total_estimated_cost_usd"] is None
    assert result.diagnostics["known_cost_subtotal_usd"] == 0.004
    assert result.diagnostics["unknown_cost_predictions"] == 2
    assert result.diagnostics["unknown_input_tokens_predictions"] == 2
    assert result.diagnostics["total_reported_output_tokens"] == 17
    assert result.diagnostics["incomplete_usage_predictions"] == 1
    assert result.diagnostics["latency_measured_tickets"] == 2
    assert result.diagnostics["within_15_seconds_percentage"] is None


@pytest.mark.parametrize("ids", [("T-99002", "T-99001"), ("T-99001", "T-99001"), ("T-99001",)])
def test_scorer_requires_exact_prediction_id_alignment(ids):
    labels = [GoldLabels(ticket, False, True, False, ()) for ticket in ("T-99001", "T-99002")]
    with pytest.raises(EvaluationError, match="do not match"):
        score_evaluation(labels, [prediction(ticket) for ticket in ids])


@pytest.mark.parametrize(("rows", "error"), [
    ([], "at least one"),
    ([record(), record()], "duplicate ticket ID"),
    ([record("T-99001\n")], "invalid ticket ID"),
    ([record(solvable_by_ai=1)], "must be a boolean"),
    ([record(relevant_source_ids=[""])], "nonempty strings"),
    ([record(ticket_id="T-99001", module="unknown")], "assignment module"),
])
def test_evaluation_rejects_invalid_dataset_structure(tmp_path, rows, error):
    path = write_dataset(tmp_path / "gold.json", *rows)
    with pytest.raises(EvaluationError, match=error):
        evaluation.load_evaluation_data(path)


def test_embedded_gold_id_must_match_input(tmp_path):
    row = record()
    row["gold"]["ticket_id"] = "T-99002"
    path = write_dataset(tmp_path / "gold.json", row)
    with pytest.raises(EvaluationError, match="does not match the input"):
        evaluation.load_evaluation_data(path)


@pytest.fixture
def evaluation_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("CANDIDATE_NAME", "Synthetic Candidate")
    artifacts = tmp_path / "index" / "evaluation"
    monkeypatch.setattr(evaluation, "ARTIFACT_ROOT", artifacts)
    return tmp_path / "gold.json", tmp_path / "submission" / "metrics.json", artifacts


def test_evaluate_cli_publishes_schema_valid_metrics_and_keeps_artifacts_private(
    evaluation_paths, monkeypatch, capsys,
):
    gold, out, artifacts = evaluation_paths
    rows = [record(), record("T-99002")]
    write_dataset(gold, *rows)
    pipeline = PredictionPipeline(None, GeminiService(GeminiSettings(api_key="mock")))
    pipeline.predict = AsyncMock(side_effect=[
        prediction("T-99001", module="other", cost=0.002),
        prediction("T-99002", module="other", cost=0.003),
    ])
    constructions = []

    def build():
        constructions.append(pipeline)
        return pipeline

    monkeypatch.setattr(evaluation, "_build_pipeline", build)
    assert cli.main(["evaluate", "--gold", str(gold), "--out", str(out)]) == 0
    assert constructions == [pipeline]
    assert [call.args[0] for call in pipeline.predict.await_args_list] == [row["input"] for row in rows]
    document = json.loads(out.read_text(encoding="utf-8"))
    validate_metrics(document)
    assert document["candidate_name"] == "Synthetic Candidate"
    assert document["n_tickets"] == 2
    assert document["metrics"]["avg_cost_usd_per_ticket"] == 0.0025
    assert [path.name for path in out.parent.iterdir()] == ["metrics.json"]
    run = next(artifacts.iterdir())
    assert {path.name for path in run.iterdir()} == {"predictions.jsonl", "tickets.jsonl", "diagnostics.json"}
    predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    assert [item["ticket_id"] for item in predictions] == ["T-99001", "T-99002"]
    captured = capsys.readouterr()
    assert "processed 2/2" in captured.err
    assert "Wrote validated metrics" in captured.out


def test_api_failures_keep_manual_predictions_without_overwriting_metrics(evaluation_paths, monkeypatch, capsys):
    gold, out, artifacts = evaluation_paths
    write_dataset(gold, record(), record("T-99002"), record("T-99003"))
    out.parent.mkdir()
    out.write_text("previous file", encoding="utf-8")
    pipeline = PredictionPipeline(None, GeminiService(GeminiSettings(api_key="mock")))
    pipeline.predict = AsyncMock(side_effect=[
        prediction("T-99001", cost=-1, input_tokens=-1, output_tokens=-1, status="api_timeout"),
        prediction("T-99002", status="invalid_model_response"),
        prediction("T-99003", status="needs_clarification"),
    ])
    monkeypatch.setattr(evaluation, "_build_pipeline", lambda: pipeline)
    assert cli.main(["evaluate", "--gold", str(gold), "--out", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "previous file"
    run = next(artifacts.iterdir())
    diagnostics = json.loads((run / "diagnostics.json").read_text())
    assert diagnostics["evaluated_tickets"] == diagnostics["manual_predictions"] == 3
    assert diagnostics["legitimate_manual_predictions"] == diagnostics["successful_predictions"] == 1
    assert diagnostics["api_or_validation_failures"] == 2
    assert diagnostics["failures"] == {"api": 1, "validation": 1, "other": 0}
    assert diagnostics["unknown_cost_predictions"] == 1
    assert "unknown for 1 tickets" in capsys.readouterr().err


def test_unexpected_failure_and_wrong_id_get_ordered_manual_fallback(evaluation_paths, monkeypatch):
    gold, out, artifacts = evaluation_paths
    write_dataset(gold, record(), record("T-99002"))
    pipeline = PredictionPipeline(None, GeminiService(GeminiSettings(api_key="mock")))
    pipeline.predict = AsyncMock(side_effect=[RuntimeError("private error"), prediction("T-99999")])
    monkeypatch.setattr(evaluation, "_build_pipeline", lambda: pipeline)
    assert cli.main(["evaluate", "--gold", str(gold), "--out", str(out)]) == 1
    assert not out.exists()
    path = next(artifacts.iterdir()) / "predictions.jsonl"
    predictions = [json.loads(line) for line in path.read_text().splitlines()]
    assert [item["ticket_id"] for item in predictions] == ["T-99001", "T-99002"]
    assert [item["debug"]["status"] for item in predictions] == [
        "evaluation_prediction_failed", "evaluation_ticket_id_mismatch",
    ]
    for item in predictions:
        validate_prediction(item)
        assert item["visibility"] == "manual"
        assert item["telemetry"]["cost_usd"] == -1
    assert "private error" not in path.read_text()


def test_metrics_schema_failure_leaves_no_partial_output(tmp_path):
    out = tmp_path / "submission" / "metrics.json"
    with pytest.raises(EvaluationError, match="failed the assignment schema"):
        evaluation._publish_metrics(out, {"metrics": {"avg_cost_usd_per_ticket": None}})
    assert not out.exists()
    assert not out.parent.exists()


def test_gold_labels_never_enter_retrieval_or_gemini(evaluation_paths, monkeypatch):
    gold, out, _ = evaluation_paths
    write_dataset(gold, record(reference_solution="PRIVATE_GOLD_CANARY", relevant_source_ids=["T-88888"]))
    queries, prompts = [], []

    class Retriever:
        def search(self, query, *, portal_module):
            queries.append(query)
            return []

    class Transport:
        async def generate(self, prompt, instructions, schema, timeout):
            prompts.append(prompt)
            return SimpleNamespace(
                text=json.dumps({
                    "request_kind": "out_of_scope", "is_clear": True, "missing_information": [], "module": "other",
                    "requires_technical_team": False, "assessment_confidence": 0.9, "evidence": [],
                }),
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
            )

        async def aclose(self):
            pass

    pipeline = PredictionPipeline(
        Retriever(), GeminiService(GeminiSettings(api_key="mock", input_price=1, output_price=1), transport=Transport())
    )
    monkeypatch.setattr(evaluation, "_build_pipeline", lambda: pipeline)
    assert asyncio.run(evaluation.evaluate(gold, out)) == 0
    assert len(queries) == len(prompts) == 1
    assert "Please train our team." in prompts[0] and "Please train our team." in queries[0]
    assert all(marker not in "\n".join(queries + prompts) for marker in ("PRIVATE_GOLD_CANARY", "T-88888"))


def test_real_pipeline_api_fallback_is_scored_and_saved(evaluation_paths, monkeypatch):
    gold, out, artifacts = evaluation_paths
    write_dataset(gold, record())

    class Retriever:
        def search(self, query, *, portal_module):
            return []

    class FailedTransport:
        async def generate(self, *args):
            raise ProviderFailure("api_authentication")

        async def aclose(self):
            pass

    pipeline = PredictionPipeline(
        Retriever(), GeminiService(GeminiSettings(api_key="mock"), transport=FailedTransport())
    )
    monkeypatch.setattr(evaluation, "_build_pipeline", lambda: pipeline)
    assert cli.main(["evaluate", "--gold", str(gold), "--out", str(out)]) == 1
    assert not out.exists()
    run = next(artifacts.iterdir())
    actual = json.loads((run / "predictions.jsonl").read_text())
    validate_prediction(actual)
    assert actual["ticket_id"] == "T-99001"
    assert actual["visibility"] == "manual"
    assert actual["debug"]["status"] == "api_authentication"
    diagnostic = json.loads((run / "tickets.jsonl").read_text())
    assert diagnostic["failure_kind"] == "api"
    assert diagnostic["solvability_correct"]
    assert diagnostic["cost_usd"] is None


def test_offline_diagnostics_reads_artifacts_without_publishing_or_running_pipeline(tmp_path, monkeypatch, capsys):
    gold = write_dataset(
        tmp_path / "gold.json", record(relevant_source_ids=["MOD-FINANCE", "T-98765"]),
        record("T-99002", relevant_source_ids=["MOD-SALES"]), record("T-99003"),
    )
    run = tmp_path / "run"
    run.mkdir()
    saved = run / "predictions.jsonl"
    rows = [
        prediction("T-99001", citations=["MOD-FINANCE"], cost=0.003, latency=1_000,
                   status="needs_clarification"),
        prediction("T-99002", cost=-1, latency=10_000, status="api_timeout"),
        prediction("T-99003", cost=0, latency=20_000),
    ]
    rows[0]["debug"]["grounding"] = {
        "retrieved": [{"id": "MOD-FINANCE", "relevance": 0.9}],
        "rejections": [{"reason": "no_supported_public_action"}, {"reason": "PRIVATE_CANARY"}],
    }
    saved.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    before = saved.read_bytes()

    def no_pipeline():
        pytest.fail("Offline evaluation must not build a prediction pipeline")

    monkeypatch.setattr(evaluation, "_build_pipeline", no_pipeline)
    monkeypatch.setattr(sys, "argv", ["evaluation_diagnostics", "--run-dir", str(run), "--gold", str(gold)])
    assert evaluation_diagnostics.main() == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["preliminary_metrics"]["citation_hit_rate"] == 0.5
    assert result["preliminary_metrics"]["avg_cost_usd_per_ticket"] is None
    assert result["retrieval_coverage"] == {
        "eligible_tickets": 2, "tickets_with_trace": 1, "tickets_without_trace": 1,
        "hit_tickets": 1, "hit_rate_on_observed": 1.0, "mean_recall_on_observed": 0.5,
    }
    assert result["manual_routing_reasons"] == {"api_timeout": 1, "manual_review": 1, "needs_clarification": 1}
    assert result["grounding_rejections"] == {"no_supported_public_action": 1}
    assert result["latency"]["p95_latency_ms"] == 20_000
    assert result["known_cost_subtotal_usd"] == pytest.approx(0.003)
    assert result["unknown_cost_predictions"] == 1
    assert "PRIVATE_CANARY" not in captured.out
    assert saved.read_bytes() == before
    assert list(run.iterdir()) == [saved]


def test_offline_diagnostics_refuses_predictions_from_a_different_dataset(tmp_path):
    gold = write_dataset(tmp_path / "gold.json", record())
    (tmp_path / "predictions.jsonl").write_text(json.dumps(prediction("T-99002")), encoding="utf-8")
    with pytest.raises(EvaluationError, match="do not match"):
        evaluation_diagnostics.summarize_run(gold, tmp_path)


@pytest.mark.parametrize(("status", "attempted"), [("api_invalid_request", 2), ("api_quota_exhausted", 1)])
def test_unrecoverable_provider_errors_stop_batch_without_publishing_partial_metrics(
    evaluation_paths, monkeypatch, status, attempted,
):
    gold, out, artifacts = evaluation_paths
    write_dataset(gold, *(record(f"T-{i}") for i in range(99001, 99005)))
    out.parent.mkdir()
    out.write_text("previous metrics", encoding="utf-8")
    pipeline = PredictionPipeline(None, GeminiService(GeminiSettings(api_key="mock")))
    pipeline.predict = AsyncMock(side_effect=[
        prediction(f"T-{i}", status=status, cost=-1) for i in range(99001, 99005)
    ])
    monkeypatch.setattr(evaluation, "_build_pipeline", lambda: pipeline)
    assert cli.main(["evaluate", "--gold", str(gold), "--out", str(out)]) == 1
    assert pipeline.predict.await_count == attempted
    assert out.read_text(encoding="utf-8") == "previous metrics"
    run = next(artifacts.iterdir())
    diagnostics = json.loads((run / "diagnostics.json").read_text())
    assert diagnostics["status"] == "aborted"
    assert diagnostics["requested_tickets"] == 4
    assert diagnostics["processed_tickets"] == attempted
    assert len((run / "predictions.jsonl").read_text().splitlines()) == attempted
    assert not (run / "tickets.jsonl").exists()
