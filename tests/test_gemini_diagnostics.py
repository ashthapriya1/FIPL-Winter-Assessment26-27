"""Verify diagnostics and the installed SDK's HTTP request without making live calls."""

import asyncio
import json
import logging
import sys
from types import SimpleNamespace

import pytest

from solution import __main__ as cli
from solution import gemini_diagnostic, llm_service, prediction_io
from solution.llm_service import DEFAULT_MODEL, GeminiService, GeminiSettings, ModelFailure
from solution.pipeline import PredictionPipeline
from solution.prompts import gemini_analysis_schema
from solution.retriever import Evidence
from solution.schemas import validate_prediction

KEY = "SYNTHETIC_KEY_DO_NOT_LOG"
SECRET = "RESTRICTED_TEXT_DO_NOT_LOG"
AUTHORIZATION = "Bearer SYNTHETIC_AUTH_HEADER"
TICKET = {
    "ticket_id": "T-93000",
    "created_at": "2026-12-01T10:00:00Z",
    "client_id": "C-SYNTHETIC",
    "subject": "Posting is blocked",
    "description": SECRET,
}


@pytest.fixture
def mock_sdk(monkeypatch):
    genai = pytest.importorskip("google.genai")
    httpx = pytest.importorskip("httpx")
    real_client = genai.Client

    def make_pipeline(
        status, rpc_status, *, error_info=None, message="", retry_after=None, transport_error=None,
        finish_reason=None, include_ticket_text=True,
    ):
        requests = []

        def send(request):
            requests.append(request)
            if transport_error is not None:
                raise getattr(httpx, transport_error)(f"{KEY} {SECRET}", request=request)
            if finish_reason is not None:
                return httpx.Response(200, json={
                    "candidates": [{
                        "finishReason": finish_reason,
                        "content": {"role": "model", "parts": [{"text": message}]},
                    }],
                    "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
                })
            details = []
            if error_info is not None:
                details.append({"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": error_info})
            headers = {"Retry-After": retry_after} if retry_after is not None else {}
            return httpx.Response(status, headers=headers, json={"error": {
                "code": status, "status": rpc_status,
                "message": f"{message} {SECRET if include_ticket_text else ''} {KEY} Authorization: {AUTHORIZATION}",
                "details": details,
            }})

        def client(**kwargs):
            kwargs["http_options"].async_client_args = {"transport": httpx.MockTransport(send)}
            return real_client(**kwargs)

        monkeypatch.setattr(genai, "Client", client)
        monkeypatch.setattr(llm_service, "RETRY_DELAY_SECONDS", 0)
        retriever = SimpleNamespace(search=lambda *args, **kwargs: [
            Evidence("T-10002", "ticket", 0.5, SECRET, {"resolved_by_role": "developer"})
        ])
        return PredictionPipeline(retriever, GeminiService(GeminiSettings(api_key=KEY))), requests

    return make_pipeline


def test_installed_sdk_surfaces_finish_reason_without_exposing_content(mock_sdk, caplog):
    assistant, requests = mock_sdk(200, None, message='{"evidence": [' + SECRET, finish_reason="MAX_TOKENS")
    result = asyncio.run(_predict_and_close(assistant))
    validate_prediction(result)
    assert len(requests) == 1
    assert result["visibility"] == "manual"
    assert result["debug"]["analysis_validation"]["finish_reason"] == "MAX_TOKENS"
    assert result["debug"]["analysis_validation"]["category"] == "truncated_output"
    assert result["telemetry"]["output_tokens"] == 20
    assert SECRET not in caplog.text


async def _predict_and_close(assistant):
    try:
        return await assistant.predict(TICKET)
    finally:
        await assistant.model.aclose()


@pytest.mark.parametrize(
    ("http", "rpc_status", "code", "message", "category", "attempts"),
    [
        (400, "INVALID_ARGUMENT", "API_KEY_INVALID", "", "api_authentication", 1),
        (403, "PERMISSION_DENIED", None, "", "api_authentication", 1),
        (404, "NOT_FOUND", None, "", "api_model_not_found", 1),
        (400, "INVALID_ARGUMENT", None, "Invalid responseJsonSchema", "api_invalid_request", 1),
        (429, "RESOURCE_EXHAUSTED", "QUOTA_EXCEEDED", "", "api_quota_exhausted", 1),
        (429, "RESOURCE_EXHAUSTED", None, "limit: 0", "api_quota_exhausted", 1),
        (429, "RESOURCE_EXHAUSTED", None, "", "api_rate_limited", 2),
        (504, "DEADLINE_EXCEEDED", None, "", "api_timeout", 2),
        (503, "UNAVAILABLE", None, "", "api_temporary_service", 2),
    ],
)
def test_classifies_real_sdk_errors_without_logging_raw_data(
    mock_sdk, caplog, http, rpc_status, code, message, category, attempts,
):
    assistant, requests = mock_sdk(http, rpc_status, error_info=code, message=message)
    result = asyncio.run(_predict_and_close(assistant))

    validate_prediction(result)
    assert result["visibility"] == "manual"
    assert result["debug"]["status"] == category
    assert result["debug"]["usage_status"] == "incomplete"
    assert result["telemetry"]["cost_usd"] == -1
    assert len(requests) == attempts
    logs = [record.getMessage() for record in caplog.records if record.name == llm_service.__name__]
    assert len(logs) == attempts
    actual_exception = "ClientError" if http < 500 else "ServerError"
    assert f"exception={actual_exception}" in logs[-1]
    assert f"http_status={http}" in logs[-1]
    assert f"provider_code={code or rpc_status}" in logs[-1]
    if message.startswith("Invalid response"):
        assert "Gemini rejected the structured output schema." in logs[-1]
    for value in (KEY, SECRET, AUTHORIZATION, "Authorization:"):
        assert value not in caplog.text
        assert value not in json.dumps(result)


def test_installed_sdk_wire_configuration_and_retry_after_budget(mock_sdk, caplog):
    assistant, requests = mock_sdk(429, "RESOURCE_EXHAUSTED", retry_after="30")
    result = asyncio.run(_predict_and_close(assistant))
    assert result["debug"]["status"] == "api_rate_limited"
    assert len(requests) == 1
    request = requests[0]
    wire = json.loads(request.content)["generationConfig"]
    assert wire["responseMimeType"] == "application/json"
    assert wire["responseJsonSchema"]["type"] == "object"
    assert wire["responseJsonSchema"]["additionalProperties"] is False
    assert wire["responseJsonSchema"] == gemini_analysis_schema()
    actions = wire["responseJsonSchema"]["properties"]["evidence"]["items"]["properties"]["public_actions"]
    assert actions == {"type": ["array", "null"], "maxItems": 3, "items": {"type": "string"}}
    assert wire["maxOutputTokens"] == 1536
    assert "responseSchema" not in wire
    assert "temperature" not in wire
    assert request.url.path.endswith(f"/v1beta/models/{DEFAULT_MODEL}:generateContent")
    assert request.extensions["timeout"]["read"] == 12.0
    assert request.headers["X-Server-Timeout"] == "12"
    assert "retry=no" in caplog.text


@pytest.mark.parametrize(("remaining", "expected", "header"), [
    (10.0001, 10.0, "10"), (10.3479, 10.347, "11"), (9.9999, None, None),
])
def test_installed_sdk_honors_effective_timeout_floor(mock_sdk, monkeypatch, remaining, expected, header):
    assistant, requests = mock_sdk(400, "INVALID_ARGUMENT")
    monkeypatch.setattr(llm_service, "perf_counter", lambda: 0.0)

    async def run():
        try:
            await assistant.model.analyze("synthetic", "synthetic", gemini_analysis_schema(), deadline=remaining)
        finally:
            await assistant.model.aclose()

    with pytest.raises(ModelFailure) as failure:
        asyncio.run(run())
    if expected is None:
        assert requests == []
        assert failure.value.reason == "api_timeout"
        assert failure.value.usage.input_tokens == 0
    else:
        assert len(requests) == 1
        assert failure.value.reason == "api_invalid_request"
        assert requests[0].extensions["timeout"]["read"] == expected
        assert requests[0].headers["X-Server-Timeout"] == header


def test_single_request_probe_uses_production_wire_and_sanitizes_provider_error(mock_sdk, capsys):
    assistant, requests = mock_sdk(
        400, "INVALID_ARGUMENT", message="Response schema exceeds the decoder state limit.",
        include_ticket_text=False,
    )
    production = asyncio.run(_predict_and_close(assistant))
    assert production["debug"]["status"] == "api_invalid_request"
    assert asyncio.run(gemini_diagnostic.run_single_request(assistant.model.settings)) == 1
    # One request each, even when the provider rejects both.
    assert len(requests) == 2
    first, probe = requests
    assert first.url.path == probe.url.path
    assert first.headers["X-Server-Timeout"] == probe.headers["X-Server-Timeout"] == "12"
    first_body, probe_body = json.loads(first.content), json.loads(probe.content)
    assert first_body["generationConfig"] == probe_body["generationConfig"]
    assert first_body["systemInstruction"] == probe_body["systemInstruction"]
    assert SECRET not in probe.content.decode()
    captured = capsys.readouterr()
    config = json.loads(captured.out)
    assert config["model"] == DEFAULT_MODEL
    assert config["sdk_timeout_ms"] == 12000
    assert config["sdk_attempts"] == 1
    assert "category=api_invalid_request" in captured.err
    assert "Response schema exceeds the decoder state limit." in captured.err
    assert all(value not in captured.out + captured.err for value in (KEY, SECRET, AUTHORIZATION))


@pytest.mark.parametrize(("exception_type", "reason"), [
    ("ReadTimeout", "api_timeout"),
    ("ConnectError", "api_connection_failed"),
])
def test_transport_failure_logs_the_httpx_exception_type(mock_sdk, caplog, exception_type, reason):
    assistant, requests = mock_sdk(None, None, transport_error=exception_type)
    result = asyncio.run(_predict_and_close(assistant))
    validate_prediction(result)
    assert result["debug"]["status"] == reason
    assert len(requests) == 2
    assert f"exception={exception_type} http_status=- provider_code=-" in caplog.text
    assert KEY not in caplog.text
    assert SECRET not in caplog.text


def test_cli_diagnostics_go_to_stderr_with_valid_jsonl(mock_sdk, monkeypatch, tmp_path, capsys):
    assistant, _ = mock_sdk(400, "INVALID_ARGUMENT", error_info=SECRET)
    monkeypatch.setattr(prediction_io, "_build_pipeline", lambda: assistant)
    handler = logging.StreamHandler(sys.stderr)
    monkeypatch.setattr(llm_service.LOGGER, "handlers", [handler])
    monkeypatch.setattr(llm_service.LOGGER, "propagate", False)
    source = tmp_path / "synthetic.jsonl"
    destination = tmp_path / "predictions.jsonl"
    source.write_text(json.dumps(TICKET) + "\n", encoding="utf-8")

    assert cli.main(["predict", "--input", str(source), "--output", str(destination)]) == 0
    captured = capsys.readouterr()
    assert "category=api_invalid_request" in captured.err
    assert "provider_code=INVALID_ARGUMENT" in captured.err
    assert SECRET not in captured.err
    assert "Gemini request failed" not in captured.out
    lines = destination.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    validate_prediction(json.loads(lines[0]))
