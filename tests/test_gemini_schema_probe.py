import asyncio
import json

import pytest
from jsonschema import ValidationError
from jsonschema.validators import Draft202012Validator

from solution.gemini_diagnostic import run_probe
from solution.llm_service import GeminiSettings
from solution.prompts import analysis_schema, gemini_analysis_schema


VALID_ANALYSIS = {
    "request_kind": "support", "is_clear": True, "missing_information": [],
    "module": "finance", "requires_technical_team": False,
    "assessment_confidence": 0.8, "evidence": [],
}


@pytest.mark.parametrize(("overrides", "fails_on_wire"), [
    ({"request_kind": "made-up-kind"}, True),
    ({"assessment_confidence": 1.5}, True),
    ({"missing_information": ["error"] * 5}, True),
    ({"evidence": [{"id": "", "source_type": "ticket", "support_ref": "solution"}]}, False),
    ({"evidence": [{"id": "T-98001", "source_type": "ticket", "excerpt": "Long enough", "public_actions": ["invented"]}]}, False),
])
def test_value_constraints_are_enforced_locally(overrides, fails_on_wire):
    record = {**VALID_ANALYSIS, **overrides}
    wire = Draft202012Validator(gemini_analysis_schema())
    assert wire.is_valid(record) is not fails_on_wire
    with pytest.raises(ValidationError):
        Draft202012Validator(analysis_schema()).validate(record)


def test_wire_schema_has_only_the_model_fields_and_structural_keywords():
    def check(node):
        assert set(node) <= {
            "type", "properties", "required", "additionalProperties", "items", "enum", "minimum", "maximum",
            "maxItems",
        }
        for child in node.get("properties", {}).values():
            check(child)
        if "items" in node:
            check(node["items"])

    schema = gemini_analysis_schema()
    check(schema)
    assert set(schema["required"]) == set(VALID_ANALYSIS)
    assert "optional_information" in schema["properties"]
    assert schema["additionalProperties"] is False


def test_probe_isolates_configuration_with_the_installed_sdk(monkeypatch, capsys):
    genai = pytest.importorskip("google.genai")
    httpx = pytest.importorskip("httpx")
    real_client = genai.Client
    requests = []
    secret = "Synthetic+Probe/Key"
    unrelated_token = "SYNTHETIC_AUTHORIZATION_SECRET"

    def send(request):
        payload = json.loads(request.content)
        requests.append(payload)
        config = payload.get("generationConfig", {})
        schema = config.get("responseJsonSchema", {})
        fields = schema.get("properties", {})
        if "evidence" in fields and "minLength" in fields["evidence"]["items"]["properties"]["id"]:
            return httpx.Response(400, json={"error": {
                "code": 400, "status": "INVALID_ARGUMENT",
                "message": f"Schema state space exceeded. key={secret} Authorization: Bearer {unrelated_token}",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.BadRequest",
                    "fieldViolations": [{"field": "generationConfig.responseJsonSchema",
                                         "description": "Nested bounds exceed supported complexity."}],
                }],
            }})
        if "request_kind" in fields:
            output = json.dumps(VALID_ANALYSIS)
        elif config.get("responseMimeType") == "application/json":
            output = '{"greeting":"Hello"}'
        else:
            output = "Hello."
        return httpx.Response(200, json={"candidates": [
            {"content": {"role": "model", "parts": [{"text": output}]}}
        ]})

    def client(**kwargs):
        kwargs["http_options"].async_client_args = {"transport": httpx.MockTransport(send)}
        return real_client(**kwargs)

    monkeypatch.setattr(genai, "Client", client)
    assert asyncio.run(run_probe(GeminiSettings(api_key=secret), include_legacy=True)) == 0
    assert len(requests) == 7
    configs = [request.get("generationConfig", {}) for request in requests]
    assert "responseMimeType" not in configs[0]
    assert configs[1]["responseMimeType"] == "application/json"
    assert "responseJsonSchema" not in configs[1]
    assert "greeting" in configs[2]["responseJsonSchema"]["properties"]
    assert configs[3]["responseJsonSchema"] == configs[4]["responseJsonSchema"]
    assert "systemInstruction" not in requests[3]
    assert "systemInstruction" in requests[4]
    app_prompt = json.loads(requests[4]["contents"][0]["parts"][0]["text"])
    assert app_prompt["sources"][0]["passages"][0]["ref"] == "solution"
    captured = capsys.readouterr()
    assert "[E application settings] OK" in captured.out
    assert "[D-old previous schema] HTTP 400 INVALID_ARGUMENT" in captured.err
    assert "Schema state space exceeded" in captured.err
    assert "generationConfig.responseJsonSchema" in captured.err
    assert secret not in captured.out + captured.err
    assert unrelated_token not in captured.out + captured.err
