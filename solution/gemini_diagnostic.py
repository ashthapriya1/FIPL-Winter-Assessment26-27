"""Probe Gemini with built-in synthetic text only. Run as a Python module."""

import argparse
import asyncio
import json
import re
import sys
from copy import deepcopy
from hashlib import sha256
from time import perf_counter
from urllib.parse import quote, quote_plus

from jsonschema import ValidationError
from jsonschema.validators import Draft202012Validator

from .analysis_response import AnalysisResponseError, parse_analysis, schema_diagnostic
from .gemini_errors import provider_failure
from .llm_service import (
    GEMINI_API_VERSION, MIN_REQUEST_TIMEOUT_SECONDS, TICKET_BUDGET_SECONDS, GeminiSettings,
    _GeminiTransport, application_generation_config, effective_request_timeout, response_finish_reason,
)
from .prompts import SYSTEM_INSTRUCTIONS, analysis_schema, build_prompt, gemini_analysis_schema
from .retriever import Evidence

HELLO_SCHEMA = {
    "type": "object",
    "properties": {"greeting": {"type": "string"}},
    "required": ["greeting"],
}


def _redact(value: str, api_key: str) -> str:
    variants = {api_key, quote(api_key, safe=""), quote_plus(api_key)} - {""}
    for key in sorted(variants, key=len, reverse=True):
        value = value.replace(key, "[REDACTED]")
    value = re.sub(r"AIza[\w-]{20,}", "[REDACTED]", value)
    value = re.sub(
        r"""(?i)\b(api[_ -]?key|x-goog-api-key|authorization|access_token|key)\s*["']?\s*[:=]\s*["']?(?:(?:bearer|basic)\s+)?[^\s"'&,;}]+""",
        r"\1=[REDACTED]",
        value,
    )
    value = re.sub(r"(?i)\bBearer\s+[^\s\"'&,;}]+", "Bearer [REDACTED]", value)
    return " ".join("".join(char if char.isprintable() else " " for char in value).split())[:1800]


def _provider_details(error: Exception, api_key: str) -> list[str]:
    """Select useful provider text from synthetic calls. Never dump the response."""
    details = []
    message = getattr(error, "message", None)
    if isinstance(message, str):
        details.append(_redact(message, api_key))
    payload = getattr(error, "details", None)
    if isinstance(payload, dict):
        payload = payload.get("error", payload)
    entries = payload.get("details") if isinstance(payload, dict) else None
    if isinstance(entries, list):
        for item in entries:
            if not isinstance(item, dict) or item.get("@type") != "type.googleapis.com/google.rpc.BadRequest":
                continue
            violations = item.get("fieldViolations", [])
            if not isinstance(violations, list):
                continue
            for violation in violations[:5]:
                if not isinstance(violation, dict):
                    continue
                for name in ("field", "description"):
                    value = violation.get(name)
                    if isinstance(value, str):
                        details.append(f"{name}: {_redact(value, api_key)}")
    return details


def _synthetic_prompt() -> str:
    resolution = "Ask the finance controller to review the closed period."
    return build_prompt(
        {"subject": "Sample bill date", "description": "A demo bill falls in a closed period.", "module": "finance"},
        [Evidence(
            "T-98001", "ticket", 0.7, resolution,
            {"module": "finance", "resolved_by_role": "functional", "solution": resolution},
        )],
    )


async def run_single_request(settings: GeminiSettings) -> int:
    """Send one synthetic request using the production SDK client and configuration."""
    from google.genai import errors

    deadline = perf_counter() + TICKET_BUDGET_SECONDS
    prompt = _synthetic_prompt()
    schema = gemini_analysis_schema()
    transport = _GeminiTransport(settings)
    try:
        timeout = effective_request_timeout(settings, deadline)
        if timeout < MIN_REQUEST_TIMEOUT_SECONDS:
            print("api_timeout: insufficient budget to send a valid request", file=sys.stderr)
            return 1
        config = application_generation_config(SYSTEM_INSTRUCTIONS, schema, timeout)
        options = config.http_options
        action_items = schema["properties"]["evidence"]["items"]["properties"]["public_actions"]["items"]
        print(json.dumps({
            "model": _redact(settings.model, settings.api_key),
            "api_version": GEMINI_API_VERSION,
            "configured_timeout_seconds": settings.timeout_seconds,
            "effective_timeout_seconds": options.timeout / 1000,
            "sdk_timeout_ms": options.timeout,
            "sdk_attempts": options.retry_options.attempts,
            "response_mime_type": config.response_mime_type,
            "max_output_tokens": config.max_output_tokens,
            "schema_sha256": sha256(json.dumps(schema, sort_keys=True).encode("utf-8")).hexdigest(),
            "public_action_items": action_items,
        }, indent=2), flush=True)
        try:
            # Bypass only the application retry loop and error redaction wrapper.
            # The SDK request itself is exactly the normal production path.
            response = await asyncio.wait_for(transport._request_once(prompt, config), timeout=timeout)
        except errors.APIError as error:
            failure = provider_failure(error)
            print(
                f"HTTP {failure.http_status or '-'} {failure.provider_status or '-'} "
                f"category={failure.reason}", file=sys.stderr,
            )
            for detail in _provider_details(error, settings.api_key):
                print(detail, file=sys.stderr)
            return 1
        except asyncio.TimeoutError:
            print("category=api_timeout: local request deadline exceeded", file=sys.stderr)
            return 1
        except Exception as error:
            print(f"category=sdk_request_failed exception={type(error).__name__}", file=sys.stderr)
            return 1

        try:
            result = parse_analysis(response.text, response_finish_reason(response))
            Draft202012Validator(analysis_schema()).validate(result)
        except AnalysisResponseError as error:
            print(json.dumps(error.details), file=sys.stderr)
            return 1
        except ValidationError as error:
            print(json.dumps(schema_diagnostic(error)), file=sys.stderr)
            return 1
        print("category=ok: HTTP accepted and analysis passed local validation")
        return 0
    finally:
        await transport.aclose()


async def run_probe(settings: GeminiSettings, *, include_legacy: bool = False) -> int:
    from google import genai
    from google.genai import errors, types

    def http_options():
        return types.HttpOptions(
            timeout=max(1, int(settings.timeout_seconds * 1000)),
            retry_options=types.HttpRetryOptions(attempts=1),
        )

    def json_config(schema=None):
        return types.GenerateContentConfig(
            response_mime_type="application/json", response_json_schema=schema,
            http_options=http_options(),
        )

    hello_json = 'Return a JSON object containing "greeting" with the value "Hello".'
    synthetic = _synthetic_prompt()
    schema = gemini_analysis_schema()
    app_config = application_generation_config(SYSTEM_INSTRUCTIONS, schema, settings.timeout_seconds)
    stages = [
        ("A plain text", "Say hello.", types.GenerateContentConfig(http_options=http_options()), None),
        ("B JSON MIME only", hello_json, json_config(), {"type": "object"}),
        ("C minimal schema", hello_json, json_config(HELLO_SCHEMA), HELLO_SCHEMA),
        ("D application schema", synthetic, json_config(schema), schema),
        ("E application settings", synthetic, app_config, analysis_schema()),
    ]
    required_stages = len(stages)
    if include_legacy:
        legacy_schema = deepcopy(analysis_schema())
        del legacy_schema["properties"]["optional_information"]
        evidence = legacy_schema["properties"]["evidence"]["items"]
        del evidence["properties"]["support_ref"]
        evidence["properties"]["excerpt"] = {"type": "string", "minLength": 8, "maxLength": 500}
        evidence["properties"]["public_actions"]["type"] = "array"
        evidence["required"] = ["id", "source_type", "excerpt", "public_actions"]
        legacy_config = application_generation_config(
            SYSTEM_INSTRUCTIONS, legacy_schema, settings.timeout_seconds,
        )
        legacy_config.temperature = 0.1
        stages.extend([
            ("D-old previous schema", synthetic, json_config(legacy_schema), legacy_schema),
            ("E-old previous settings", synthetic, legacy_config, legacy_schema),
        ])

    failures = 0
    with genai.Client(
        api_key=settings.api_key, vertexai=False,
        http_options=types.HttpOptions(api_version=GEMINI_API_VERSION, retry_options=types.HttpRetryOptions(attempts=1)),
    ) as client:
        async with client.aio as async_client:
            for stage, (label, prompt, config, validation_schema) in enumerate(stages):
                print(f"[{label}] requesting", flush=True)
                try:
                    response = await asyncio.wait_for(
                        async_client.models.generate_content(model=settings.model, contents=prompt, config=config),
                        timeout=settings.timeout_seconds,
                    )
                except errors.APIError as error:
                    failure = provider_failure(error)
                    print(
                        f"[{label}] HTTP {failure.http_status or '-'} {failure.provider_status or '-'} "
                        f"({failure.reason})", file=sys.stderr, flush=True,
                    )
                    for detail in _provider_details(error, settings.api_key):
                        print(detail, file=sys.stderr, flush=True)
                except Exception as error:
                    print(f"[{label}] request failed ({type(error).__name__})", file=sys.stderr, flush=True)
                else:
                    try:
                        if not response.text or not response.text.strip():
                            raise ValueError("Empty response text")
                        if validation_schema is not None:
                            Draft202012Validator(validation_schema).validate(json.loads(response.text))
                    except (TypeError, ValueError, ValidationError) as error:
                        print(
                            f"[{label}] HTTP accepted; response failed validation ({type(error).__name__})",
                            file=sys.stderr, flush=True,
                        )
                    else:
                        print(f"[{label}] OK", flush=True)
                        continue
                failures += stage < required_stages
    return int(failures > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--legacy", action="store_true", help="Also probe the previous schema and settings")
    modes.add_argument("--single-request", action="store_true", help="Send only one synthetic production request")
    args = parser.parse_args()
    try:
        settings = GeminiSettings.from_environment()
    except ValueError as error:
        print(f"Gemini configuration error ({error})", file=sys.stderr)
        return 2
    if not settings.api_key:
        print("Export MODEL_API_KEY before running the synthetic probe.", file=sys.stderr)
        return 2
    try:
        if args.single_request:
            return asyncio.run(run_single_request(settings))
        return asyncio.run(run_probe(settings, include_legacy=args.legacy))
    except (ImportError, OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"Gemini diagnostic setup failed ({type(error).__name__})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
