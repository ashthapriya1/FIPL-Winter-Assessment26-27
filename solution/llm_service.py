"""Make bounded, structured Gemini requests through the official Gen AI SDK."""

import asyncio
import logging
import os
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter

from .gemini_errors import ProviderFailure, provider_failure
from .telemetry import NO_API_CALL, UNREPORTED_USAGE, Usage

DEFAULT_MODEL = "gemini-3.1-flash-lite"
GEMINI_API_VERSION = "v1beta"
DEFAULT_TIMEOUT_SECONDS = 12.0
MIN_REQUEST_TIMEOUT_SECONDS = 10.0
TICKET_BUDGET_SECONDS = 14.5
RETRY_DELAY_SECONDS = 0.2
LOGGER = logging.getLogger(__name__)


def _number_setting(name: str, default: float | None = None) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a finite non-negative number") from None
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


@dataclass(frozen=True)
class GeminiSettings:
    model: str = DEFAULT_MODEL
    api_key: str = field(default="", repr=False)
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    input_price: float | None = None
    output_price: float | None = None

    def __post_init__(self) -> None:
        if not MIN_REQUEST_TIMEOUT_SECONDS <= self.timeout_seconds <= TICKET_BUDGET_SECONDS:
            raise ValueError(
                "MODEL_REQUEST_TIMEOUT_SECONDS must be between "
                f"{MIN_REQUEST_TIMEOUT_SECONDS:g} and {TICKET_BUDGET_SECONDS:g} seconds"
            )

    @classmethod
    def from_environment(cls) -> "GeminiSettings":
        timeout = _number_setting("MODEL_REQUEST_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
        return cls(
            api_key=os.getenv("MODEL_API_KEY", "").strip(),
            model=os.getenv("MODEL_NAME", "").strip() or DEFAULT_MODEL,
            timeout_seconds=timeout,
            input_price=_number_setting("MODEL_INPUT_USD_PER_MILLION"),
            output_price=_number_setting("MODEL_OUTPUT_USD_PER_MILLION"),
        )


class ModelFailure(Exception):
    def __init__(self, reason: str, usage: Usage):
        super().__init__(reason)
        self.reason = reason
        self.usage = usage


@dataclass(frozen=True)
class ModelReply:
    text: str | None
    usage: Usage
    finish_reason: str | None = None


_FINISH_REASONS = {
    "STOP", "FINISH_REASON_UNSPECIFIED", "MAX_TOKENS", "CONTINUATION",
    "SAFETY", "RECITATION", "LANGUAGE", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
    "MALFORMED_FUNCTION_CALL", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION",
    "IMAGE_OTHER", "NO_IMAGE", "UNEXPECTED_TOOL_CALL", "MALFORMED_RESPONSE",
}


def response_finish_reason(response: object) -> str | None:
    """Read the finish reason for the same first candidate as the SDK text property."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        feedback = getattr(response, "prompt_feedback", None)
        block_reason = getattr(feedback, "block_reason", None)
        if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
            return "PROMPT_BLOCKED"
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    reason = getattr(reason, "value", reason)
    if reason is None:
        return None
    return reason if isinstance(reason, str) and reason in _FINISH_REASONS else "UNKNOWN"


def _log_failure(failure: ProviderFailure, *, attempt: int, will_retry: bool) -> None:
    LOGGER.warning(
        "Gemini request failed category=%s exception=%s http_status=%s provider_code=%s "
        "provider_status=%s attempt=%s retry=%s message=%s",
        failure.reason, failure.exception_type, failure.http_status or "-",
        failure.provider_code or "-", failure.provider_status or "-",
        f"{attempt}/2" if attempt else "none", "yes" if will_retry else "no", failure.safe_message,
    )


def application_generation_config(instructions: str, schema: dict, timeout: float):
    """Construct the SDK configuration used by the predictor and synthetic probe."""
    from google.genai import types

    if not isfinite(timeout) or timeout < MIN_REQUEST_TIMEOUT_SECONDS:
        raise ValueError("Gemini requests require a deadline of at least 10 seconds")
    return types.GenerateContentConfig(
        system_instruction=instructions,
        response_mime_type="application/json",
        response_json_schema=deepcopy(schema),
        max_output_tokens=1536,
        http_options=types.HttpOptions(
            timeout=int(timeout * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def effective_request_timeout(settings: GeminiSettings, deadline: float) -> float:
    return min(settings.timeout_seconds, deadline - perf_counter())


class _GeminiTransport:
    def __init__(self, settings: GeminiSettings):
        import httpx
        from google import genai
        from google.genai import errors, types

        self._settings = settings
        self._errors = errors
        self._httpx = httpx
        self._client = genai.Client(
            api_key=settings.api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                api_version=GEMINI_API_VERSION, retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._async_client = self._client.aio

    async def _request_once(self, prompt: str, config):
        return await self._async_client.models.generate_content(
            model=self._settings.model, contents=prompt, config=config,
        )

    async def generate(self, prompt: str, instructions: str, schema: dict, timeout: float):
        try:
            config = application_generation_config(instructions, schema, timeout)
            return await self._request_once(prompt, config)
        except self._errors.APIError as error:
            raise provider_failure(error) from None
        except (asyncio.TimeoutError, self._httpx.TimeoutException) as error:
            raise ProviderFailure(
                "api_timeout", retryable=True, exception_type=type(error).__name__,
                safe_message="The Gemini connection or request timed out.",
            ) from None
        except (self._httpx.TransportError, OSError) as error:
            raise ProviderFailure(
                "api_connection_failed", retryable=True, exception_type=type(error).__name__,
                safe_message="The Gemini connection failed.",
            ) from None
        except (ValueError, TypeError) as error:
            raise ProviderFailure(
                "api_invalid_request", exception_type=type(error).__name__,
                safe_message="The SDK rejected the request configuration or serialization.",
            ) from None
        except RuntimeError as error:
            raise ProviderFailure(
                "api_failure", exception_type=type(error).__name__,
                safe_message="The SDK failed while preparing or sending the request.",
            ) from None

    async def aclose(self) -> None:
        try:
            await self._async_client.aclose()
        finally:
            self._client.close()


class GeminiService:
    """Keep one client per batch and retry a transient failure at most once."""

    def __init__(self, settings: GeminiSettings, *, transport=None):
        self.settings = settings
        self._transport = transport

    async def analyze(
        self, prompt: str, instructions: str, schema: dict, *, deadline: float
    ) -> ModelReply:
        if not self.settings.api_key:
            raise ModelFailure("missing_api_key", NO_API_CALL)
        # Skip SDK setup when there is already too little ticket budget to send a request.
        if self._transport is None and deadline - perf_counter() >= MIN_REQUEST_TIMEOUT_SECONDS:
            try:
                self._transport = _GeminiTransport(self.settings)
            except (ImportError, OSError, TypeError, ValueError, RuntimeError) as error:
                failure = ProviderFailure(
                    "api_client_unavailable", exception_type=type(error).__name__,
                    safe_message="The Gemini SDK client could not be initialized.",
                )
                _log_failure(failure, attempt=0, will_retry=False)
                raise ModelFailure(failure.reason, NO_API_CALL) from None

        for attempt in (1, 2):
            timeout = effective_request_timeout(self.settings, deadline)
            if timeout < MIN_REQUEST_TIMEOUT_SECONDS:
                usage = NO_API_CALL if attempt == 1 else UNREPORTED_USAGE
                failure = ProviderFailure(
                    "api_timeout", exception_type="-",
                    safe_message="The remaining ticket budget cannot fit Gemini's minimum request deadline.",
                )
                _log_failure(failure, attempt=0, will_retry=False)
                raise ModelFailure(failure.reason, usage)
            try:
                response = await asyncio.wait_for(
                    self._transport.generate(prompt, instructions, schema, timeout),
                    timeout=timeout,
                )
            except asyncio.TimeoutError as error:
                failure = ProviderFailure(
                    "api_timeout", retryable=True, exception_type=type(error).__name__,
                    safe_message="The Gemini request exceeded the local time limit.",
                )
            except ProviderFailure as error:
                failure = error
            else:
                usage = Usage.from_gemini(
                    getattr(response, "usage_metadata", None), retried=attempt > 1
                )
                finish_reason = response_finish_reason(response)
                try:
                    return ModelReply(response.text, usage, finish_reason)
                except (AttributeError, ValueError) as error:
                    failure = ProviderFailure(
                        "invalid_model_response", exception_type=type(error).__name__,
                        safe_message="The SDK response did not contain readable text.",
                    )
                    _log_failure(failure, attempt=attempt, will_retry=False)
                    return ModelReply(None, usage, finish_reason)

            delay = max(RETRY_DELAY_SECONDS, failure.retry_after)
            will_retry = (
                attempt == 1 and failure.retryable
                and deadline - perf_counter() >= delay + MIN_REQUEST_TIMEOUT_SECONDS
            )
            _log_failure(failure, attempt=attempt, will_retry=will_retry)
            if not will_retry:
                raise ModelFailure(failure.reason, UNREPORTED_USAGE) from None
            await asyncio.sleep(delay)

    async def aclose(self) -> None:
        if self._transport is not None:
            await self._transport.aclose()
