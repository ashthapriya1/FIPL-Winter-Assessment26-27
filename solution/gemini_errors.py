"""Classify Gemini failures without exposing provider payloads."""

import re

AUTH_CODES = {
    "API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_SERVICE_BLOCKED",
    "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED",
    "SERVICE_DISABLED", "FREE_TIER_VERIFICATION_REQUIRED",
}
QUOTA_CODES = {"QUOTA_EXCEEDED", "BILLING_DISABLED", "BILLING_NOT_ENABLED"}
MODEL_CODES = {"MODEL_NOT_FOUND", "MODEL_NOT_SUPPORTED"}
OTHER_CODES = {"RATE_LIMIT_EXCEEDED"}
PROVIDER_CODES = AUTH_CODES | QUOTA_CODES | MODEL_CODES | OTHER_CODES
RPC_STATUS = {
    "UNAUTHENTICATED", "PERMISSION_DENIED", "NOT_FOUND", "INVALID_ARGUMENT",
    "FAILED_PRECONDITION", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED",
    "INTERNAL", "UNAVAILABLE", "CANCELLED", "ABORTED", "UNKNOWN",
    "ALREADY_EXISTS", "OUT_OF_RANGE", "UNIMPLEMENTED", "DATA_LOSS",
}


class ProviderFailure(Exception):
    """Only retain fields that can safely be written to diagnostics."""

    def __init__(
        self,
        reason: str,
        *,
        retryable: bool = False,
        exception_type: str = "ProviderFailure",
        http_status: int | None = None,
        provider_code: str | None = None,
        provider_status: str | None = None,
        safe_message: str = "The Gemini request failed.",
        retry_after: float = 0.0,
    ):
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable
        self.exception_type = exception_type
        self.http_status = http_status
        self.provider_code = provider_code
        self.provider_status = provider_status
        self.safe_message = safe_message
        self.retry_after = retry_after


def provider_failure(error: Exception) -> ProviderFailure:
    """Read structured facts from a google-genai APIError."""
    response = getattr(error, "response", None)
    http_status = getattr(response, "status_code", None) or getattr(error, "code", None)
    if type(http_status) is not int or not 100 <= http_status <= 599:
        http_status = None
    status = getattr(error, "status", None)
    status = status if isinstance(status, str) and status in RPC_STATUS else None

    payload = getattr(error, "details", None)
    if isinstance(payload, dict):
        payload = payload.get("error", payload)
    details = payload.get("details", []) if isinstance(payload, dict) else []
    code = None
    headers = getattr(response, "headers", None) or {}
    retry_after = _seconds(headers.get("Retry-After", ""))
    if not isinstance(details, list):
        details = []
    for detail in details:
        if not isinstance(detail, dict):
            continue
        if detail.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo":
            reason = detail.get("reason")
            if isinstance(reason, str) and reason in PROVIDER_CODES:
                code = reason
        elif detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
            delay = detail.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                retry_after = max(retry_after, _seconds(delay[:-1]))

    message = getattr(error, "message", None)
    message = message[:2000].casefold() if isinstance(message, str) else ""
    reason, safe_message, retryable = _classify(http_status, status, code, message)
    return ProviderFailure(
        reason, retryable=retryable and http_status != 400, exception_type=type(error).__name__,
        http_status=http_status, provider_code=code or status, provider_status=status,
        safe_message=safe_message, retry_after=retry_after,
    )


def _seconds(value: object) -> float:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,9})?", value):
        return float(value)
    return 0.0


def _classify(
    http: int | None, status: str | None, code: str | None, message: str
) -> tuple[str, str, bool]:
    if code in AUTH_CODES or "api key not valid" in message or "api key expired" in message:
        return "api_authentication", "Gemini rejected the API key or project access.", False
    if (
        code in QUOTA_CODES or http == 402
        or (http == 429 and re.search(r"\blimit\s*:\s*0(?:\.0+)?\b(?!\.\d)", message))
    ):
        return "api_quota_exhausted", "Gemini reported a quota or billing limit.", False
    if http in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
        return "api_authentication", "Gemini refused authentication or permission for this request.", False
    if (
        code in MODEL_CODES or http == 404 or status == "NOT_FOUND"
        or (http == 400 and "is not supported for generatecontent" in message)
    ):
        return "api_model_not_found", "Gemini could not find the selected model or use it with generateContent.", False
    if http == 429 or status == "RESOURCE_EXHAUSTED":
        return "api_rate_limited", "Gemini reported a rate or quota limit.", True
    if http in (408, 504) or status == "DEADLINE_EXCEEDED":
        return "api_timeout", "The Gemini request timed out.", True
    if http in (500, 502, 503) or status in ("INTERNAL", "UNAVAILABLE"):
        return "api_temporary_service", "Gemini reported a temporary service error.", True
    if http in (400, 422) or status in ("INVALID_ARGUMENT", "FAILED_PRECONDITION"):
        if any(item in message for item in (
            "response_json_schema", "responsejsonschema", "response schema", "structured output", "state space",
        )):
            return "api_invalid_request", "Gemini rejected the structured output schema.", False
        return "api_invalid_request", "Gemini rejected the request parameters or a precondition.", False
    return "api_failure", "Gemini rejected the request for an unclassified reason.", False
