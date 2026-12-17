"""Measure per-ticket processing and report the Gemini usage we can observe."""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

UNKNOWN = -1


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None
    output_tokens: int | None
    incomplete_attempts: bool = False

    @classmethod
    def from_gemini(cls, metadata: object, *, retried: bool = False) -> "Usage":
        input_tokens = _count(getattr(metadata, "prompt_token_count", None))
        output_tokens = _count(getattr(metadata, "candidates_token_count", None))
        thoughts = _count(getattr(metadata, "thoughts_token_count", None))
        if output_tokens is not None:
            output_tokens += thoughts or 0
        return cls(input_tokens, output_tokens, retried)


NO_API_CALL = Usage(0, 0)
UNREPORTED_USAGE = Usage(None, None, incomplete_attempts=True)


def make_telemetry(
    started: float,
    model: str,
    usage: Usage,
    input_price: float | None,
    output_price: float | None,
) -> tuple[dict, str]:
    """Return schema-ready telemetry and a status for incomplete measurements."""
    cost = UNKNOWN
    if usage.input_tokens is None or usage.output_tokens is None or usage.incomplete_attempts:
        status = "incomplete"
    elif usage is NO_API_CALL:
        cost, status = 0.0, "no_api_call"
    elif input_price is None or output_price is None:
        status = "pricing_missing"
    else:
        cost = usage.input_tokens * (input_price / 1_000_000)
        cost += usage.output_tokens * (output_price / 1_000_000)
        status = "estimated" if isfinite(cost) else "pricing_invalid"
        if status == "pricing_invalid":
            cost = UNKNOWN
    return {
        "latency_ms": round((perf_counter() - started) * 1000, 3),
        "input_tokens": UNKNOWN if usage.input_tokens is None else usage.input_tokens,
        "output_tokens": UNKNOWN if usage.output_tokens is None else usage.output_tokens,
        "cost_usd": cost,
        "model": model,
    }, status
