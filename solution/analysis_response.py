"""Parse Gemini analysis and report validation facts without model text."""

import json
import re
from collections.abc import Mapping

from jsonschema import ValidationError

from .prompts import MISSING_INFORMATION, PUBLIC_ACTIONS, analysis_schema

_FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\Z", re.IGNORECASE | re.DOTALL)
_BLOCKED = {
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
    "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "PROMPT_BLOCKED",
}
_TRUNCATED = {"MAX_TOKENS", "CONTINUATION"}
_FINISHED = {None, "STOP", "FINISH_REASON_UNSPECIFIED"}


class AnalysisResponseError(ValueError):
    def __init__(self, category: str, constraint: str, actual_type: str, *, cause: str | None = None):
        super().__init__(category)
        self.details = {
            "category": category, "path": "$", "constraint": constraint,
            "expected_type": "object", "actual_type": actual_type,
            "exception": cause or type(self).__name__,
        }


def _format_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _canonical(value: object, choices: Mapping[str, str]) -> object:
    if not isinstance(value, str):
        return value
    aliases = {_format_key(label): key for key, label in choices.items()}
    aliases.update({_format_key(key): key for key in choices})
    return aliases.get(_format_key(value), value)


def _choice_list(record: dict, field: str, choices: Mapping[str, str]) -> None:
    values = record.get(field)
    if isinstance(values, list):
        record[field] = [_canonical(value, choices) for value in values]


def _normalize(analysis: object) -> object:
    if not isinstance(analysis, dict):
        return analysis
    properties = analysis_schema()["properties"]
    for field in ("request_kind", "module"):
        if field in analysis:
            analysis[field] = _canonical(analysis[field], {key: key for key in properties[field]["enum"]})
    if analysis.get("optional_information") is None:
        analysis.pop("optional_information", None)
    for field in ("missing_information", "optional_information"):
        _choice_list(analysis, field, MISSING_INFORMATION)

    if isinstance(analysis.get("evidence"), list):
        for item in analysis["evidence"]:
            if not isinstance(item, dict):
                continue
            for field in ("excerpt", "support_ref", "public_actions"):
                if item.get(field) is None:
                    item.pop(field, None)
            if "source_type" in item:
                item["source_type"] = _canonical(item["source_type"], {
                    "ticket": "ticket", "module_note": "module_note",
                })
            _choice_list(item, "public_actions", {key: value[0] for key, value in PUBLIC_ACTIONS.items()})
    return analysis


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise AnalysisResponseError("malformed_json", "unique_property_names", "string")
        result[key] = value
    return result


def _reject_constant(_: str) -> None:
    raise AnalysisResponseError("malformed_json", "finite_json_number", "string")


def parse_analysis(text: str | None, finish_reason: str | None) -> object:
    """Reject incomplete candidates and normalize only unambiguous JSON formatting."""
    actual_type = _json_type(text)
    if finish_reason in _TRUNCATED:
        raise AnalysisResponseError("truncated_output", "complete_generation", actual_type)
    if finish_reason in _BLOCKED:
        raise AnalysisResponseError("blocked_output", "complete_generation", actual_type)
    if finish_reason == "MALFORMED_RESPONSE":
        raise AnalysisResponseError("malformed_output", "complete_generation", actual_type)
    if finish_reason not in _FINISHED:
        raise AnalysisResponseError("incomplete_output", "complete_generation", actual_type)
    if not isinstance(text, str) or not text.strip():
        raise AnalysisResponseError("empty_output", "nonempty_response", actual_type)

    text = text.strip()
    fenced = _FENCE.fullmatch(text)
    if fenced is not None:
        text = fenced[1]
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except AnalysisResponseError:
        raise
    except (RecursionError, ValueError) as error:
        raise AnalysisResponseError(
            "malformed_json", "json_syntax", actual_type, cause=type(error).__name__,
        ) from None
    return _normalize(parsed)


def _json_type(value: object) -> str:
    return {
        type(None): "null", bool: "boolean", int: "integer", float: "number",
        str: "string", list: "array", dict: "object",
    }.get(type(value), "unknown")


def schema_diagnostic(error: ValidationError) -> dict:
    """Use trusted schema names for paths and never render the invalid instance."""
    schema = analysis_schema()
    path = "$"
    for part in error.absolute_path:
        if isinstance(part, int):
            path += f"[{part}]"
            schema = schema.get("items", {})
        else:
            fields = schema.get("properties", {})
            path += f".{part}" if part in fields else ".<unknown>"
            schema = fields.get(part, {})
    expected = schema.get("type", "unknown")
    actual = _json_type(error.instance)
    if error.validator == "required":
        for field in schema.get("required", ()):
            if field not in error.instance:
                path += f".{field}"
                expected = schema["properties"][field]["type"]
                actual = "missing"
                break
    elif error.validator == "additionalProperties":
        path += ".<unknown>"
    return {
        "category": "schema_violation", "path": path, "constraint": error.validator,
        "expected_type": "|".join(expected) if isinstance(expected, list) else expected,
        "actual_type": actual, "exception": type(error).__name__,
    }
