"""Validate records against the JSON Schemas supplied with the assignment."""

import json
import re
from functools import cache

from jsonschema import Draft202012Validator

from .config import SCHEMA_DIR


@cache
def _validator(name: str) -> Draft202012Validator:
    path = SCHEMA_DIR / f"{name}.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(
        schema, format_checker=Draft202012Validator.FORMAT_CHECKER
    )


def validate_ticket_input(record: object) -> None:
    """Raise jsonschema.ValidationError if an incoming ticket is invalid."""
    _validator("ticket_input").validate(record)


def is_ticket_id(value: object) -> bool:
    """Check the incoming ticket ID format without accepting trailing text."""
    pattern = _validator("ticket_input").schema["properties"]["ticket_id"]["pattern"]
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def validate_prediction(record: object) -> None:
    """Raise jsonschema.ValidationError if a prediction is invalid."""
    _validator("prediction").validate(record)


def prediction_modules() -> tuple[str, ...]:
    """Read the allowed module names from the assignment's prediction schema."""
    classification = _validator("prediction").schema["properties"]["classification"]
    return tuple(classification["properties"]["module"]["enum"])


def validate_metrics(record: object) -> None:
    """Raise jsonschema.ValidationError if submission metrics are invalid."""
    _validator("metrics").validate(record)


def validate_historical_ticket_input(record: dict) -> None:
    """Check the incoming ticket fields of a historical record."""
    validator = _validator("ticket_input")
    input_fields = validator.schema["properties"]
    ticket_input = {key: value for key, value in record.items() if key in input_fields}
    validator.validate(ticket_input)
