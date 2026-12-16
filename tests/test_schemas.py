import json

import pytest
from jsonschema import ValidationError

from solution.config import PROJECT_ROOT
from solution.schemas import validate_metrics, validate_prediction, validate_ticket_input


@pytest.fixture
def ticket():
    return {
        "ticket_id": "T-1234",
        "created_at": "2026-11-01T10:00:00Z",
        "client_id": "C-001",
        "subject": "Example subject",
        "description": "Example description",
    }


def test_ticket_input_accepts_optional_fields_and_unverified_portal_module(ticket):
    validate_ticket_input(ticket)
    validate_ticket_input({**ticket, "module": "portal typo", "attachments_text": None})


@pytest.mark.parametrize(
    ("field", "value", "rule"),
    [
        ("ticket_id", "bad", "pattern"),
        ("created_at", "2026-02-30T10:00:00Z", "format"),
        ("priority", "P0", "enum"),
        ("unexpected", "extra", "additionalProperties"),
    ],
)
def test_ticket_input_rejects_schema_violations(ticket, field, value, rule):
    with pytest.raises(ValidationError) as error:
        validate_ticket_input({**ticket, field: value})
    assert error.value.validator == rule


def test_prediction_schema_uses_assignment_example():
    path = PROJECT_ROOT / "examples" / "prediction.example.json"
    prediction = json.loads(path.read_text(encoding="utf-8"))
    validate_prediction(prediction)
    with pytest.raises(ValidationError):
        validate_prediction({**prediction, "visibility": "public"})


def test_metrics_schema_uses_assignment_example():
    path = PROJECT_ROOT / "submission_templates" / "metrics.example.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    validate_metrics(metrics)
    with pytest.raises(ValidationError):
        validate_metrics({**metrics, "n_tickets": 0})
