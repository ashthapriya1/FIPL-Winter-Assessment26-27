"""Authorize and render ticket views from internal predictions."""

import json
from pathlib import Path

from jsonschema import ValidationError

from .config import VIEWER_ROLES
from .public_content import (
    DIRECT_SUMMARY, MISSING_INFORMATION, PUBLIC_ACTIONS, TECHNICAL_SUMMARY, clarification_template,
)
from .schemas import is_ticket_id, validate_prediction

_APPROVED_STEPS = frozenset(wording for wording, _ in PUBLIC_ACTIONS.values())
_APPROVED_DETAILS = frozenset(MISSING_INFORMATION.values())


class ViewError(ValueError):
    """A safe error to report to the operator."""


def can_view_technical_solution(role: str, user: str | None, assigned_to: str | None) -> bool:
    """Decide access from trusted identity inputs and an exact assignment match."""
    return (
        role == "developer"
        and isinstance(user, str)
        and isinstance(assigned_to, str)
        and bool(user.strip())
        and bool(assigned_to.strip())
        and user == assigned_to
    )


def _validate_record(record: object, location: str = "prediction") -> None:
    try:
        validate_prediction(record)
    except (ValidationError, RecursionError):
        # Validation errors may quote confidential values from the file.
        raise ViewError(f"{location}: invalid prediction schema") from None
    if not is_ticket_id(record["ticket_id"]):
        raise ViewError(f"{location}: invalid ticket ID")


def _unique_properties(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ViewError("duplicate JSON property")
        result[key] = value
    return result


def _reject_json_constant(_: str) -> None:
    raise ValueError("invalid JSON constant")


def load_prediction(path: str | Path, ticket_id: str) -> dict:
    """Read the whole JSONL file before returning an unambiguous ticket record."""
    if not is_ticket_id(ticket_id):
        raise ViewError("invalid requested ticket ID")

    seen = set()
    requested = None
    try:
        with Path(path).open("rb") as predictions:
            for line_number, line in enumerate(predictions, start=1):
                location = f"line {line_number}"
                try:
                    record = json.loads(
                        line.decode("utf-8"), object_pairs_hook=_unique_properties,
                        parse_constant=_reject_json_constant,
                    )
                except UnicodeDecodeError:
                    raise ViewError(f"{location}: expected UTF-8 JSONL") from None
                except ViewError:
                    raise ViewError(f"{location}: duplicate JSON property") from None
                except (ValueError, RecursionError):
                    raise ViewError(f"{location}: malformed JSON") from None
                _validate_record(record, location)
                current_id = record["ticket_id"]
                if current_id in seen:
                    raise ViewError(f"{location}: duplicate ticket ID")
                seen.add(current_id)
                if current_id == ticket_id:
                    requested = record
    except FileNotFoundError:
        raise ViewError("prediction file not found") from None
    except ViewError:
        raise
    except (OSError, ValueError):
        raise ViewError("could not read prediction file") from None

    if requested is None:
        raise ViewError("ticket not found in prediction file")
    return requested


def _approved_steps(solution: dict | None) -> list[str]:
    return [step for step in solution["steps"] if step in _APPROVED_STEPS] if solution else []


def build_ticket_view(
    prediction: dict,
    *,
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict:
    """Build an independent view without passing through internal fields."""
    if role not in VIEWER_ROLES:
        raise ViewError("unsupported viewer role")
    if role != "developer" and (user is not None or assigned_to is not None):
        raise ViewError("developer identity options require the developer role")
    _validate_record(prediction)

    visibility = prediction["visibility"]
    technical = prediction["technical_solution"]
    needs_technical_team = prediction["requires_technical_team"]
    restricted = visibility == "technical_restricted" or needs_technical_team or technical is not None
    rendered_visibility = "technical_restricted" if restricted and visibility != "manual" else visibility
    view = {
        "ticket_id": prediction["ticket_id"],
        "visibility": rendered_visibility,
        "requires_technical_team": restricted,
        "solution": None,
    }

    if restricted:
        if rendered_visibility != "manual":
            summary = TECHNICAL_SUMMARY
            if role != "client" and prediction["classification"]["module"] != "other":
                module = prediction["classification"]["module"].replace("_", " ")
                summary = f"The technical team is reviewing this {module} issue."
            view["solution"] = {"summary": summary, "steps": [], "audience": "client"}
        if (
            visibility == "technical_restricted"
            and needs_technical_team
            and technical is not None
            and can_view_technical_solution(role, user, assigned_to)
        ):
            view["solution"]["steps"] = _approved_steps(prediction["solution"])
            view["technical_solution"] = {
                "root_cause_hypothesis": technical["root_cause_hypothesis"],
                "fix_steps": list(technical["fix_steps"]),
            }
            if "affected_components" in technical:
                view["technical_solution"]["affected_components"] = list(technical["affected_components"])
        return view

    clear = prediction["clarity"]["is_clear"]
    details = [
        item for item in prediction["clarity"]["missing_information"]
        if not clear and item in _APPROVED_DETAILS
    ]
    view["clarity"] = {
        "is_clear": clear,
        "missing_information": details,
        "suggested_rewrite": None if clear else clarification_template(details),
    }
    view["classification"] = {"module": prediction["classification"]["module"]}
    view["solvable_by_ai"] = {"value": prediction["solvable_by_ai"]["value"]}
    if visibility == "direct":
        steps = _approved_steps(prediction["solution"])
        summary = DIRECT_SUMMARY if steps else "A support person can review this ticket for next steps."
        view["solution"] = {"summary": summary, "steps": steps, "audience": "client"}
    return view
