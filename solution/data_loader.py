"""Read local knowledge files and evaluation inputs."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path

from jsonschema import ValidationError

from .config import HISTORICAL_TICKETS_PATH, MODULE_NOTES_DIR, PRACTICE_TICKETS_PATH
from .schemas import validate_historical_ticket_input, validate_ticket_input


class DataLoadError(ValueError):
    """A data file could not be read or contained an invalid record."""


def _reject_json_constant(value: str) -> None:
    # The standard decoder otherwise accepts NaN and Infinity.
    raise ValueError(f"{value} is not a valid JSON value")


def _parse_json(text: str, location: str) -> object:
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except ValueError as error:
        raise DataLoadError(f"{location}: invalid JSON ({error})") from error


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise DataLoadError(f"{path}: expected UTF-8 text ({error})") from error
    except OSError as error:
        raise DataLoadError(f"{path}: could not read file ({error})") from error


def _load_json_list(path: Path) -> list:
    records = _parse_json(_read_text(path), str(path))
    if not isinstance(records, list):
        raise DataLoadError(f"{path}: expected a JSON array")
    return records


def _invalid_ticket(location: str, error: ValidationError) -> DataLoadError:
    return DataLoadError(
        f"{location}: invalid ticket input at {error.json_path} ({error.validator})"
    )


def load_historical_tickets(path: str | Path = HISTORICAL_TICKETS_PATH) -> list[dict]:
    """Load past tickets and keep their resolution fields intact."""
    tickets = _load_json_list(Path(path))
    for number, ticket in enumerate(tickets, start=1):
        location = f"{path}, record {number}"
        if not isinstance(ticket, dict):
            raise DataLoadError(f"{location}: expected a historical ticket object")
        try:
            validate_historical_ticket_input(ticket)
        except ValidationError as error:
            raise _invalid_ticket(location, error) from error
    return tickets


def load_module_notes(directory: str | Path = MODULE_NOTES_DIR) -> dict[str, str]:
    """Return note text keyed by its documented citation ID."""
    directory = Path(directory)
    try:
        paths = sorted(
            path for path in directory.iterdir() if path.is_file() and path.suffix == ".txt"
        )
    except OSError as error:
        raise DataLoadError(f"{directory}: could not list module notes ({error})") from error
    return {f"MOD-{path.stem.upper()}": _read_text(path) for path in paths}


def _parse_ticket_line(raw_line: bytes, location: str) -> dict:
    try:
        line = raw_line.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DataLoadError(f"{location}: expected UTF-8 text ({error})") from error
    ticket = _parse_json(line, location)
    try:
        validate_ticket_input(ticket)
    except ValidationError as error:
        raise _invalid_ticket(location, error) from error
    return ticket


def iter_ticket_inputs(
    path: str | Path, *, on_error: Callable[[DataLoadError], None] | None = None
) -> Iterator[dict]:
    """Yield valid tickets. With an error callback, report bad lines and continue."""
    path = Path(path)
    try:
        # Decode each line so encoding errors can also report an exact line number.
        with path.open("rb") as source:
            for number, raw_line in enumerate(source, start=1):
                location = f"{path}, line {number}"
                try:
                    ticket = _parse_ticket_line(raw_line, location)
                except DataLoadError as error:
                    if on_error is None:
                        raise
                    on_error(error)
                else:
                    yield ticket
    except OSError as error:
        raise DataLoadError(f"{path}: could not read file ({error})") from error


def load_practice_records(path: str | Path = PRACTICE_TICKETS_PATH) -> list[dict]:
    """Load practice inputs with their gold labels for evaluation."""
    records = _load_json_list(Path(path))
    for number, record in enumerate(records, start=1):
        location = f"{path}, record {number}"
        if not isinstance(record, dict) or "input" not in record:
            raise DataLoadError(f"{location}: expected a practice record with an 'input'")
        if not isinstance(record.get("gold"), dict):
            raise DataLoadError(f"{location}: expected a 'gold' object")
        try:
            validate_ticket_input(record["input"])
        except ValidationError as error:
            raise _invalid_ticket(f"{location}, input", error) from error
    return records
