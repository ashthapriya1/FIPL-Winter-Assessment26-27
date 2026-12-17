"""Turn the two assignment knowledge sources into search documents."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .data_loader import DataLoadError, load_historical_tickets, load_module_notes


@dataclass(frozen=True)
class Source:
    id: str
    source_type: str
    text: str
    metadata: dict


def load_knowledge_base(
    tickets_path: str | Path, notes_dir: str | Path
) -> tuple[list[Source], str]:
    """Return ordered sources and a fingerprint of their input data."""
    tickets = sorted(load_historical_tickets(tickets_path), key=lambda row: row["ticket_id"])
    notes = load_module_notes(notes_dir)
    sources = [_ticket_source(ticket, tickets_path) for ticket in tickets]
    sources.extend(
        Source(
            id=source_id,
            source_type="module_note",
            text=text,
            metadata={
                "module": source_id.removeprefix("MOD-").lower(),
                "error_codes": (),
                "config_keys": (),
            },
        )
        for source_id, text in sorted(notes.items())
    )
    if not sources:
        raise DataLoadError("The knowledge base contains no tickets or module notes")
    if len({source.id for source in sources}) != len(sources):
        raise DataLoadError(f"{tickets_path}: duplicate knowledge source IDs")

    # Record order and JSON formatting do not affect the index.
    snapshot = json.dumps([tickets, notes], sort_keys=True, ensure_ascii=True)
    return sources, hashlib.sha256(snapshot.encode("utf-8")).hexdigest()


def _ticket_source(ticket: dict, path: str | Path) -> Source:
    location = f"{path}, ticket {ticket['ticket_id']}"
    if "input" in ticket or "gold" in ticket:
        raise DataLoadError(f"{location}: expected a resolved historical ticket")

    metadata = {
        "module": ticket.get("module"),
        "subject": ticket["subject"],
        "description": ticket["description"],
    }
    for field in ("root_cause", "solution", "resolved_by_role"):
        value = ticket.get(field)
        if not isinstance(value, str):
            raise DataLoadError(f"{location}: expected historical field '{field}' as text")
        metadata[field] = value
    for field in ("error_codes", "config_keys", "resolution_steps"):
        values = ticket.get(field)
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise DataLoadError(f"{location}: expected historical field '{field}' as a list of strings")
        metadata[field] = tuple(values)
    metadata["time_to_resolve_hours"] = ticket.get("time_to_resolve_hours")

    sections = [
        ticket["subject"],
        ticket["description"],
        ticket.get("attachments_text"),
        " ".join(metadata["error_codes"]),
        " ".join(metadata["config_keys"]),
        metadata["root_cause"],
        metadata["solution"],
        "\n".join(metadata["resolution_steps"]),
    ]
    return Source(
        id=ticket["ticket_id"],
        source_type="ticket",
        text="\n".join(section for section in sections if section),
        metadata=metadata,
    )
