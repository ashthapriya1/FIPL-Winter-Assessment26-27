"""Print synthetic input tickets as JSONL for a local prediction smoke test."""

import json
from collections.abc import Iterator

from .schemas import validate_ticket_input


def synthetic_tickets() -> Iterator[dict]:
    examples = [
        (
            "finance", "Supplier bill won't post",
            "The bill date is in the closed September period and posting returns FIN-AP-217. "
            "Who should review the posting period before we try again?",
        ),
        (
            "sales", "Stock valuation job stalled",
            "The inventory valuation run has been stuck for five hours and shows INV-VAL-900. "
            "The previous valuation repair is already installed, and another stock posting job is still running.",
        ),
        (None, "Page is not working", "Please help. I can't finish the task."),
        ("sales", "Training request", "Can someone run a training session on the sales workflow?"),
    ]
    for number, (module, subject, description) in enumerate(examples, start=91001):
        ticket = {
            "ticket_id": f"T-{number}",
            "created_at": "2026-12-01T10:00:00Z",
            "client_id": "C-SYNTHETIC",
            "subject": subject,
            "description": description,
            "module": module,
        }
        validate_ticket_input(ticket)
        yield ticket


def main() -> None:
    for ticket in synthetic_tickets():
        print(json.dumps(ticket, ensure_ascii=True))


if __name__ == "__main__":
    main()
