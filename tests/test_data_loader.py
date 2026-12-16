import json

import pytest

from solution.data_loader import (
    DataLoadError,
    iter_ticket_inputs,
    load_historical_tickets,
    load_module_notes,
    load_practice_records,
)


def test_load_assignment_data():
    historical = load_historical_tickets()
    practice = load_practice_records()
    assert len(historical) == 60
    assert len(practice) == 20
    assert "solution" in historical[0]
    assert "reference_solution" in practice[0]["gold"]
    assert {ticket["ticket_id"] for ticket in historical}.isdisjoint(
        record["input"]["ticket_id"] for record in practice
    )
    assert set(load_module_notes()) == {
        "MOD-FINANCE", "MOD-HR_PAYROLL", "MOD-INVENTORY", "MOD-PROCUREMENT", "MOD-SALES"
    }


def test_load_module_notes_preserves_utf8_text(tmp_path):
    note = "Résumé de la paie\n"
    (tmp_path / "hr_payroll.txt").write_text(note, encoding="utf-8")
    (tmp_path / "ignore.md").write_text("Not a module note", encoding="utf-8")
    assert load_module_notes(tmp_path) == {"MOD-HR_PAYROLL": note}


def test_jsonl_reads_one_ticket_at_a_time(tmp_path):
    ticket = {
        "ticket_id": "T-1234",
        "created_at": "2026-11-01T10:00:00Z",
        "client_id": "C-001",
        "subject": "Résumé",
        "description": "Example ticket",
    }
    second_ticket = {**ticket, "ticket_id": "T-1235"}
    path = tmp_path / "input.jsonl"
    lines = [json.dumps(item, ensure_ascii=False) for item in (ticket, second_ticket)]
    path.write_bytes("\r\n".join(lines).encode("utf-8"))
    assert list(iter_ticket_inputs(path)) == [ticket, second_ticket]


@pytest.mark.parametrize(
    ("bad_line", "message"),
    [
        (b"{broken", "invalid JSON"),
        (b"", "invalid JSON"),
        (b'{"subject": NaN}', "invalid JSON"),
        (b"[]", "invalid ticket input"),
        (b"\xff", "expected UTF-8"),
    ],
)
def test_jsonl_errors_report_line_number(tmp_path, bad_line, message):
    ticket = load_practice_records()[0]["input"]
    path = tmp_path / "input.jsonl"
    path.write_bytes(json.dumps(ticket).encode("utf-8") + b"\n" + bad_line + b"\n")
    tickets = iter_ticket_inputs(path)
    assert next(tickets) == ticket
    with pytest.raises(DataLoadError, match=f"input.jsonl, line 2: {message}"):
        next(tickets)


def test_missing_file_reports_path(tmp_path):
    with pytest.raises(DataLoadError, match=r"missing.json: could not read file"):
        load_historical_tickets(tmp_path / "missing.json")


def test_historical_file_must_contain_an_array(tmp_path):
    path = tmp_path / "past.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(DataLoadError, match="expected a JSON array"):
        load_historical_tickets(path)


def test_practice_requires_gold_object(tmp_path):
    path = tmp_path / "practice.json"
    path.write_text('[{"input": {}, "gold": null}]', encoding="utf-8")
    with pytest.raises(DataLoadError, match="record 1: expected a 'gold' object"):
        load_practice_records(path)
