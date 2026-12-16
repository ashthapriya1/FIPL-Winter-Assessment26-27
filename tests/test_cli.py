import subprocess
import sys
from pathlib import Path

import pytest

from solution.__main__ import main, parse_args


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["index", "--tickets", "data/tickets/past_tickets.json"],
            {"tickets": Path("data/tickets/past_tickets.json")},
        ),
        (
            ["predict", "--input", "my_tickets.jsonl", "--output", "predictions.jsonl"],
            {"input": Path("my_tickets.jsonl"), "output": Path("predictions.jsonl")},
        ),
        (
            ["evaluate", "--gold", "data/tickets/practice_tickets.json", "--out", "submission/metrics.json"],
            {"gold": Path("data/tickets/practice_tickets.json"), "out": Path("submission/metrics.json")},
        ),
        (
            ["view", "--predictions", "predictions.jsonl", "--ticket-id", "T-90001", "--role", "client"],
            {"predictions": Path("predictions.jsonl"), "ticket_id": "T-90001", "role": "client",
             "user": None, "assigned_to": None},
        ),
        (
            ["view", "--predictions", "predictions.jsonl", "--ticket-id", "T-90001",
             "--role", "developer", "--user", "dev_17", "--assigned-to", "dev_17"],
            {"predictions": Path("predictions.jsonl"), "ticket_id": "T-90001", "role": "developer",
             "user": "dev_17", "assigned_to": "dev_17"},
        ),
    ],
)
def test_documented_commands_parse_and_report_stub_status(argv, expected, capsys):
    command = argv[0]
    assert vars(parse_args(argv)) == {"command": command, **expected}
    assert main(argv) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"{command}: not implemented in Milestone 1.\n"


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["index"],
        ["predict", "--input", "tickets.jsonl"],
        ["evaluate", "--gold", "practice.json"],
        ["view", "--predictions", "predictions.jsonl", "--ticket-id", "T-90001", "--role", "admin"],
        ["view", "--predictions", "predictions.jsonl", "--ticket-id", "T-90001",
         "--role", "client", "--user", "dev_17"],
    ],
)
def test_invalid_cli_arguments(argv):
    with pytest.raises(SystemExit) as error:
        parse_args(argv)
    assert error.value.code == 2


def test_module_entry_point_does_not_write_predictions(tmp_path):
    output = tmp_path / "predictions.jsonl"
    result = subprocess.run(
        [sys.executable, "-m", "solution", "predict", "--input", "tickets.jsonl",
         "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "not implemented in Milestone 1" in result.stderr
    assert not output.exists()
