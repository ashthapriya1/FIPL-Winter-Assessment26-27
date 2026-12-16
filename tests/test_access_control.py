import json
import subprocess
import sys
from copy import deepcopy

import pytest

from solution.access_control import ViewError, build_ticket_view, can_view_technical_solution
from solution.config import PROJECT_ROOT
from solution.public_content import PUBLIC_ACTIONS
from solution.schemas import validate_prediction

FIX = "PRIVATE_FIX_SENTINEL"
QUOTE = "PRIVATE_QUOTE_SENTINEL"
DEBUG = "PRIVATE_DEBUG_SENTINEL"
NESTED = "PRIVATE_NESTED_SENTINEL"
REFERENCE = "T-77777"
SAFE_ACTION = PUBLIC_ACTIONS["contact_finance_controller"][0]


@pytest.fixture
def technical():
    path = PROJECT_ROOT / "examples" / "prediction.example.json"
    prediction = json.loads(path.read_text(encoding="utf-8"))
    prediction["solution"].update(summary=FIX, steps=[FIX, SAFE_ACTION], retrieval={"text": NESTED})
    prediction["solvable_by_ai"].update(reason=FIX, details={"message": NESTED})
    prediction["clarity"].update(is_clear=False, missing_information=[NESTED], suggested_rewrite=FIX)
    prediction["technical_solution"].update(
        root_cause_hypothesis=FIX, fix_steps=[FIX], affected_components=["private component"],
        unrelated_record={"text": NESTED},
    )
    prediction["citations"] = [
        {"id": REFERENCE, "source_type": "ticket", "quote": QUOTE, "source": {"text": NESTED}},
    ]
    prediction["similar_ticket_ids"] = [REFERENCE]
    prediction["debug"] = {"grounding": {"items": [{"id": REFERENCE, "raw": DEBUG}]}}
    prediction["retrieval_metadata"] = {"text": NESTED}
    prediction["assigned_to"] = "dev_17"
    prediction["role"] = "developer"
    validate_prediction(prediction)
    return prediction


def assert_no_internal_data(view):
    serialized = json.dumps(view)
    for sentinel in (FIX, QUOTE, DEBUG, NESTED, REFERENCE):
        assert sentinel not in serialized
    for key in ("technical_solution", "citations", "similar_ticket_ids", "debug", "retrieval_metadata", "telemetry"):
        assert key not in view


@pytest.mark.parametrize("role", ["client", "support", "functional"])
def test_non_developer_cannot_see_technical_content(technical, role):
    view = build_ticket_view(technical, role=role)
    assert_no_internal_data(view)
    assert view["visibility"] == "technical_restricted"
    assert view["requires_technical_team"]
    assert view["solution"]["steps"] == []
    expected = (
        "This issue has been escalated to the technical team." if role == "client"
        else "The technical team is reviewing this inventory issue."
    )
    assert view["solution"]["summary"] == expected


def test_assigned_developer_sees_only_the_authorized_fix_and_safe_view(technical):
    before = deepcopy(technical)
    view = build_ticket_view(technical, role="developer", user="dev_17", assigned_to="dev_17")
    assert view["technical_solution"] == {
        "root_cause_hypothesis": FIX, "fix_steps": [FIX], "affected_components": ["private component"],
    }
    assert view["solution"]["steps"] == [SAFE_ACTION]
    public = {key: value for key, value in view.items() if key != "technical_solution"}
    assert_no_internal_data(public)
    assert all(value not in json.dumps(view) for value in (QUOTE, DEBUG, NESTED, REFERENCE))
    view["technical_solution"]["fix_steps"].append("change from caller")
    view["technical_solution"]["affected_components"].clear()
    view["solution"]["steps"].clear()
    assert technical == before


@pytest.mark.parametrize(("user", "assigned_to"), [
    ("dev_18", "dev_17"), (None, "dev_17"), ("dev_17", None), (None, None),
    ("", ""), ("   ", "\t"), ("dev_17 ", "dev_17"), ("DEV_17", "dev_17"),
])
def test_developer_without_an_exact_nonempty_match_has_staff_view(technical, user, assigned_to):
    assert not can_view_technical_solution("developer", user, assigned_to)
    view = build_ticket_view(technical, role="developer", user=user, assigned_to=assigned_to)
    assert_no_internal_data(view)
    assert view == build_ticket_view(technical, role="support")


def test_invalid_role_and_identity_options_deny_access(technical):
    assert not can_view_technical_solution("admin", "dev_17", "dev_17")
    with pytest.raises(ViewError, match="unsupported viewer role"):
        build_ticket_view(technical, role="admin", user="dev_17", assigned_to="dev_17")
    with pytest.raises(ViewError, match="require the developer role"):
        build_ticket_view(technical, role="client", user="dev_17", assigned_to="dev_17")


def test_direct_functional_view_keeps_approved_steps_and_rebuilds_clarity(technical):
    technical.update(visibility="direct", requires_technical_team=False, technical_solution=None)
    technical["clarity"]["missing_information"] = ["affected document number", NESTED]
    view = build_ticket_view(technical, role="client")
    assert_no_internal_data(view)
    assert view["visibility"] == "direct"
    assert view["solution"]["steps"] == [SAFE_ACTION]
    assert view["clarity"]["missing_information"] == ["affected document number"]
    assert "[affected document number]" in view["clarity"]["suggested_rewrite"]
    assert view["solvable_by_ai"] == {"value": True}


def test_manual_view_has_no_solution(technical):
    technical.update(visibility="manual", requires_technical_team=False, technical_solution=None, solution=None)
    technical["solvable_by_ai"]["value"] = False
    view = build_ticket_view(technical, role="developer", user="dev_17", assigned_to="dev_17")
    assert_no_internal_data(view)
    assert view["visibility"] == "manual"
    assert view["solution"] is None
    assert view["solvable_by_ai"] == {"value": False}


@pytest.mark.parametrize(("visibility", "flag"), [("direct", False), ("direct", True), ("technical_restricted", False)])
def test_conflicting_restriction_markers_fail_closed(technical, visibility, flag):
    technical.update(visibility=visibility, requires_technical_team=flag)
    view = build_ticket_view(technical, role="developer", user="dev_17", assigned_to="dev_17")
    assert_no_internal_data(view)
    assert view["visibility"] == "technical_restricted"
    assert view["solution"]["steps"] == []


def _run_view(path, role="client", *options, ticket_id="T-90001"):
    return subprocess.run(
        [sys.executable, "-m", "solution", "view", "--predictions", str(path),
         "--ticket-id", ticket_id, "--role", role, *options],
        capture_output=True, text=True, check=False,
    )


@pytest.mark.parametrize(("role", "options", "authorized"), [
    ("client", [], False),
    ("support", [], False),
    ("functional", [], False),
    ("developer", [], False),
    ("developer", ["--user", "dev_17"], False),
    ("developer", ["--user", "dev_18", "--assigned-to", "dev_17"], False),
    ("developer", ["--user", "dev_17", "--assigned-to", "dev_17"], True),
])
def test_view_cli_for_all_roles(tmp_path, technical, role, options, authorized):
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps(technical) + "\n", encoding="utf-8")
    original = path.read_bytes()
    completed = _run_view(path, role, *options)
    assert completed.returncode == 0
    assert completed.stderr == ""
    view = json.loads(completed.stdout)
    if authorized:
        assert view["technical_solution"]["fix_steps"] == [FIX]
        assert_no_internal_data({key: value for key, value in view.items() if key != "technical_solution"})
    else:
        assert_no_internal_data(view)
    assert path.read_bytes() == original


def test_view_cli_missing_prediction_file(tmp_path):
    completed = _run_view(tmp_path / "missing.jsonl")
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "prediction file not found" in completed.stderr


def test_view_cli_missing_ticket_and_invalid_options(tmp_path, technical):
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps(technical) + "\n", encoding="utf-8")
    missing = _run_view(path, ticket_id="T-99999")
    assert missing.returncode == 1
    assert missing.stdout == ""
    assert "ticket not found" in missing.stderr
    invalid = _run_view(path, "admin")
    assert invalid.returncode == 2
    assert invalid.stdout == ""
    assert "invalid choice" in invalid.stderr


@pytest.mark.parametrize(("bad_line", "message"), [
    (b'{"private": "PRIVATE_FIX_SENTINEL"', "malformed JSON"),
    (b'{"private": "PRIVATE_FIX_SENTINEL"}', "invalid prediction schema"),
    (b'{"id": "PRIVATE_FIX_SENTINEL", "id": "same property"}', "duplicate JSON property"),
    (b"\xff", "expected UTF-8"),
    (b"", "malformed JSON"),
])
def test_view_cli_rejects_bad_records_after_the_requested_ticket(tmp_path, technical, bad_line, message):
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(json.dumps(technical).encode("utf-8") + b"\n" + bad_line + b"\n")
    completed = _run_view(path, "developer", "--user", "dev_17", "--assigned-to", "dev_17")
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert f"line 2: {message}" in completed.stderr
    assert FIX not in completed.stderr


@pytest.mark.parametrize("duplicate_id", ["T-90001", "T-90002"])
def test_view_cli_rejects_duplicate_ticket_ids_even_after_match(tmp_path, technical, duplicate_id):
    path = tmp_path / "predictions.jsonl"
    second = {**technical, "ticket_id": duplicate_id}
    path.write_text("\n".join(map(json.dumps, (technical, second, second))) + "\n", encoding="utf-8")
    completed = _run_view(path, "developer", "--user", "dev_17", "--assigned-to", "dev_17")
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "duplicate ticket ID" in completed.stderr
    assert FIX not in completed.stderr
