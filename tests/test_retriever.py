import json

import numpy as np
import pytest

from solution import __main__ as cli
from solution import retriever as retrieval
from solution.config import HISTORICAL_TICKETS_PATH, PRACTICE_TICKETS_PATH
from solution.data_loader import DataLoadError, load_historical_tickets, load_practice_records
from solution.retriever import HybridRetriever, tokenize


class FakeModel:
    """Small, deliberately unnormalized vectors with a semantic-only match."""

    def __init__(self):
        self.calls = []

    def encode(self, texts, *, convert_to_numpy, show_progress_bar):
        assert convert_to_numpy and not show_progress_bar
        self.calls.append(list(texts))
        return [
            [3, 0] if "petty cash" in text.lower() or text == "reimbursement" else [0, 2]
            for text in texts
        ]


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(retrieval, "_load_embedding_model", lambda *_: fake)
    return fake


@pytest.fixture
def index(tmp_path, model):
    return HybridRetriever(index_path=tmp_path / "retrieval.npz")


def test_indexes_all_historical_tickets_and_module_notes(index):
    # The fake vectors make every source a semantic match for one of these two queries.
    results = index.search("reimbursement", top_k=100) + index.search("finance", top_k=100)
    sources = {result.id: result for result in results}
    expected_tickets = {record["ticket_id"] for record in load_historical_tickets()}
    assert {key for key, value in sources.items() if value.source_type == "ticket"} == expected_tickets
    assert {key for key, value in sources.items() if value.source_type == "module_note"} == {
        "MOD-FINANCE", "MOD-HR_PAYROLL", "MOD-INVENTORY", "MOD-PROCUREMENT", "MOD-SALES"
    }
    assert index.mode == "hybrid"
    assert index.source_count == 65
    assert sources["MOD-FINANCE"].metadata["module"] == "finance"
    assert "petty cash" in sources["MOD-FINANCE"].text
    history = sources["T-10001"].metadata
    assert history["root_cause"]
    assert history["solution"]
    assert history["resolution_steps"]
    assert history["resolved_by_role"] == "functional"


def test_identifier_tokenization_and_exact_error_code_beats_wrong_portal_hint(index):
    assert tokenize("FIN-AP-217, finance.ap.REOPEN_FLAG=true") == [
        "fin-ap-217", "finance.ap.reopen_flag", "true"
    ]
    result = index.search("Fault [fin-ap-217].", portal_module="sales", top_k=1)[0]
    assert result.id == "T-10001"
    assert result.metadata["error_codes"] == ("FIN-AP-217",)


def test_exact_configuration_key_has_configurable_boost(tmp_path, model):
    # The original dataset has no populated config_keys entries.
    ticket = load_historical_tickets()[0]
    ticket["config_keys"] = ["finance.ap.REOPEN_FLAG"]
    history = tmp_path / "history.json"
    history.write_text(json.dumps([ticket]), encoding="utf-8")
    cache = tmp_path / "retrieval.npz"
    boosted = HybridRetriever(history, index_path=cache)
    unboosted = HybridRetriever(history, index_path=cache, exact_match_boost=0)
    query = "finance.ap.reopen_flag=false"
    result = boosted.search(query, top_k=1)[0]
    assert result.id == ticket["ticket_id"]
    assert result.metadata["config_keys"] == ("finance.ap.REOPEN_FLAG",)
    # Undo score scaling to isolate the actual contribution of the boost.
    base = unboosted.search(query, top_k=1)[0].relevance * (1 + retrieval.MODULE_HINT_BOOST)
    raw = result.relevance * (1 + 2 * boosted.exact_match_boost + retrieval.MODULE_HINT_BOOST)
    assert raw - base == pytest.approx(boosted.exact_match_boost)


def test_rank_fusion_top_k_score_bounds_and_semantic_only_match(index):
    full = index.search("finance", top_k=8)
    assert len(full) == 8
    assert index.search("finance", top_k=2) == full[:2]
    scores = [result.relevance for result in full]
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= score <= 1 for score in scores)

    semantic = index.search("reimbursement", top_k=65)
    assert "MOD-FINANCE" in {result.id for result in semantic}
    assert all("reimbursement" not in result.text.lower() for result in semantic)
    assert index.search(" ,  ") == []
    with pytest.raises(ValueError, match="top_k"):
        index.search("finance", top_k=0)


def test_fusion_favors_source_ranked_by_both_methods(tmp_path, model):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "finance.txt").write_text("petty cash reimbursement", encoding="utf-8")
    (notes / "sales.txt").write_text("reimbursement reimbursement reimbursement", encoding="utf-8")
    (notes / "inventory.txt").write_text("petty cash", encoding="utf-8")
    history = tmp_path / "history.json"
    history.write_text("[]", encoding="utf-8")
    index = HybridRetriever(history, notes_dir=notes, index_path=tmp_path / "index.npz")
    results = index.search("reimbursement")
    assert results[0].id == "MOD-FINANCE"
    assert {result.id for result in results[1:]} == {"MOD-SALES", "MOD-INVENTORY"}


def test_repeatable_index_reuses_normalized_vectors(tmp_path, model):
    path = tmp_path / "retrieval.npz"
    first = HybridRetriever(index_path=path)
    first_contents = path.read_bytes()
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_allclose(np.linalg.norm(archive["vectors"], axis=1), 1)
    second = HybridRetriever(index_path=path)
    assert (first.index_status, second.index_status) == ("built", "reused")
    assert path.read_bytes() == first_contents
    assert len(model.calls) == 1
    assert first.search("FIN-AP-217") == second.search("FIN-AP-217")
    assert [len(batch) for batch in model.calls] == [65, 1, 1]


@pytest.mark.parametrize("change", ["history", "note", "revision", "model"])
def test_rebuilds_stale_index(tmp_path, model, change):
    path = tmp_path / "retrieval.npz"
    history = tmp_path / "history.json"
    history.write_bytes(HISTORICAL_TICKETS_PATH.read_bytes())
    notes = tmp_path / "notes"
    notes.mkdir()
    note = notes / "finance.txt"
    note.write_text("Initial module note.", encoding="utf-8")
    HybridRetriever(history, notes_dir=notes, index_path=path)
    options = {}
    if change == "history":
        rows = load_historical_tickets(history)
        rows[0]["solution"] += " Additional detail."
        history.write_text(json.dumps(rows), encoding="utf-8")
    elif change == "note":
        note.write_text("Updated module note.", encoding="utf-8")
    elif change == "revision":
        options["model_revision"] = "different-revision"
    else:
        options["model_name"] = "different-model"
    rebuilt = HybridRetriever(history, notes_dir=notes, index_path=path, **options)
    assert rebuilt.index_status == "rebuilt"
    assert len(model.calls) == 2


def test_rebuilds_damaged_cache(tmp_path, model):
    path = tmp_path / "retrieval.npz"
    path.write_bytes(b"damaged cache")
    index = HybridRetriever(index_path=path)
    assert index.index_status == "rebuilt"
    assert HybridRetriever(index_path=path).index_status == "reused"
    assert len(model.calls) == 1


def test_keyword_fallback_is_reported_and_recovers_when_model_returns(tmp_path, monkeypatch, caplog):
    def unavailable(*_):
        raise OSError("model unavailable in test")

    monkeypatch.setattr(retrieval, "_load_embedding_model", unavailable)
    cache = tmp_path / "retrieval.npz"
    index = HybridRetriever(index_path=cache)
    assert index.mode == "keyword-only"
    assert index.degraded_reason == "OSError"
    assert "Degraded retrieval mode: keyword-only" in caplog.text
    assert index.search("FIN-AP-217", top_k=1)[0].id == "T-10001"
    assert index.search("unmatchabletermzz") == []
    assert HybridRetriever(index_path=cache).index_status == "reused"

    monkeypatch.setattr(retrieval, "_load_embedding_model", lambda *_: FakeModel())
    restored = HybridRetriever(index_path=cache)
    assert (restored.mode, restored.index_status) == ("hybrid", "rebuilt")


def test_query_embedding_failure_keeps_working_cache(index, model, monkeypatch, caplog):
    def failed_encode(*args, **kwargs):
        raise RuntimeError("embedding failed")

    monkeypatch.setattr(model, "encode", failed_encode)
    cache_before = index.index_path.read_bytes()
    assert index.search("FIN-AP-217", top_k=1)[0].id == "T-10001"
    assert index.mode == "keyword-only"
    assert "keyword-only (RuntimeError)" in caplog.text
    assert "embedding failed" not in caplog.text
    assert index.index_path.read_bytes() == cache_before


def test_practice_records_never_enter_index(index, tmp_path, model):
    practice = load_practice_records()
    practice_ids = {record["input"]["ticket_id"] for record in practice}
    combined = " ".join(text for text in model.calls[0])
    assert all(practice_id not in combined for practice_id in practice_ids)
    assert all(record["gold"]["reference_solution"] not in combined for record in practice)

    cache = tmp_path / "practice.npz"
    with pytest.raises(DataLoadError):
        HybridRetriever(PRACTICE_TICKETS_PATH, index_path=cache)
    assert not cache.exists()


def test_index_cli_builds_and_reuses_cache(tmp_path, model, monkeypatch, capsys):
    path = tmp_path / "retrieval.npz"
    monkeypatch.setattr(cli, "RETRIEVAL_INDEX_PATH", path)
    argv = ["index", "--tickets", str(HISTORICAL_TICKETS_PATH)]
    assert cli.main(argv) == 0
    assert "Index built with 65 sources (hybrid)" in capsys.readouterr().out
    assert cli.main(argv) == 0
    assert "Index reused with 65 sources (hybrid)" in capsys.readouterr().out
    assert path.is_file()
