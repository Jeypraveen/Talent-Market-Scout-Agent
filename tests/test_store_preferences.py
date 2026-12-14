"""Stretch goal: LangGraph Store remembering currency across runs.

Verifies, with a REAL InMemoryStore (not mocked — there's nothing to mock,
it's pure in-process Python), that: a graph with no store configured is a
no-op (never crashes); a currency set on run 1 is recalled on run 2 with a
different thread_id (proving this is cross-run memory, not just checkpoint
state); and JSON persistence round-trips through a file.
"""
from __future__ import annotations

import json
import uuid

from langgraph.store.memory import InMemoryStore

from src import config as config_module
from src.config import load_persisted_store, save_persisted_store
from src.graph import build_graph
from src.schemas import BriefWording, ClarifyingQuestions, InsightWording, PostingExtractionBatch
from tests.conftest import ScriptedStructuredLLM, make_extraction, queue_simple_fetch


def _thread_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def _mock_llm_and_adzuna(monkeypatch, postings, n_runs=1):
    """n_runs: how many times the caller will app.invoke() a FRESH request
    (not a resume) in this test, so the scripted LLM has enough queued
    responses — each fresh run makes one check_clarity/extraction/wording call."""
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])] * n_runs)
    llm.queue(PostingExtractionBatch, [make_extraction(postings)] * n_runs)
    llm.queue(BriefWording, [BriefWording(
        summary="s", insights=[InsightWording(key="demand_volume", text="t")],
        recommended_job_title="x", recommended_salary_band="n/a",
        recommended_top_skills=[], hiring_outlook_reason="r",
    )] * n_runs)
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, postings, total_count=500, n_rounds=n_runs)


def test_no_store_configured_is_a_safe_no_op(monkeypatch, many_postings):
    _mock_llm_and_adzuna(monkeypatch, many_postings)
    app = build_graph()  # no store= passed
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert "brief" in result  # didn't crash


def test_currency_recalled_across_separate_runs(monkeypatch, tmp_path, many_postings):
    # remember_preferences calls save_persisted_store() unconditionally
    # whenever a currency is set; without redirecting STORE_FILE here, this
    # test would silently write a .store.json into the real repo directory
    # (found by noticing a stray file after running the suite — a real
    # test-isolation bug, not a hypothetical one).
    monkeypatch.setenv("STORE_FILE", str(tmp_path / "store.json"))
    _mock_llm_and_adzuna(monkeypatch, many_postings, n_runs=2)
    store = InMemoryStore()
    app = build_graph(store=store)

    # Run 1: user specifies INR -> remembered.
    result1 = app.invoke(
        {"raw_request": "Data Analyst, Bangalore",
         "request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}},
        config=_thread_config(),
    )
    assert result1["request"]["currency"] == "INR"

    # Run 2: DIFFERENT thread_id, no currency specified -> recalled from the store.
    result2 = app.invoke(
        {"raw_request": "Engineer, Bangalore",
         "request": {"role": "Engineer", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert result2["request"]["currency"] == "INR"
    assert any("remembered from a previous run" in a for a in result2["run_notes"]["assumptions"])


def test_explicit_currency_overrides_remembered_one(monkeypatch, tmp_path, many_postings):
    monkeypatch.setenv("STORE_FILE", str(tmp_path / "store.json"))
    _mock_llm_and_adzuna(monkeypatch, many_postings, n_runs=2)
    store = InMemoryStore()
    app = build_graph(store=store)

    app.invoke(
        {"raw_request": "Data Analyst, Bangalore",
         "request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}},
        config=_thread_config(),
    )
    result2 = app.invoke(
        {"raw_request": "Engineer, Texas",
         "request": {"role": "Engineer", "location": "Texas", "currency": "USD"}},
        config=_thread_config(),
    )
    assert result2["request"]["currency"] == "USD"  # explicit beats remembered


def test_json_persistence_round_trips(monkeypatch, tmp_path, many_postings):
    _mock_llm_and_adzuna(monkeypatch, many_postings, n_runs=2)
    store_file = str(tmp_path / "store.json")
    monkeypatch.setenv("STORE_FILE", store_file)

    store1 = InMemoryStore()
    load_persisted_store(store1)  # no file yet -> no-op, no crash
    app1 = build_graph(store=store1)
    app1.invoke(
        {"raw_request": "Data Analyst, Bangalore",
         "request": {"role": "Data Analyst", "location": "Bangalore", "currency": "GBP"}},
        config=_thread_config(),
    )

    assert json.loads(open(store_file).read())["preferences"]["default"]["currency"] == "GBP"

    # Fresh store instance (simulating a new process) loads it back.
    store2 = InMemoryStore()
    load_persisted_store(store2)
    app2 = build_graph(store=store2)
    result2 = app2.invoke(
        {"raw_request": "Engineer, Texas", "request": {"role": "Engineer", "location": "Texas"}},
        config=_thread_config(),
    )
    assert result2["request"]["currency"] == "GBP"
    assert result2["merged_analysis"]["currency"] == "GBP"


def test_explicit_gbp_on_india_request_converts_inr_salaries_to_gbp(monkeypatch, tmp_path, many_postings):
    """When a user requests GBP for an Indian city (native INR), compensation
    benchmarks and the salary band must convert to GBP using static FX rates
    and record the reference rate in run_notes.assumptions."""
    monkeypatch.setenv("STORE_FILE", str(tmp_path / "store.json"))
    _mock_llm_and_adzuna(monkeypatch, many_postings, n_runs=1)
    app = build_graph(store=InMemoryStore())

    result = app.invoke(
        {"raw_request": "Product Manager, Jaipur",
         "request": {"role": "Product Manager", "location": "Jaipur", "currency": "GBP"}},
        config=_thread_config(),
    )
    assert result["merged_analysis"]["currency"] == "GBP"
    assert result["merged_analysis"]["native_currency"] == "INR"
    assert result["merged_analysis"]["median_salary"] < 50_000  # ~INR 1,000,000 -> ~GBP 9,349
    assert result["brief"]["recommendations"]["salary_band"].startswith("GBP ")
    assert any("Converted compensation from native INR to requested GBP" in a for a in result["run_notes"]["assumptions"])


def test_invalid_currency_code_is_not_remembered_in_store(monkeypatch, tmp_path, many_postings):
    """M4: bogus currency codes like 'XYZ' must not be persisted into Store."""
    monkeypatch.setenv("STORE_FILE", str(tmp_path / "store.json"))
    _mock_llm_and_adzuna(monkeypatch, many_postings, n_runs=1)
    store = InMemoryStore()
    app = build_graph(store=store)
    app.invoke(
        {"raw_request": "Data Analyst, Bangalore",
         "request": {"role": "Data Analyst", "location": "Bangalore", "currency": "XYZ"}},
        config=_thread_config(),
    )
    assert store.get(("preferences",), "default") is None
