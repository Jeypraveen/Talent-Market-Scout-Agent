"""Good-to-have second pause: APPROVE_PLAN defaults off (clear request still
goes straight through with no extra pause); when on, the graph pauses after
plan_search for the user to approve/edit the search plan before fetching.
"""
from __future__ import annotations

import uuid

from langgraph.types import Command

from src import config as config_module
from src.graph import build_graph
from src.schemas import BriefWording, ClarifyingQuestions, InsightWording, PostingExtractionBatch
from tests.conftest import ScriptedStructuredLLM, make_extraction, queue_simple_fetch


def _thread_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_approve_plan_off_by_default_no_extra_pause(monkeypatch, many_postings):
    monkeypatch.delenv("APPROVE_PLAN", raising=False)
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="s", insights=[InsightWording(key="demand_volume", text="t")],
        recommended_job_title="x", recommended_salary_band="n/a",
        recommended_top_skills=[], hiring_outlook_reason="r",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert "__interrupt__" not in result
    assert "brief" in result


def test_approve_plan_on_pauses_and_resumes_with_edits(monkeypatch, many_postings):
    monkeypatch.setenv("APPROVE_PLAN", "true")
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="s", insights=[InsightWording(key="demand_volume", text="t")],
        recommended_job_title="x", recommended_salary_band="n/a",
        recommended_top_skills=[], hiring_outlook_reason="r",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    cfg = _thread_config()
    first = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=cfg,
    )
    assert "__interrupt__" in first
    plan = first["__interrupt__"][0].value["search_plan"]
    assert plan["title_variants"] == ["Data Analyst"]

    resumed = app.invoke(Command(resume={"title_variants": ["Data Analyst", "Analytics Associate"]}), config=cfg)
    assert "__interrupt__" not in resumed
    assert resumed["search_plan"]["title_variants"] == ["Data Analyst", "Analytics Associate"]
    assert resumed["plan_approved"] is True


def test_approve_plan_on_with_no_edits_approves_as_is(monkeypatch, many_postings):
    monkeypatch.setenv("APPROVE_PLAN", "true")
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="s", insights=[InsightWording(key="demand_volume", text="t")],
        recommended_job_title="x", recommended_salary_band="n/a",
        recommended_top_skills=[], hiring_outlook_reason="r",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    cfg = _thread_config()
    first = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=cfg,
    )
    assert "__interrupt__" in first

    # NOTE: neither Command(resume=None) (UnboundLocalError inside
    # langgraph 0.6.11 itself) nor Command(resume={}) (silently misrouted
    # as an empty "resume-map" rather than a single value — see
    # review_plan's docstring) actually resolves the pending interrupt.
    # "Approve as-is" must resume with a plain truthy, non-dict value.
    resumed = app.invoke(Command(resume=True), config=cfg)
    assert "__interrupt__" not in resumed
    assert resumed["search_plan"]["title_variants"] == ["Data Analyst"]
