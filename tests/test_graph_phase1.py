"""Pause/resume and both routing decisions, end to end through the real
graph. All LLM and Adzuna calls are mocked — no network, no real provider.
"""
from __future__ import annotations

import uuid

from langgraph.types import Command

from src import config as config_module
from src.graph import build_graph
from src.schemas import AnswerAssessment, ClarifyingQuestions
from tests.conftest import ScriptedStructuredLLM, make_extraction, make_posting, queue_simple_fetch


def _thread_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_goes_straight_through(monkeypatch, many_postings):
    """Request is clear -> no pause -> enough relevant postings on first
    fetch -> straight through to a finished brief."""
    from src.schemas import BriefWording, InsightWording, PostingExtractionBatch

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Healthy demand for Data Analysts in Bangalore.",
        insights=[InsightWording(key="demand_volume", text="Many relevant postings found."),
                  InsightWording(key="compensation", text="Pay is broadly disclosed."),
                  InsightWording(key="skills", text="Python and SQL dominate.")],
        recommended_job_title="Data Analyst",
        recommended_salary_band="800000 - 1200000",
        recommended_top_skills=["Python", "SQL"],
        hiring_outlook_reason="Plenty of relevant postings relative to employer concentration.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert "__interrupt__" not in result
    assert len(result["postings"]) == 35
    assert result["run_notes"]["open_jobs_count"] == 500
    assert result["brief"]["summary"]
    assert result["brief"]["hiring_outlook"]["value"] in {"Favourable", "Competitive", "Hard to fill"}


def test_ambiguous_request_pauses_and_resumes(monkeypatch, many_postings):
    """Request is ambiguous -> graph pauses with interrupt() -> same thread_id
    resume with Command(resume=...) continues from clarify, not from the top."""
    from src.schemas import BriefWording, InsightWording, PostingExtractionBatch

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(
        is_clear=False,
        questions=["Software, civil, or mechanical engineer?", "Which city in Texas, or the whole state?"],
    )])
    llm.queue(AnswerAssessment, [AnswerAssessment(is_vague=False, follow_up_questions=[], assumption_if_proceeding="")])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Summary.", insights=[InsightWording(key="demand_volume", text="Text.")],
        recommended_job_title="Engineer", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    cfg = _thread_config()
    first = app.invoke(
        {"raw_request": "Engineer, Texas", "request": {"role": "Engineer", "location": "Texas"}},
        config=cfg,
    )
    assert "__interrupt__" in first
    interrupt_payload = first["__interrupt__"][0].value
    assert len(interrupt_payload["questions"]) == 2

    resumed = app.invoke(Command(resume=["Software engineer", "Austin, Texas"]), config=cfg)
    assert "__interrupt__" not in resumed
    assert resumed["run_notes"]["answers_given"] == ["Software engineer", "Austin, Texas"]
    assert len(resumed["postings"]) == 35


def test_vague_answer_reasked_once_then_proceeds_with_assumption(monkeypatch, many_postings):
    """Vague answer on round 1 -> re-ask -> still vague on round 2 (max) ->
    proceed anyway with a stated assumption recorded in run_notes."""
    from src.schemas import BriefWording, InsightWording, PostingExtractionBatch

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=False, questions=["Which city?"])])
    llm.queue(AnswerAssessment, [
        AnswerAssessment(is_vague=True, follow_up_questions=["Can you be more specific about the city?"], assumption_if_proceeding=""),
        AnswerAssessment(is_vague=True, follow_up_questions=[], assumption_if_proceeding="Assumed 'somewhere' means the whole state."),
    ])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Summary.", insights=[InsightWording(key="demand_volume", text="Text.")],
        recommended_job_title="Engineer", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    cfg = _thread_config()
    first = app.invoke({"raw_request": "Engineer, somewhere", "request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    assert "__interrupt__" in first

    second = app.invoke(Command(resume=["somewhere"]), config=cfg)
    assert "__interrupt__" in second  # re-asked, round 2

    third = app.invoke(Command(resume=["still somewhere"]), config=cfg)
    assert "__interrupt__" not in third
    assert third["run_notes"]["clarify_rounds_used"] == 2
    assert "Assumed" in third["run_notes"]["assumptions"][0]


def test_too_few_postings_broadens_then_proceeds(monkeypatch, few_postings):
    """Fewer than the threshold on every fetch -> broadens up to MAX_RETRIES
    (2) -> then continues anyway with retries_used recorded, never loops forever."""
    from src.schemas import BriefWording, InsightWording, PostingExtractionBatch

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    # fetch_postings runs 3 times (initial + 2 broaden retries) -> 3 extraction calls
    llm.queue(PostingExtractionBatch, [make_extraction(few_postings)] * 3)
    llm.queue(BriefWording, [BriefWording(
        summary="Summary.", insights=[InsightWording(key="demand_volume", text="Text.")],
        recommended_job_title="Niche Role", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, few_postings, total_count=5, n_rounds=3)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Niche Role, Tinytown", "request": {"role": "Niche Role", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert result["run_notes"]["retries_used"] == 2
    assert result["run_notes"]["broadened"] is True
    assert "brief" in result
    # dedupe: same 5 postings fetched 3 times (initial + 2 retries) still = 5
    assert len(result["postings"]) == 5


def test_enough_postings_skips_broaden(monkeypatch, many_postings):
    from src.schemas import BriefWording, InsightWording, PostingExtractionBatch

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Summary.", insights=[InsightWording(key="demand_volume", text="Text.")],
        recommended_job_title="Data Analyst", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert result["run_notes"]["retries_used"] == 0
    assert result["run_notes"]["broadened"] is False


def test_unsupported_location_does_not_crash(monkeypatch):
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    from src.schemas import BriefWording, InsightWording
    llm.queue(BriefWording, [BriefWording(
        summary="No data.", insights=[],
        recommended_job_title="Analyst", recommended_salary_band="n/a",
        recommended_top_skills=[], hiring_outlook_reason="No postings found.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Analyst, Atlantis", "request": {"role": "Analyst", "location": "Atlantis"}},
        config=_thread_config(),
    )
    assert result["postings"] == []
    assert any("not in our supported" in a for a in result["run_notes"]["assumptions"])
    assert "brief" in result  # zero postings must still produce an honest brief, not a crash


def test_clarifying_answers_update_request_plan_and_brief_title(monkeypatch, many_postings):
    """Regression test: clarifying answers ('Software engineer', 'Austin, Texas')
    must propagate into state['request'], search_plan, and brief recommendations,
    not leave the search running on vague 'Engineer' / 'Texas'."""
    from src.schemas import BriefWording, InsightWording, PostingExtraction, PostingExtractionBatch

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(
        is_clear=False, questions=["Which engineering discipline?", "Which city in Texas?"],
    )])
    llm.queue(AnswerAssessment, [AnswerAssessment(
        is_vague=False, follow_up_questions=[], assumption_if_proceeding="",
        resolved_role="Software engineer", resolved_location="Austin, Texas",
    )])
    # Omit 2 postings from the extraction batch to also verify unclassified
    # postings are counted in run_notes rather than silently dropped.
    partial_batch = PostingExtractionBatch(extractions=[
        PostingExtraction(posting_id=p["id"], is_relevant=True, skills=["Python", "SQL"])
        for p in many_postings[:-2]
    ])
    llm.queue(PostingExtractionBatch, [partial_batch])
    llm.queue(BriefWording, [BriefWording(
        summary="Active market in Austin.",
        insights=[InsightWording(key="demand_volume", text="33 postings analysed.")],
        recommended_job_title="ignored by code",
        recommended_salary_band="ignored by code",
        recommended_top_skills=["Python"],
        hiring_outlook_reason="Balanced demand.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    cfg = _thread_config()
    first = app.invoke({"raw_request": "Engineer, Texas", "request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    assert "__interrupt__" in first

    resumed = app.invoke(Command(resume=["Software engineer", "Austin, Texas"]), config=cfg)
    assert resumed["request"]["role"] == "Software engineer"
    assert resumed["request"]["location"] == "Austin, Texas"
    assert resumed["search_plan"]["location_query"] == "Austin, Texas"
    assert "Software engineer" in resumed["search_plan"]["title_variants"]
    assert resumed["brief"]["recommendations"]["job_title"] == "Software Engineer"
    assert "USD " in resumed["brief"]["recommendations"]["salary_band"]
    assert any("2 fetched postings were not classified" in a for a in resumed["run_notes"]["assumptions"])
    # Every insight now carries non-empty real evidence IDs and URLs.
    for ins in resumed["brief"]["insights"]:
        assert ins["evidence_ids"] and len(ins["evidence_ids"]) <= 5
        assert len(ins["evidence_ids"]) == len(ins["evidence_urls"])


def test_compound_ampersand_or_slash_role_expands_to_clean_search_variants():
    """A compound clarified title like 'Management & IT Strategy Consultant' or
    'UI/UX Designer' must split into clean 2-3 word job-board variants rather
    than sending an ampersand query that matches 0 postings on Adzuna."""
    from src.nodes import plan_search

    out = plan_search({
        "request": {
            "role": "Management & IT Strategy Consultant",
            "location": "Toronto, Ontario, Canada",
            "seniority": None,
        }
    })
    plan = out["search_plan"]
    assert plan["country_code"] == "ca"
    assert plan["location_query"] == "Toronto, Ontario"
    assert plan["title_variants"] == ["Management Consultant", "IT Strategy Consultant"]

    slash_out = plan_search({"request": {"role": "UI/UX Designer", "location": "London", "seniority": None}})
    assert slash_out["search_plan"]["title_variants"] == ["UI Designer", "UX Designer"]
