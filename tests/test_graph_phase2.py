"""Phase-2 edge cases: zero postings, malformed/number-fabricating LLM
output falling through retry -> fallback model -> no-LLM template, batching
over 200 postings via the Send fan-out, and the tool's artifact/content
split. All still mocked — no network, no real provider.
"""
from __future__ import annotations

import uuid

from src import config as config_module
from src.analysis import build_facts
from src.graph import build_graph
from src.schemas import AnswerAssessment, BriefWording, ClarifyingQuestions, InsightWording, PostingExtractionBatch
from tests.conftest import ScriptedStructuredLLM, make_extraction, make_posting, queue_simple_fetch


def _thread_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_zero_postings_returns_honest_low_confidence_brief(monkeypatch):
    """A role/location combination with zero real postings must still
    produce a brief, not crash — and that brief's only insight-worthy
    number is 0, which the template fallback states honestly."""
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [PostingExtractionBatch(extractions=[])])
    # Let the LLM wording call fail (simulates provider outage) -> template fallback.
    llm.raise_next(BriefWording, RuntimeError("provider unavailable"))
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    # 0 relevant postings -> broadens to the retry cap (3 fetch rounds total)
    queue_simple_fetch(monkeypatch, llm, [], total_count=0, n_rounds=3)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Underwater Basket Weaver, Nowhere", "request": {"role": "Underwater Basket Weaver", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert result["postings"] == []
    assert result["brief"]["summary"]
    assert "0 relevant postings" in result["brief"]["summary"]
    assert result["brief"]["hiring_outlook"]["value"] in {"Favourable", "Competitive", "Hard to fill"}


def test_malformed_then_fabricated_number_falls_back_to_fallback_model(monkeypatch, many_postings):
    """Primary model raises once (malformed/network error), retry also
    fails validation (fabricates a number not in the facts JSON), so the
    FALLBACK_MODEL is used and its clean wording wins."""
    primary = ScriptedStructuredLLM()
    primary.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    primary.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    # attempt 1: raises. attempt 2 (retry): returns, but fabricates "99999999".
    primary.raise_next(BriefWording, ValueError("malformed json"))
    primary.queue(BriefWording, [BriefWording(
        summary="We found 99999999 postings, an invented number.",
        insights=[InsightWording(key="demand_volume", text="Text.")],
        recommended_job_title="Data Analyst", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])

    fallback = ScriptedStructuredLLM()
    fallback.queue(BriefWording, [BriefWording(
        summary="Clean summary with no fabricated numbers.",
        insights=[InsightWording(key="demand_volume", text="Clean insight text.")],
        recommended_job_title="Data Analyst", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Clean reason.",
    )])

    def fake_get_llm(*a, use_fallback=False, **k):
        return fallback if use_fallback else primary
    monkeypatch.setattr(config_module, "get_llm", fake_get_llm)
    queue_simple_fetch(monkeypatch, primary, many_postings)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert result["brief"]["summary"] == "Clean summary with no fabricated numbers."
    assert "99999999" not in str(result["brief"])


def test_full_graph_fails_over_when_primary_provider_hits_429_on_every_node(monkeypatch, many_postings):
    """If the primary LLM (e.g. Gemini) raises 429 quota errors on EVERY node
    (check_clarity, validate_answers, bind_tools fetch, batch extraction, and
    write_brief), the entire pause/resume graph must complete seamlessly on the
    fallback model (e.g. Groq) without breaking state, reducers, or routing."""
    from langgraph.types import Command

    class Dead429Primary:
        def bind_tools(self, tools):
            return self

        def with_structured_output(self, schema):
            return self

        def invoke(self, prompt):
            raise RuntimeError("429 ResourceExhausted: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    groq_fallback = ScriptedStructuredLLM()
    groq_fallback.queue(ClarifyingQuestions, [ClarifyingQuestions(
        is_clear=False, questions=["Which engineering discipline?", "Which city in Texas?"],
    )])
    groq_fallback.queue(AnswerAssessment, [AnswerAssessment(
        is_vague=False, follow_up_questions=[], assumption_if_proceeding="",
        resolved_role="Software Engineer", resolved_location="Austin, Texas",
    )])
    groq_fallback.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    groq_fallback.queue(BriefWording, [BriefWording(
        summary="Recovered full run via fallback provider.",
        insights=[InsightWording(key="demand_volume", text="35 postings analysed.")],
        recommended_job_title="Software Engineer",
        recommended_salary_band="n/a",
        recommended_top_skills=["Python", "SQL"],
        hiring_outlook_reason="Balanced demand.",
    )])
    queue_simple_fetch(monkeypatch, groq_fallback, many_postings)

    primary = Dead429Primary()
    monkeypatch.setattr(
        config_module,
        "get_llm",
        lambda *a, use_fallback=False, **k: groq_fallback if use_fallback else primary,
    )

    app = build_graph()
    cfg = _thread_config()
    paused = app.invoke({"raw_request": "Engineer, Texas", "request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    assert "__interrupt__" in paused
    resumed = app.invoke(Command(resume=["Software Engineer", "Austin, Texas"]), config=cfg)
    assert "__interrupt__" not in resumed
    assert resumed["request"]["role"] == "Software Engineer"
    assert resumed["brief"]["summary"] == "Recovered full run via fallback provider."
    assert len(resumed["postings"]) == 35


def test_no_fallback_configured_uses_template(monkeypatch, many_postings):
    """Primary fails validation twice and no FALLBACK_MODEL/key is
    configured -> no-LLM template brief, run never crashes."""
    from src.config import MissingAPIKeyError

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [
        BriefWording(summary="Fabricated 12345678 number.", insights=[InsightWording(key="demand_volume", text="x")],
                     recommended_job_title="x", recommended_salary_band="n/a", recommended_top_skills=[], hiring_outlook_reason="x"),
        BriefWording(summary="Still fabricated 87654321 number.", insights=[InsightWording(key="demand_volume", text="x")],
                     recommended_job_title="x", recommended_salary_band="n/a", recommended_top_skills=[], hiring_outlook_reason="x"),
    ])

    def fake_get_llm(*a, use_fallback=False, **k):
        if use_fallback:
            raise MissingAPIKeyError("no fallback configured")
        return llm
    monkeypatch.setattr(config_module, "get_llm", fake_get_llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert "fabricated" not in result["brief"]["summary"]
    assert "used the no-LLM template fallback" in " ".join(result["run_notes"]["assumptions"])


def test_batching_over_200_postings_fans_out_and_merges(monkeypatch):
    """Architecture rule #13: >200 postings split into batches of
    batch_size() (default 50), analysed via Send, merged back into one
    facts JSON equal to running build_facts on the un-split set."""
    postings = [make_posting(i) for i in range(230)]
    skills = {p["id"]: ["Python"] for p in postings}

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    # fetch_postings batches its own extraction call at batch_size() too (230 -> 5 chunks of 50)
    llm.queue(PostingExtractionBatch, [make_extraction(postings[i:i + 50]) for i in range(0, 230, 50)])
    llm.queue(BriefWording, [BriefWording(
        summary="Large market.", insights=[InsightWording(key="demand_volume", text="Many postings.")],
        recommended_job_title="Data Analyst", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, postings, total_count=1000)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config=_thread_config(),
    )
    assert len(result["postings"]) == 230
    assert result["merged_analysis"]["n_postings"] == 230
    expected = build_facts(postings, skills, open_jobs_count=1000)
    assert result["merged_analysis"]["median_salary"] == expected["median_salary"]
    assert result["merged_analysis"]["n_postings"] == expected["n_postings"]


def test_tool_artifact_separated_from_llm_visible_content(monkeypatch):
    """adzuna_search must return (short summary string, full artifact dict)
    — the content half is what an LLM sees back in a real tool-calling
    loop, and must never contain the raw posting list."""
    from src.tools import adzuna_search

    class FakeResponse:
        status_code = 200
        def json(self):
            return {
                "results": [{
                    "id": "123", "title": "Data Analyst", "company": {"display_name": "Acme"},
                    "location": {"display_name": "Bangalore"}, "redirect_url": "https://x",
                    "description": "desc", "created": "2024-01-01T00:00:00Z",
                    "salary_min": 800000, "salary_max": 1200000, "salary_is_predicted": "0",
                }],
                "count": 4321,
            }

    import src.tools as tools_module
    monkeypatch.setattr(tools_module.requests, "get", lambda url, params, timeout: FakeResponse())
    monkeypatch.setenv("ADZUNA_CACHE", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "test")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test")

    # Invoke via the real ToolCall shape — this is exactly how
    # nodes._tool_calling_fetch calls it in production, and it's the only
    # invocation shape that actually returns the artifact half; a plain
    # .invoke(dict) returns the content string only.
    tool_message = adzuna_search.invoke({
        "name": "adzuna_search", "type": "tool_call", "id": "call_1",
        "args": {"title": "Data Analyst", "country_code": "in", "location": "Bangalore"},
    })
    summary, artifact = tool_message.content, tool_message.artifact

    assert isinstance(summary, str)
    assert "4321" in summary  # Adzuna's total count surfaced to the LLM
    assert "results" not in summary and "description" not in summary  # no raw posting dump in LLM-visible content
    assert artifact["total_count"] == 4321
    assert artifact["postings"][0]["id"] == "123"
    assert artifact["postings"][0]["salary_is_predicted"] is False
