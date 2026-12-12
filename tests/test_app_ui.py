"""Streamlit UI smoke tests via streamlit.testing.v1.AppTest — runs app.py
headlessly in-process, LLM/Adzuna mocked exactly like the graph tests.
Checks the form -> (clarify pause ->) brief flow renders without raising,
not pixel-level styling (covered manually per docs/DEMO_SCRIPT.md).
"""
from __future__ import annotations

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

from src import config as config_module
from src.schemas import BriefWording, ClarifyingQuestions, InsightWording, PostingExtractionBatch
from tests.conftest import ScriptedStructuredLLM, make_extraction, queue_simple_fetch


def test_ui_clear_request_renders_brief(monkeypatch, many_postings):
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Healthy demand.", insights=[InsightWording(key="demand_volume", text="Many postings.")],
        recommended_job_title="Data Analyst", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    at = AppTest.from_file("app.py")
    at.run(timeout=15)
    assert not at.exception

    inputs = at.text_input
    inputs[0].input("Data Analyst")  # role
    inputs[1].input("Bangalore")  # location
    at.button[0].click().run(timeout=15)
    assert not at.exception

    assert any("Market brief" in t.value for t in at.title)
    body_text = [m.value for m in at.markdown] + [t.value for t in at.text]
    assert any("Healthy demand" in v for v in body_text)


def test_ui_ambiguous_request_shows_clarifying_form(monkeypatch, many_postings):
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(
        is_clear=False, questions=["Which city in Texas?"],
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    at = AppTest.from_file("app.py")
    at.run(timeout=15)
    inputs = at.text_input
    inputs[0].input("Engineer")
    inputs[1].input("Texas")
    at.button[0].click().run(timeout=15)
    assert not at.exception

    assert any("Clarifying questions" in t.value for t in at.title)
    assert any("Which city in Texas?" in str(ti.label) for ti in at.text_input)
