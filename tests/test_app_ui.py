"""Streamlit UI smoke tests via streamlit.testing.v1.AppTest — runs app.py
headlessly in-process, LLM/Adzuna mocked exactly like the graph tests.
Checks the form -> (clarify pause ->) brief flow renders without raising,
not pixel-level styling (covered manually in the browser).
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


@pytest.mark.parametrize(
    "exc, expected_snippet",
    [
        (config_module.MissingAPIKeyError("Missing GEMINI_API_KEY"), "credentials were not found"),
        (config_module.MissingAPIKeyError("Missing LLM_MODEL"), "LLM_MODEL"),
        (RuntimeError("403 PERMISSION_DENIED: Consumer project has been suspended"), "invalid, expired, or belongs to a suspended project"),
        (RuntimeError("401 API_KEY_INVALID: API key expired"), "invalid, expired, or belongs to a suspended project"),
        (RuntimeError("429 ResourceExhausted: Quota exceeded for metric"), "quota or rate-limit"),
        (RuntimeError("404 models/gemini-2.5-flash is not found"), "LLM_MODEL could not be found"),
        (ConnectionError("HTTPSConnectionPool: Max retries exceeded (Connection timed out)"), "network or timeout"),
    ],
)
def test_ui_friendly_error_messages_and_reset_button(monkeypatch, exc, expected_snippet):
    """Every key, model, quota, and network failure must render a short
    friendly message with a 'Start a new request' button and never a traceback."""
    def _raise(*a, **k):
        raise exc

    monkeypatch.setattr(config_module, "get_llm", _raise)

    at = AppTest.from_file("app.py")
    at.run(timeout=15)
    assert not at.exception

    at.text_input[0].input("Data Analyst")
    at.text_input[1].input("Bangalore")
    at.button[0].click().run(timeout=15)

    assert not at.exception  # never an unhandled traceback
    assert at.error, "Expected a friendly st.error banner"
    assert expected_snippet.lower() in at.error[0].value.lower()
    assert "traceback" not in at.error[0].value.lower()

    # Clicking 'Start a new request' returns cleanly to the Hiring request form.
    reset_btns = [b for b in at.button if "Start a new request" in b.label]
    assert reset_btns, "Expected a 'Start a new request' recovery button"
    reset_btns[0].click().run(timeout=15)
    assert not at.exception
    assert any("Hiring request" in t.value for t in at.title)


def test_ui_no_secrets_warning_locally_and_cloud_secrets_still_work(monkeypatch):
    """Running locally without .streamlit/secrets.toml must not render a
    'No secrets found' banner, while populated st.secrets (Community Cloud)
    must still be read when os.environ lacks the variable."""
    import streamlit as st

    at = AppTest.from_file("app.py")
    at.run(timeout=15)
    assert not at.exception
    assert not any("no secrets found" in e.value.lower() for e in at.error)

    monkeypatch.delenv("CUSTOM_CLOUD_ONLY_KEY", raising=False)
    monkeypatch.setattr(st.runtime, "exists", lambda: True)
    monkeypatch.setattr(st.secrets, "load_if_toml_exists", lambda: True)
    monkeypatch.setattr(st.secrets, "get", lambda k, d=None: "from-cloud-secrets" if k == "CUSTOM_CLOUD_ONLY_KEY" else d)
    assert config_module._get_setting("CUSTOM_CLOUD_ONLY_KEY") == "from-cloud-secrets"


def test_ui_missing_adzuna_credentials_shows_api_key_missing_banner(monkeypatch):
    """M4: missing ADZUNA_APP_ID / ADZUNA_APP_KEY inside _tool_calling_fetch
    must surface as MissingAPIKeyError ('API key missing'), not a generic error."""
    from langchain_core.messages import AIMessage

    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue_tool_responses([
        AIMessage(content="", tool_calls=[{"name": "adzuna_search", "args": {"title": "Data Analyst"}, "id": "c1", "type": "tool_call"}]),
    ])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    at = AppTest.from_file("app.py")
    at.run(timeout=15)
    at.text_input[0].input("Data Analyst")
    at.text_input[1].input("Bangalore")
    at.button[0].click().run(timeout=15)

    assert not at.exception
    assert at.error
    assert "credentials were not found" in at.error[0].value.lower()
