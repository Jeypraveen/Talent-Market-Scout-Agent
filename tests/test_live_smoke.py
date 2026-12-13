"""Opt-in live smoke tests (`pytest -m live`).

Skipped during normal offline `pytest` runs so the default test suite needs no
API keys, network access, or Adzuna quota.
"""
from __future__ import annotations

import pytest
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel

from src.config import get_adzuna_credentials, map_location_to_country
from src.nodes import _invoke_with_fallback
from src.tools import ADZUNA_BASE, _normalise_posting, _request_with_backoff


class _TinyCheck(BaseModel):
    answer: int


@tool
def _dummy_add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@pytest.mark.live
def test_live_llm():
    """Zero-Adzuna live check of the configured LLM (including automatic
    failover to Groq when primary Gemini hits free-tier quota): plain invoke,
    Pydantic structured output, and bind_tools tool calling."""
    load_dotenv()

    plain = _invoke_with_fallback(lambda m: m.invoke("Reply with the single word OK."))
    assert plain.content

    structured = _invoke_with_fallback(
        lambda m: m.with_structured_output(_TinyCheck).invoke("What is 2 + 2? Return answer=4.")
    )
    assert isinstance(structured, _TinyCheck)
    assert structured.answer == 4

    bound = _invoke_with_fallback(
        lambda m: m.bind_tools([_dummy_add]).invoke("Call _dummy_add with a=2 and b=3.")
    )
    assert getattr(bound, "tool_calls", None), "Expected at least one tool call from bind_tools"
    assert bound.tool_calls[0]["name"] == "_dummy_add"


@pytest.mark.live
def test_live_adzuna():
    """Uses ONE live Adzuna API call (results_per_page=1) to verify credentials
    and confirm every response field relied on by src/tools.py is present."""
    load_dotenv()
    app_id, app_key = get_adzuna_credentials()
    url = f"{ADZUNA_BASE}/in/search/1"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": "data analyst",
        "where": "Bangalore",
        "results_per_page": 1,
        "content-type": "application/json",
    }
    data = _request_with_backoff(url, params)
    results = data.get("results", [])
    assert results, "Expected at least 1 posting for 'data analyst' in Bangalore"
    raw = results[0]
    for field in ("id", "title", "company", "location", "redirect_url", "created", "salary_is_predicted"):
        assert field in raw, f"Missing expected Adzuna field: {field}"
    normalised = _normalise_posting(raw, "in")
    assert normalised["id"] and normalised["title"] and normalised["country"] == "in"


@pytest.mark.live
def test_live_location_map():
    """Zero-API check that 20 real places across supported countries resolve to
    the right Adzuna country code without false substring collisions."""
    cases = [
        ("Bangalore", "in"),
        ("Bengaluru, India", "in"),
        ("Hyderabad", "in"),
        ("Mumbai", "in"),
        ("Austin, Texas", "us"),
        ("San Francisco, California", "us"),
        ("New York", "us"),
        ("Seattle, Washington", "us"),
        ("Indianapolis, Indiana", "us"),
        ("London", "gb"),
        ("Manchester, United Kingdom", "gb"),
        ("Edinburgh, Scotland", "gb"),
        ("Toronto, Canada", "ca"),
        ("Vancouver", "ca"),
        ("Sydney, Australia", "au"),
        ("Melbourne", "au"),
        ("Berlin, Germany", "de"),
        ("Paris, France", "fr"),
        ("Amsterdam, Netherlands", "nl"),
        ("Vienna, Austria", "at"),
    ]
    assert len(cases) == 20
    for place, expected_code in cases:
        assert map_location_to_country(place) == expected_code, f"{place!r} did not map to {expected_code!r}"
