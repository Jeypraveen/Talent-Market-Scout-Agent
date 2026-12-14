"""Provider factory (get_llm) and Adzuna tool backoff/caching behaviour.
No real provider SDK or network call is ever made — provider imports are
faked via sys.modules so even "successful" provider construction is tested
without needing langchain-google-genai/openai/anthropic installed.
"""
from __future__ import annotations

import sys
import types

import pytest

from src import config as config_module
from src.config import MissingAPIKeyError, get_llm, map_location_to_country


def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        get_llm()


def test_missing_model_raises_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.raises(MissingAPIKeyError, match="LLM_MODEL"):
        get_llm()


def test_unknown_provider_raises_value_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "not-a-real-provider")
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        get_llm()


def _fake_provider_module(monkeypatch, module_name: str, class_name: str):
    """Install a fake provider SDK module in sys.modules so get_llm()'s
    lazy `from langchain_x import ChatX` import succeeds without the real
    package — proves the factory wires provider/model/key correctly without
    ever touching a network or needing provider SDKs installed."""
    fake_module = types.ModuleType(module_name)
    captured = {}

    class FakeChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    setattr(fake_module, class_name, FakeChatModel)
    monkeypatch.setitem(sys.modules, module_name, fake_module)
    return captured


def test_get_llm_switches_provider_correctly(monkeypatch):
    captured = _fake_provider_module(monkeypatch, "langchain_openai", "ChatOpenAI")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")

    model = get_llm()
    assert captured["model"] == "gpt-4o-mini"
    assert captured["api_key"] == "sk-test-123"


def test_get_llm_fallback_uses_fallback_model_env(monkeypatch):
    captured = _fake_provider_module(monkeypatch, "langchain_anthropic", "ChatAnthropic")
    monkeypatch.delenv("FALLBACK_PROVIDER", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-main")
    monkeypatch.setenv("FALLBACK_MODEL", "claude-fallback")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")

    get_llm(use_fallback=True)
    assert captured["model"] == "claude-fallback"
    assert captured["max_tokens"] == 8192


def test_get_llm_auto_fallback_to_groq_when_gemini_quota_exhausted(monkeypatch):
    """When Gemini is primary and GROQ_API_KEY is set, get_llm(use_fallback=True)
    and _invoke_with_fallback automatically switch to Groq on 429 quota errors."""
    from src.nodes import _invoke_with_fallback

    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def with_structured_output(self, schema, **kwargs):
            captured["structured_method"] = kwargs.get("method")
            return self

        def invoke(self, prompt):
            return "recovered-via-groq"

    import sys
    import types
    fake_mod = types.ModuleType("langchain_openai")
    fake_mod.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_mod)

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.delenv("FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("FALLBACK_PROVIDER", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")

    fb_model = get_llm(use_fallback=True)
    assert captured["base_url"] == "https://api.groq.com/openai/v1"
    assert captured["api_key"] == "gsk-test-key"
    assert captured["model"] == "openai/gpt-oss-120b"
    assert captured["max_retries"] == 4
    assert captured["timeout"] == 30

    class ExhaustedGemini:
        def invoke(self, prompt):
            raise RuntimeError("429 ResourceExhausted: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    monkeypatch.setattr(
        config_module,
        "get_llm",
        lambda use_fallback=False, **k: fb_model if use_fallback else ExhaustedGemini(),
    )
    assert _invoke_with_fallback(lambda m: m.invoke("hi")) == "recovered-via-groq"


def test_get_llm_gemini_sets_zero_retries_when_fallback_present(monkeypatch):
    captured = _fake_provider_module(monkeypatch, "langchain_google_genai", "ChatGoogleGenerativeAI")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    get_llm()
    assert captured["max_retries"] == 0


def test_map_location_to_country_known_and_unknown():
    assert map_location_to_country("Bangalore") == "in"
    assert map_location_to_country("somewhere in Texas") == "us"
    assert map_location_to_country("Atlantis") is None


def test_map_location_whole_word_avoids_substring_traps():
    """Regression test: substring matching previously mapped 'Indianapolis' to
    India ('in') and 'Austria' to the US ('us'). Whole-word matching fixes both."""
    assert map_location_to_country("Indianapolis") == "us"
    assert map_location_to_country("Indianapolis, Indiana") == "us"
    assert map_location_to_country("Austria") == "at"
    assert map_location_to_country("Vienna, Austria") == "at"
    assert map_location_to_country("Austin, Texas") == "us"
    assert map_location_to_country("London, United Kingdom") == "gb"


# --- Adzuna tool: backoff + cache ---

def test_adzuna_backoff_retries_on_429_then_succeeds(monkeypatch):
    from src import tools as tools_module

    calls = {"n": 0}

    class Resp429:
        status_code = 429
        def json(self):
            return {}

    class Resp200:
        status_code = 200
        def json(self):
            return {"results": [], "count": 0}

    def fake_get(url, params, timeout):
        calls["n"] += 1
        return Resp429() if calls["n"] < 2 else Resp200()

    monkeypatch.setattr(tools_module.requests, "get", fake_get)
    monkeypatch.setattr(tools_module.time, "sleep", lambda s: None)  # don't actually wait in tests
    monkeypatch.setenv("ADZUNA_CACHE", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")

    summary, artifact = tools_module.adzuna_search.func(title="Data Analyst", country_code="in")
    assert calls["n"] == 2
    assert artifact["total_count"] == 0


def test_adzuna_raises_after_exhausting_retries(monkeypatch):
    from src import tools as tools_module

    class Resp500:
        status_code = 500
        def json(self):
            return {}

    monkeypatch.setattr(tools_module.requests, "get", lambda url, params, timeout: Resp500())
    monkeypatch.setattr(tools_module.time, "sleep", lambda s: None)
    monkeypatch.setenv("ADZUNA_CACHE", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")

    with pytest.raises(RuntimeError, match="failed after"):
        tools_module.adzuna_search.func(title="Data Analyst", country_code="in")


def test_adzuna_does_not_retry_on_401_or_403(monkeypatch):
    """Auth/client errors (401/403/400) must fail immediately so a bad key
    never burns 3 requests against the free Adzuna quota."""
    from src import tools as tools_module

    calls = {"n": 0}

    class Resp401:
        status_code = 401
        def json(self):
            return {}

    def fake_get(url, params, timeout):
        calls["n"] += 1
        return Resp401()

    monkeypatch.setattr(tools_module.requests, "get", fake_get)
    monkeypatch.setattr(tools_module.time, "sleep", lambda s: None)
    monkeypatch.setenv("ADZUNA_CACHE", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "bad")
    monkeypatch.setenv("ADZUNA_APP_KEY", "bad")

    with pytest.raises(RuntimeError, match="401"):
        tools_module.adzuna_search.func(title="Data Analyst", country_code="in")
    assert calls["n"] == 1


def test_normalise_posting_strips_utm_app_id_query_params():
    """Adzuna's redirect_url embeds utm_source=<app_id>; _normalise_posting must
    strip query parameters so credentials never leak into saved briefs."""
    from src.tools import _normalise_posting

    raw = {
        "id": 123,
        "title": "Data Analyst",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bangalore"},
        "redirect_url": "https://www.adzuna.in/details/123?utm_medium=api&utm_source=secret_id",
        "created": "2026-01-01T00:00:00Z",
        "salary_is_predicted": "0",
    }
    norm = _normalise_posting(raw, "in")
    assert norm["url"] == "https://www.adzuna.in/details/123"
    assert "secret_id" not in norm["url"]


def test_adzuna_connection_error_never_leaks_app_key(monkeypatch):
    """H1: requests.ConnectionError embeds the full request URL including
    ?app_id=...&app_key=...; neither _request_with_backoff nor redact_secrets
    may ever surface that secret."""
    import requests as req_lib

    from src import tools as tools_module

    secret_url = "https://api.adzuna.com/v1/api/jobs/in/search/1?app_id=FAKEID_1234&app_key=FAKEKEY_SECRET_5678"

    def boom(url, params, timeout):
        raise req_lib.ConnectionError(f"HTTPSConnectionPool: Max retries exceeded with url: {secret_url}")

    monkeypatch.setattr(tools_module.requests, "get", boom)
    monkeypatch.setattr(tools_module.time, "sleep", lambda s: None)
    monkeypatch.setenv("ADZUNA_CACHE", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "FAKEID_1234")
    monkeypatch.setenv("ADZUNA_APP_KEY", "FAKEKEY_SECRET_5678")

    with pytest.raises(RuntimeError) as exc_info:
        tools_module.adzuna_search.func(title="Data Analyst", country_code="in")
    msg = str(exc_info.value)
    assert "FAKEKEY_SECRET_5678" not in msg
    assert "FAKEID_1234" not in msg
    assert "FAKEKEY_SECRET_5678" not in tools_module.redact_secrets(secret_url)


def test_expanded_location_map_and_cross_country_collision_guards():
    """H4 + H7: tier-2 Indian cities, Canadian provinces ('London, Ontario',
    'Waterloo, ON'), and US state codes resolve properly; unsupported countries
    ('San Jose, Costa Rica', 'Hyderabad, Pakistan') return None; query_location
    strips trailing country names for Adzuna's `where` parameter."""
    from src.config import query_location

    assert map_location_to_country("Jaipur") == "in"
    assert map_location_to_country("Mangalore") == "in"
    assert map_location_to_country("Nashik") == "in"
    assert map_location_to_country("Trichy") == "in"
    assert map_location_to_country("London, Ontario") == "ca"
    assert map_location_to_country("Waterloo, ON") == "ca"
    assert map_location_to_country("Leeds") == "gb"
    assert map_location_to_country("Cambridge") == "gb"
    assert map_location_to_country("Cambridge, MA") == "us"
    assert map_location_to_country("Portland, ME") == "us"
    assert map_location_to_country("NYC") == "us"
    assert map_location_to_country("San Jose, Costa Rica") is None
    assert map_location_to_country("Hyderabad, Pakistan") is None
    assert map_location_to_country("Tbilisi, Georgia") is None
    assert map_location_to_country("Dublin, Ireland") is None
    assert query_location("Trichy, India") == "Trichy"
    assert query_location("Pune, IN") == "Pune"
    assert query_location("Berlin, DE") == "Berlin"
    assert query_location("Austin, Texas, USA") == "Austin, Texas"
    assert query_location("India") == ""


def test_iso_country_code_disambiguation_and_us_city_names_matching_countries():
    """H1 + M9: 'Pune, IN', 'Berlin, DE', 'Toronto, CA', 'Amsterdam, NL' must
    resolve to their real countries instead of Indiana/Delaware/California/NL,
    while 'Dublin, Ohio' and 'Peru, Indiana' still resolve to 'us'."""
    assert map_location_to_country("Pune, IN") == "in"
    assert map_location_to_country("Bangalore, IN") == "in"
    assert map_location_to_country("Berlin, DE") == "de"
    assert map_location_to_country("Toronto, CA") == "ca"
    assert map_location_to_country("Amsterdam, NL") == "nl"
    assert map_location_to_country("San Francisco, CA") == "us"
    assert map_location_to_country("Indianapolis, IN") == "us"
    assert map_location_to_country("Dublin, Ohio") == "us"
    assert map_location_to_country("Peru, Indiana") == "us"
    assert map_location_to_country("Panama City, Florida") == "us"
    assert map_location_to_country("Remote") is None


def test_corrupt_persisted_store_file_does_not_crash(monkeypatch, tmp_path):
    """M11: a truncated or malformed .store.json must be ignored cleanly."""
    from langgraph.store.memory import InMemoryStore

    from src.config import load_persisted_store

    bad_file = tmp_path / "corrupt_store.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv("STORE_FILE", str(bad_file))

    store = InMemoryStore()
    load_persisted_store(store)  # must not raise
