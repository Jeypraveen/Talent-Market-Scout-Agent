"""All environment/config reads and the single LLM factory live here.

get_llm() is the ONLY place a chat model is constructed anywhere in this repo.
Tests monkeypatch src.config.get_llm so node logic can be verified without any
network access or real API key. Provider SDKs are imported lazily (inside the
branch that needs them) so that, e.g., a missing/unbuildable google-genai
package on one machine doesn't block OpenAI/Anthropic code paths or tests
that never touch Gemini.
"""
from __future__ import annotations

import os
from typing import Optional

try:
    import streamlit as st
except ImportError:  # Streamlit isn't installed in every context (CLI, tests)
    st = None


def _get_setting(key: str, default: Optional[str] = None) -> Optional[str]:
    """.env (via os.environ, loaded by dotenv at import time) first, then
    st.secrets when running inside an active Streamlit session that actually
    has a secrets.toml (e.g. Streamlit Community Cloud). Using
    load_if_toml_exists() avoids Streamlit's 'No secrets found' UI banner when
    running locally off .env, and checking runtime.exists() avoids CLI warnings."""
    val = os.environ.get(key)
    if val:
        return val
    if st is not None:
        try:
            if st.runtime.exists() and st.secrets.load_if_toml_exists():
                return st.secrets.get(key, default)
        except Exception:
            return default
    return default


# Adzuna -> jobs-API country codes this repo knows how to map a free-text
# location to. Extend as needed; an unsupported location fails with a clear
# message rather than silently querying the wrong country.
_COUNTRY_NAMES = {
    "at": ["austria", "vienna"], "au": ["australia", "sydney", "melbourne", "brisbane", "perth", "adelaide", "canberra"],
    "be": ["belgium", "brussels", "antwerp"], "br": ["brazil", "sao paulo", "rio de janeiro"],
    "ca": ["canada", "toronto", "vancouver", "montreal", "calgary", "ottawa"],
    "ch": ["switzerland", "zurich", "geneva"], "de": ["germany", "berlin", "munich", "hamburg", "frankfurt"],
    "es": ["spain", "madrid", "barcelona"], "fr": ["france", "paris", "lyon", "marseille"],
    "gb": ["uk", "united kingdom", "england", "scotland", "wales", "london", "manchester", "birmingham", "edinburgh"],
    "in": ["india", "bangalore", "bengaluru", "mumbai", "delhi", "new delhi", "pune", "hyderabad", "chennai",
           "kolkata", "gurgaon", "gurugram", "noida", "ahmedabad"],
    "it": ["italy", "rome", "milan"], "mx": ["mexico", "mexico city"],
    "nl": ["netherlands", "amsterdam", "rotterdam"], "nz": ["new zealand", "auckland", "wellington"],
    "pl": ["poland", "warsaw", "krakow"], "sg": ["singapore"],
    "us": ["usa", "us", "united states", "america", "new york", "los angeles", "chicago", "houston", "dallas",
           "austin", "san francisco", "seattle", "boston", "atlanta", "denver", "san diego", "san jose",
           "phoenix", "miami", "indianapolis", "alabama", "alaska", "arizona", "arkansas", "california",
           "colorado", "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana",
           "iowa", "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
           "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada", "new hampshire",
           "new jersey", "new mexico", "north carolina", "north dakota", "ohio", "oklahoma", "oregon",
           "pennsylvania", "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah",
           "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming"],
    "za": ["south africa", "johannesburg", "cape town"],
}
COUNTRY_MAP = {name: code for code, names in _COUNTRY_NAMES.items() for name in names}

# Adzuna reports pay in each country's own currency; the brief labels it with
# this code (no conversion is attempted).
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR",
    "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR",
    "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}


def map_location_to_country(location: str) -> Optional[str]:
    """Map a free-text location to an Adzuna country code, or None when
    nothing matches (so callers say 'unsupported location' instead of
    guessing). Matching is on WHOLE words/phrases only: a plain substring
    test wrongly sends 'Indianapolis' to India and 'Austria' to the US.
    Comma-separated parts are tried from the right ('Austin, Texas' ->
    'texas' first), because the broadest place is usually last."""
    import re

    loc = location.lower().strip()
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    for part in reversed(parts):
        if part in COUNTRY_MAP:
            return COUNTRY_MAP[part]
    # Longest names first so 'new york' beats a shorter overlapping name.
    for name in sorted(COUNTRY_MAP, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", loc):
            return COUNTRY_MAP[name]
    return None


class MissingAPIKeyError(RuntimeError):
    pass


def get_llm(model_override: Optional[str] = None, use_fallback: bool = False):
    """Build a chat model for whichever provider LLM_PROVIDER names.

    use_fallback=True resolves FALLBACK_PROVIDER / FALLBACK_MODEL first, and
    automatically fails over to Groq (GROQ_API_KEY + GROQ_MODEL, default
    'openai/gpt-oss-120b') when the primary provider (e.g. Gemini) hits
    rate or daily quota limits.
    """
    provider = (_get_setting("LLM_PROVIDER") or "gemini").lower()
    valid_providers = ("gemini", "openai", "anthropic", "groq")
    if provider not in valid_providers:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (gemini|openai|anthropic|groq)")

    if use_fallback:
        fb_provider = (_get_setting("FALLBACK_PROVIDER") or "").strip().lower()
        fb_model = (_get_setting("FALLBACK_MODEL") or "").strip()
        if fb_provider:
            if fb_provider not in valid_providers:
                raise ValueError(f"Unknown FALLBACK_PROVIDER: {fb_provider!r} (gemini|openai|anthropic|groq)")
            provider = fb_provider
            default_fb = (_get_setting("GROQ_MODEL") or "openai/gpt-oss-120b") if provider == "groq" else None
            model = model_override or fb_model or default_fb
        elif fb_model:
            model = model_override or fb_model
        elif provider != "groq" and _get_setting("GROQ_API_KEY"):
            provider = "groq"
            model = model_override or _get_setting("GROQ_MODEL") or "openai/gpt-oss-120b"
        else:
            raise MissingAPIKeyError(
                "Missing FALLBACK_MODEL or GROQ_API_KEY: copy .env.example to .env and set it."
            )
    else:
        # gemini-flash-latest: confirmed live-working for structured output and
        # bind_tools (see docs/DESIGN_NOTES.md) — gemini-2.5-flash is deprecated
        # for new users as of this writing.
        if provider == "gemini":
            default_model = "gemini-flash-latest"
        elif provider == "groq":
            default_model = _get_setting("GROQ_MODEL") or "openai/gpt-oss-120b"
        else:
            default_model = None
        model = model_override or _get_setting("LLM_MODEL") or default_model

    if not model:
        missing_name = "FALLBACK_MODEL" if use_fallback else "LLM_MODEL"
        raise MissingAPIKeyError(
            f"Missing {missing_name}: copy .env.example to .env and set it."
        )

    if provider == "gemini":
        key = _get_setting("GEMINI_API_KEY")
        if not key:
            raise MissingAPIKeyError(
                "Missing GEMINI_API_KEY: copy .env.example to .env"
            )
        from langchain_google_genai import ChatGoogleGenerativeAI
        # Keep max_retries low when a fallback (e.g. Groq) is configured so a
        # 429 free-tier quota error fails over in ~2s instead of stalling 66s.
        has_fallback = bool(_get_setting("FALLBACK_MODEL") or _get_setting("FALLBACK_PROVIDER") or _get_setting("GROQ_API_KEY"))
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=key,
            temperature=0,
            thinking_budget=0,
            max_retries=1 if has_fallback else 2,
        )

    if provider == "groq":
        key = _get_setting("GROQ_API_KEY")
        if not key:
            raise MissingAPIKeyError(
                "Missing GROQ_API_KEY: copy .env.example to .env"
            )
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=key,
            base_url="https://api.groq.com/openai/v1",
            temperature=0,
            max_retries=3,
        )

    if provider == "openai":
        key = _get_setting("OPENAI_API_KEY")
        if not key:
            raise MissingAPIKeyError(
                "Missing OPENAI_API_KEY: copy .env.example to .env"
            )
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, api_key=key, temperature=0)

    if provider == "anthropic":
        key = _get_setting("ANTHROPIC_API_KEY")
        if not key:
            raise MissingAPIKeyError(
                "Missing ANTHROPIC_API_KEY: copy .env.example to .env"
            )
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, api_key=key, temperature=0, max_tokens=8192)


def get_adzuna_credentials() -> tuple[str, str]:
    app_id = _get_setting("ADZUNA_APP_ID")
    app_key = _get_setting("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise MissingAPIKeyError(
            "Missing ADZUNA_APP_ID/ADZUNA_APP_KEY: copy .env.example to .env"
        )
    return app_id, app_key


def approve_plan_enabled() -> bool:
    return (_get_setting("APPROVE_PLAN", "false") or "false").lower() == "true"


def relevant_postings_threshold() -> int:
    return int(_get_setting("RELEVANT_POSTINGS_THRESHOLD", "30") or 30)


def batch_size() -> int:
    return int(_get_setting("ANALYSIS_BATCH_SIZE", "50") or 50)


# --- Stretch goal: LangGraph Store, optionally persisted to a JSON file ---
# Scoped deliberately narrow (one namespace, one key) since the PDF only
# asks for remembering "the user's currency and other preferences" for a
# no-login, single-operator CLI/UI — not a general multi-tenant store.
STORE_NAMESPACE = ("preferences",)
STORE_KEY = "default"


def store_file_path() -> str:
    return _get_setting("STORE_FILE", ".store.json") or ".store.json"


def load_persisted_store(store) -> None:
    """Populate an InMemoryStore from STORE_FILE if it exists. No-op (not
    an error) if the file is missing — first run on a fresh machine."""
    import json
    path = store_file_path()
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    value = data.get("/".join(STORE_NAMESPACE), {}).get(STORE_KEY)
    if value is not None:
        store.put(STORE_NAMESPACE, STORE_KEY, value)


def save_persisted_store(store) -> None:
    """Flush the one namespace/key this app uses to STORE_FILE."""
    import json
    items = store.search(STORE_NAMESPACE)
    data = {"/".join(STORE_NAMESPACE): {item.key: item.value for item in items}}
    with open(store_file_path(), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
