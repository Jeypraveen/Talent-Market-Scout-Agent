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
    "ca": ["canada", "toronto", "vancouver", "montreal", "calgary", "ottawa", "edmonton", "winnipeg",
           "waterloo", "kitchener", "quebec", "ontario", "british columbia", "alberta", "manitoba",
           "saskatchewan", "nova scotia"],
    "ch": ["switzerland", "zurich", "geneva"], "de": ["germany", "berlin", "munich", "hamburg", "frankfurt"],
    "es": ["spain", "madrid", "barcelona"], "fr": ["france", "paris", "lyon", "marseille"],
    "gb": ["uk", "united kingdom", "england", "scotland", "wales", "london", "manchester", "birmingham", "edinburgh",
           "leeds", "bristol", "glasgow", "liverpool", "sheffield", "newcastle", "nottingham", "cardiff", "belfast",
           "cambridge", "oxford", "reading", "southampton", "northern ireland"],
    "in": ["india", "bangalore", "bengaluru", "mumbai", "delhi", "new delhi", "pune", "hyderabad", "chennai",
           "kolkata", "gurgaon", "gurugram", "noida", "ahmedabad", "jaipur", "indore", "coimbatore", "kochi",
           "chandigarh", "lucknow", "nagpur", "surat", "vadodara", "bhopal", "thiruvananthapuram", "visakhapatnam",
           "mysore", "mysuru", "mangalore", "mangaluru", "nashik", "trichy", "tiruchirappalli", "madurai",
           "vijayawada", "patna", "raipur", "ranchi", "dehradun", "guwahati", "bhubaneswar",
           "karnataka", "maharashtra", "tamil nadu", "telangana", "kerala", "gujarat", "rajasthan",
           "uttar pradesh", "madhya pradesh", "andhra pradesh", "west bengal", "odisha", "bihar", "punjab", "haryana"],
    "it": ["italy", "rome", "milan"], "mx": ["mexico", "mexico city"],
    "nl": ["netherlands", "amsterdam", "rotterdam"], "nz": ["new zealand", "auckland", "wellington"],
    "pl": ["poland", "warsaw", "krakow"], "sg": ["singapore"],
    "us": ["usa", "us", "united states", "america", "nyc", "new york", "los angeles", "chicago", "houston", "dallas",
           "austin", "san francisco", "seattle", "boston", "atlanta", "denver", "san diego", "san jose",
           "phoenix", "miami", "indianapolis", "portland", "philadelphia", "charlotte", "detroit", "minneapolis",
           "nashville", "las vegas", "salt lake city", "raleigh", "columbus", "san antonio", "fargo", "boise", "alabama", "alaska", "arizona", "arkansas", "california",
           "colorado", "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana",
           "iowa", "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
           "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada", "new hampshire",
           "new jersey", "new mexico", "north carolina", "north dakota", "ohio", "oklahoma", "oregon",
           "pennsylvania", "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah",
           "vermont", "virginia", "washington", "west virginia", "wisconsin", "wyoming"],
    "za": ["south africa", "johannesburg", "cape town"],
}
COUNTRY_MAP = {name: code for code, names in _COUNTRY_NAMES.items() for name in names}

_US_STATE_CODES = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "dc", "fl", "ga", "hi", "id", "il", "in",
    "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv", "nh",
    "nj", "nm", "ny", "nc", "nd", "oh", "ok", "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut",
    "vt", "va", "wa", "wv", "wi", "wy",
}

_CA_PROVINCE_CODES = {"on", "bc", "qc", "ab", "mb", "sk", "ns", "nb", "nl", "pe"}

# Countries Adzuna does NOT serve; catching them explicitly avoids false city
# collisions such as "Hyderabad, Pakistan" -> India or "San Jose, Costa Rica" -> US.
_UNSUPPORTED_COUNTRIES = {
    "pakistan", "bangladesh", "sri lanka", "nepal", "uae", "united arab emirates", "dubai",
    "saudi arabia", "qatar", "japan", "china", "south korea", "korea", "taiwan", "hong kong",
    "indonesia", "malaysia", "thailand", "vietnam", "philippines", "ireland", "dublin",
    "portugal", "sweden", "norway", "denmark", "finland", "greece", "czechia", "czech republic",
    "hungary", "romania", "ukraine", "turkey", "israel", "egypt", "nigeria", "kenya",
    "argentina", "chile", "colombia", "peru", "costa rica", "jamaica", "panama", "uruguay",
    "tbilisi", "batumi",
}

# Adzuna reports pay in each country's own currency. When the user requests a
# different ISO currency (or recalls one from LangGraph Store), we convert via
# approximate static USD pivot rates (1 USD = X units) and record the exact
# rate in run_notes.assumptions so every number stays deterministic & offline.
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR",
    "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR",
    "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}

FX_RATES_AS_OF = "2026-12-01"
USD_EXCHANGE_RATES: dict[str, float] = {
    "USD": 1.0,
    "EUR": 0.93,
    "GBP": 0.79,
    "INR": 84.5,
    "AUD": 1.54,
    "CAD": 1.40,
    "CHF": 0.88,
    "SGD": 1.34,
    "NZD": 1.69,
    "BRL": 5.80,
    "MXN": 20.2,
    "PLN": 4.05,
    "ZAR": 18.1,
}

_COUNTRY_STRIP_WORDS = {
    "austria", "australia", "belgium", "brazil", "canada", "switzerland", "germany",
    "spain", "france", "uk", "united kingdom", "england", "scotland", "wales",
    "northern ireland", "india", "italy", "mexico", "netherlands", "new zealand",
    "poland", "singapore", "usa", "us", "united states", "america", "south africa",
}


def query_location(location: str) -> str:
    """Strip country names or trailing ISO country codes from comma-separated
    locations (e.g. 'Trichy, India' -> 'Trichy', 'Pune, IN' -> 'Pune') because
    Adzuna already scopes by country_code in the URL path."""
    parts = [p.strip() for p in (location or "").split(",") if p.strip()]
    if len(parts) > 1 and parts[-1].lower() in COUNTRY_CURRENCY and COUNTRY_MAP.get(parts[0].lower()) == parts[-1].lower():
        parts = parts[:-1]
    kept = [p for p in parts if p.lower() not in _COUNTRY_STRIP_WORDS]
    return ", ".join(kept)


def fx_multiplier(from_currency: str, to_currency: str) -> Optional[float]:
    """Return multiplier M such that amount_in_to = amount_in_from * M, or None
    if either currency code is unknown."""
    src = (from_currency or "").strip().upper()
    dst = (to_currency or "").strip().upper()
    if not src or not dst or src not in USD_EXCHANGE_RATES or dst not in USD_EXCHANGE_RATES:
        return None
    if src == dst:
        return 1.0
    return USD_EXCHANGE_RATES[dst] / USD_EXCHANGE_RATES[src]


def map_location_to_country(location: str) -> Optional[str]:
    """Map a free-text location to an Adzuna country code, or None when
    nothing matches (so callers say 'unsupported location' instead of
    guessing). Matching is on WHOLE words/phrases only: a plain substring
    test wrongly sends 'Indianapolis' to India and 'Austria' to the US.
    Comma-separated parts are tried from the right ('Austin, Texas' ->
    'texas' first), because the broadest place is usually last."""
    import re

    loc = location.lower().strip()
    if not loc or loc == "remote":
        return None
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    if parts and parts[0] in {"tbilisi", "batumi"}:
        return None
    # Only reject unsupported countries/cities when they appear as the sole
    # location or trailing country token, so US towns like 'Dublin, Ohio',
    # 'Peru, Indiana', and 'Panama City, Florida' still resolve to 'us'.
    tail = parts[-1] if parts else loc
    for unsup in _UNSUPPORTED_COUNTRIES:
        if re.search(rf"\b{re.escape(unsup)}\b", tail):
            return None
    # Disambiguate 2-letter ISO country codes that collide with US state or
    # Canadian province codes ('Pune, IN' -> 'in', 'Berlin, DE' -> 'de',
    # 'Toronto, CA' -> 'ca', 'Amsterdam, NL' -> 'nl') before checking state codes.
    if len(parts) > 1 and tail in COUNTRY_CURRENCY and COUNTRY_MAP.get(parts[0]) == tail:
        return tail
    for idx in range(len(parts) - 1, -1, -1):
        part = parts[idx]
        if idx > 0 and part in _CA_PROVINCE_CODES:
            return "ca"
        if idx > 0 and part in _US_STATE_CODES:
            return "us"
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
        raw_llm_model = _get_setting("LLM_MODEL")
        if provider == "gemini":
            default_model = "gemini-flash-latest"
            model = model_override or raw_llm_model or default_model
        elif provider == "groq":
            default_model = _get_setting("GROQ_MODEL") or "openai/gpt-oss-120b"
            # Ignore a leftover Gemini model name if the operator flipped LLM_PROVIDER=groq
            usable_llm_model = raw_llm_model if (raw_llm_model and not raw_llm_model.startswith("gemini")) else None
            model = model_override or _get_setting("GROQ_MODEL") or usable_llm_model or default_model
        else:
            model = model_override or raw_llm_model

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
        # Keep max_retries=0 when a fallback (e.g. Groq) is configured so a 429
        # quota error fails over in ~2s instead of waiting out google-genai's
        # internal 60s retry-delay backoff.
        has_fallback = bool(_get_setting("FALLBACK_MODEL") or _get_setting("FALLBACK_PROVIDER") or _get_setting("GROQ_API_KEY"))
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=key,
            temperature=0,
            thinking_budget=0,
            timeout=25,
            max_retries=0 if has_fallback else 2,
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
            max_tokens=4096,
            timeout=30,
            max_retries=4,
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
    raw = _get_setting("ANALYSIS_BATCH_SIZE")
    if raw:
        return int(raw)
    return 50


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
    an error) if the file is missing or malformed."""
    import json
    path = store_file_path()
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return
    if not isinstance(data, dict):
        return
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
