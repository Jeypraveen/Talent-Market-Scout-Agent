"""Adzuna jobs API as a single LangChain tool, bound to the model so the LLM
decides title variants, pages, and recency window (architecture rule #4).

response_format="content_and_artifact": the ToolMessage content the LLM sees
back is a short summary only (counts + a few sample titles) — full posting
dicts never re-enter the LLM context. The artifact (full postings + Adzuna's
own total-match count) is read by code in nodes.py and merged into
state.postings. This is the only place raw postings and the LLM's context
window meet, and they're kept apart on purpose.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Optional

import requests
from langchain_core.tools import tool

from src.config import get_adzuna_credentials

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".cache", "adzuna")
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.0


def _cache_path(cache_key: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    digest = hashlib.sha256(cache_key.encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{digest}.json")


def redact_secrets(text: str) -> str:
    """Strip Adzuna credentials from any error text before it can reach run
    notes, the brief, or the UI."""
    return re.sub(r"(app_id|app_key)=[^&\s'\")]+", r"\1=***", text)


def _cache_is_fresh(path: str) -> bool:
    """Cached Adzuna responses expire after ADZUNA_CACHE_TTL_HOURS (default 72)
    so a repeat demo never shows stale data as if it were live."""
    if not os.path.exists(path):
        return False
    ttl_hours = float(os.environ.get("ADZUNA_CACHE_TTL_HOURS", "72"))
    return (time.time() - os.path.getmtime(path)) <= ttl_hours * 3600


def _request_with_backoff(url: str, params: dict) -> dict:
    """Exponential backoff on 429/5xx; raises on anything else or after
    MAX_RETRIES exhausted so the caller (adzuna_search) can degrade gracefully
    rather than crash the whole run."""
    last_exc: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < MAX_RETRIES - 1:
                    retry_after = (resp.headers.get("Retry-After") if getattr(resp, "headers", None) else None)
                    wait_s = float(retry_after) if (retry_after and str(retry_after).isdigit()) else BACKOFF_BASE_SECONDS * (2 ** attempt)
                    time.sleep(min(wait_s, 15.0))
                last_exc = RuntimeError(f"Adzuna returned {resp.status_code}")
                continue
            # Any other status (e.g. 401/403 bad key, 400 bad query) will not
            # fix itself, so fail at once instead of retrying: every retry
            # would burn another call of the free Adzuna quota.
            raise RuntimeError(f"Adzuna returned {resp.status_code} (not retried; check ADZUNA_APP_ID/ADZUNA_APP_KEY)")
        except requests.RequestException as exc:
            # Never keep str(exc): requests embeds the full URL, including
            # ?app_id=...&app_key=..., which would leak into the brief and UI.
            last_exc = type(exc).__name__
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_BASE_SECONDS * (2 ** attempt))
    raise RuntimeError(f"Adzuna request failed after {MAX_RETRIES} attempts: {redact_secrets(str(last_exc))}")


def _normalise_posting(raw: dict, country_code: str) -> dict:
    salary_min = raw.get("salary_min")
    salary_max = raw.get("salary_max")
    return {
        "id": str(raw.get("id", "")),
        "title": raw.get("title", "").strip(),
        "company": (raw.get("company") or {}).get("display_name"),
        "location": (raw.get("location") or {}).get("display_name", ""),
        # Strip tracking query params (?utm_medium=api&utm_source=<app_id>) so
        # ADZUNA_APP_ID is never written into postings.json or brief outputs.
        "url": (raw.get("redirect_url") or "").split("?")[0],
        "description": raw.get("description", ""),
        "created": raw.get("created", ""),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "salary_period": "annual",  # Adzuna reports salary_min/max annualised already
        "country": country_code,
    }


@tool(response_format="content_and_artifact")
def adzuna_search(
    title: str,
    country_code: str,
    location: str = "",
    max_days_old: int = 60,
    page: int = 1,
    results_per_page: int = 50,
) -> tuple[str, dict]:
    """Search Adzuna job postings. Call this once per title variant you want
    to try; call again with a later `page` to fetch more of the same query.

    Args:
        title: Job title or keywords to search for, e.g. "Data Analyst".
        country_code: Two-letter Adzuna country code, e.g. "in", "us", "gb".
        location: Free-text location filter, e.g. "Bangalore" or "Texas".
        max_days_old: Only return postings at most this many days old.
        page: 1-indexed page of results.
        results_per_page: Results per page (Adzuna caps this around 50).

    Returns a short summary for you to read, plus the full postings are kept
    out of this conversation and merged into the run's state directly.
    """
    app_id, app_key = get_adzuna_credentials()
    clean_what = re.sub(r"\s+", " ", re.sub(r"[&/—–]+", " ", title or "")).strip()
    cache_key = json.dumps(
        {"title": clean_what, "country_code": country_code, "location": location,
         "max_days_old": max_days_old, "page": page, "results_per_page": results_per_page},
        sort_keys=True,
    )
    cache_file = _cache_path(cache_key)
    if os.environ.get("ADZUNA_CACHE", "1") == "1" and _cache_is_fresh(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            data = json.load(f)
    else:
        url = f"{ADZUNA_BASE}/{country_code}/search/{page}"
        params = {
            "app_id": app_id,
            "app_key": app_key,
            "what": clean_what,
            "where": location,
            "max_days_old": max_days_old,
            "results_per_page": results_per_page,
            "content-type": "application/json",
        }
        data = _request_with_backoff(url, params)
        if os.environ.get("ADZUNA_CACHE", "1") == "1":
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f)

    results = data.get("results", [])
    total_count = data.get("count", len(results))
    postings = [_normalise_posting(r, country_code) for r in results]

    sample_titles = [p["title"] for p in postings[:5]]
    summary = (
        f"Fetched {len(postings)} postings for '{title}' in {location or country_code} "
        f"(page {page}). Adzuna reports {total_count} total open matches for this query. "
        f"Sample titles: {sample_titles}"
    )
    artifact = {"postings": postings, "total_count": total_count}
    return summary, artifact
