"""Typed graph state for the Talent Market Scout Agent.

A single TypedDict is threaded through every node. LangGraph merges partial
node returns into this dict using the reducers declared per-field (default:
last-write-wins; `operator.add` for fields that fan-out nodes append to).
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict


class HiringRequest(TypedDict, total=False):
    """The raw ask, as given by the user or inferred from their free text."""
    role: str  # e.g. "Data Analyst" — required, everything else optional
    location: str  # e.g. "Bangalore", "Texas" — required
    seniority: Optional[str]  # e.g. "senior", "entry-level"; None if unstated
    remote: Optional[bool]  # True/False/None (None = unspecified, don't assume)
    currency: Optional[str]  # ISO code the user wants pay reported in, if asked


class JobPosting(TypedDict, total=False):
    """One deduped, normalised posting as merged from Adzuna tool calls."""
    id: str  # Adzuna posting id — primary dedupe key
    title: str
    company: Optional[str]
    location: str
    url: str
    description: str  # Adzuna only gives a truncated snippet, not full JD
    created: str  # ISO date the ad was posted — drives recency stats
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_is_predicted: bool  # Adzuna flags ML-estimated salaries; must exclude
    # from pay stats and disclosure rate — see analysis.py
    salary_period: Optional[Literal["annual", "monthly", "daily", "hourly"]]
    country: str  # Adzuna country code this posting came from, e.g. "in", "us"


class SearchPlan(TypedDict, total=False):
    """What plan_search decided to ask Adzuna for, before any fetch happens."""
    title_variants: list[str]
    location_query: str
    max_days_old: int
    target_count: int  # how many relevant postings we're aiming to collect
    country_code: str  # mapped from request.location; see config.COUNTRY_MAP


class Insight(TypedDict):
    """One brief finding. confidence/n_postings are overwritten by code after
    the LLM writes the wording — the LLM never gets to invent these numbers."""
    text: str
    key: str  # which analysis the insight covers: demand_volume | compensation | skills | employers
    confidence: Literal["High", "Medium", "Low"]
    n_postings: int
    evidence_ids: list[str]  # posting ids backing this insight
    evidence_urls: list[str]


class Recommendation(TypedDict):
    job_title: str
    salary_band: str  # human-readable, e.g. "₹8,00,000 - ₹14,00,000 / year"
    top_skills: list[str]


class HiringOutlook(TypedDict):
    value: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str  # one line, written by the LLM from the facts JSON


class RunNotes(TypedDict):
    questions_asked: list[str]
    answers_given: list[str]
    postings_analysed: int
    open_jobs_count: int  # Adzuna's own total match count (different number)
    assumptions: list[str]
    retries_used: int
    clarify_rounds_used: int
    llm_calls: int
    llm_tokens: int
    broadened: bool  # True if broaden_search ever ran


class Brief(TypedDict):
    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    ad_recommendations: dict  # differentiator: real-data-only ad-planning stats (analysis.ad_recommendations)


class AgentState(TypedDict, total=False):
    """Full graph state. Every field is written by exactly one stage of the
    pipeline; see the node docstrings in nodes.py for who writes what."""

    # --- intake ---
    raw_request: str  # the user's original free-text ask, kept for the record
    request: HiringRequest  # parsed/validated hiring request

    # --- clarify (Step 2, human-in-the-loop pause) ---
    clarifying_questions: list[str]  # written by check_clarity, read by clarify
    user_answers: list[str]  # written by clarify after interrupt() resumes
    clarify_rounds: int  # bumped by validate_answers; capped at 2 (see graph.py)

    # --- plan + fetch (Step 3) ---
    approve_plan: bool  # config flag; when True, plan_search pauses for review
    search_plan: SearchPlan
    plan_approved: bool  # written by the (optional) second pause
    postings: Annotated[list[JobPosting], operator.add]  # fetch appends batches, already relevance-filtered
    posting_skills: Annotated[dict[str, list[str]], operator.or_]  # posting id -> LLM-extracted skills
    retry_count: int  # broaden_search attempts used so far, capped at 2

    # --- analyse (Step 4) ---
    analysis_batches: Annotated[list[dict], operator.add]  # Send() fan-out results
    merged_analysis: dict  # merge_analysis's combined facts JSON (code-computed)

    # --- brief (Step 5) ---
    brief: Brief

    # --- bookkeeping ---
    run_notes: RunNotes
    thread_id: str
