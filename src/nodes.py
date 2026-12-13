"""Node functions for the Talent Market Scout Agent graph, in pipeline order:
intake -> recall_preferences -> check_clarity/clarify/validate_answers ->
plan_search -> (review_plan) -> fetch_postings -> broaden_search ->
analyse_batch -> merge_analysis -> write_brief -> remember_preferences ->
finalize. See src/graph.py for how these wire together.

Architecture rule #1 (critical): interrupt() re-runs its whole node from the
top on resume. check_clarity (which calls the LLM and writes
clarifying_questions) and clarify (which calls interrupt() and nothing else)
are SEPARATE nodes for exactly this reason — clarify must have zero side
effects or LLM calls before interrupt(), or they would double-fire on resume.
The same rule applies to review_plan, the second (optional) pause.
"""
from __future__ import annotations

from typing import Any, Optional

from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from src.config import map_location_to_country
from src.schemas import AnswerAssessment, BriefWording, ClarifyingQuestions, PostingExtractionBatch
from src.state import AgentState

MAX_CLARIFY_ROUNDS = 2
MAX_RETRIES = 2


def _chunk(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)] or [[]]


def _is_quota_or_auth_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(
        t in low
        for t in ("429", "quota", "resourceexhausted", "resource_exhausted", "rate limit", "rate_limit", "401", "403", "suspended", "api_key_invalid")
    )


def _invoke_with_fallback(call_fn, llm: Any = None):
    """Execute `call_fn(model)` on primary `get_llm()`, retrying once on
    transient errors and automatically failing over to `get_llm(use_fallback=True)`
    (for example Groq when Gemini quota is exhausted)."""
    from src.config import MissingAPIKeyError, get_llm as _get_llm

    primary = llm if llm is not None else _get_llm()
    last_exc: Optional[Exception] = None
    for _ in range(2):
        try:
            out = call_fn(primary)
            if out is not None:
                return out
        except MissingAPIKeyError:
            raise
        except Exception as exc:
            last_exc = exc
            if _is_quota_or_auth_error(exc):
                break

    if llm is None:
        try:
            fallback = _get_llm(use_fallback=True)
        except MissingAPIKeyError:
            fallback = None
        if fallback is not None:
            out = call_fn(fallback)
            if out is not None:
                return out

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM returned empty response")


def intake(state: AgentState) -> dict:
    """Step 1. Parse the raw request into the typed HiringRequest. Very light
    touch — we deliberately do NOT try to resolve ambiguity here; that's
    check_clarity's job. This node just makes sure every field the rest of
    the graph reads actually exists in state, with explicit None defaults."""
    raw = state.get("raw_request", "")
    request = dict(state.get("request") or {})
    request.setdefault("role", request.get("role", ""))
    request.setdefault("location", request.get("location", ""))
    request.setdefault("seniority", None)
    request.setdefault("remote", None)
    request.setdefault("currency", None)
    return {
        "raw_request": raw,
        "request": request,
        "retry_count": 0,
        "clarify_rounds": 0,
        "postings": [],
        "run_notes": {
            "questions_asked": [], "answers_given": [], "postings_analysed": 0,
            "open_jobs_count": 0, "assumptions": [], "retries_used": 0,
            "clarify_rounds_used": 0, "llm_calls": 0, "llm_tokens": 0,
            "broadened": False,
        },
    }


def recall_preferences(state: AgentState, store: Optional[BaseStore] = None) -> dict:
    """Stretch goal: if the user didn't specify a currency this run, check
    the LangGraph Store for one remembered from a previous run. `store` is
    auto-injected by LangGraph when the compiled graph has one configured —
    verified empirically that injection keys off the `BaseStore` TYPE
    ANNOTATION, not the parameter name (`store: Any = None` silently
    receives nothing; found by testing both, not assumed). A graph compiled
    without a store (e.g. some unit tests) simply passes None here and this
    node is a no-op, never a crash."""
    if store is None:
        return {}
    request = dict(state["request"])
    if request.get("currency"):
        return {}
    from src.config import STORE_KEY, STORE_NAMESPACE
    item = store.get(STORE_NAMESPACE, STORE_KEY)
    if item and item.value.get("currency"):
        request["currency"] = item.value["currency"]
        run_notes = dict(state.get("run_notes", {}))
        run_notes["assumptions"] = run_notes.get("assumptions", []) + [
            f"No currency specified; used {item.value['currency']!r} remembered from a previous run."
        ]
        return {"request": request, "run_notes": run_notes}
    return {}


def remember_preferences(state: AgentState, store: Optional[BaseStore] = None) -> dict:
    """Stretch goal: persist the currency used this run for next time.
    No-op if no store is configured or no currency was ever set."""
    if store is None:
        return {}
    currency = state["request"].get("currency")
    if not currency:
        return {}
    from src.config import STORE_KEY, STORE_NAMESPACE, save_persisted_store
    store.put(STORE_NAMESPACE, STORE_KEY, {"currency": currency})
    save_persisted_store(store)
    return {}


def check_clarity(state: AgentState, llm: Any = None) -> dict:
    """Decide if role+location are specific enough to search on, and if not,
    draft 1-3 clarifying questions. Writes clarifying_questions to state;
    the clarify node (next) does nothing but read it and pause."""
    request = state["request"]
    prompt = (
        "A hiring request was given with role={role!r} and location={location!r}. "
        "Decide if this is specific enough to search a jobs API on (e.g. 'Engineer' "
        "is too vague — could be software/civil/mechanical; 'Texas' is too vague — "
        "city or whole state?). If unclear, write 1-3 short clarifying questions."
    ).format(role=request.get("role", ""), location=request.get("location", ""))
    result: ClarifyingQuestions = _invoke_with_fallback(
        lambda m: m.with_structured_output(ClarifyingQuestions).invoke(prompt), llm
    )
    return {"clarifying_questions": [] if result.is_clear else result.questions}


def route_after_clarity(state: AgentState) -> str:
    """Routing decision #1: Request clear? -> plan_search, else -> clarify."""
    return "clarify" if state.get("clarifying_questions") else "plan_search"


def clarify(state: AgentState) -> dict:
    """The pause. MUST have no side effects or LLM calls before interrupt() —
    this whole node re-runs from the top when the graph resumes, so anything
    placed before the interrupt() call would double-fire."""
    questions = state.get("clarifying_questions", [])
    answers = interrupt({"questions": questions})
    # `answers` is whatever the caller passed to Command(resume=...). We
    # normalise to a list of strings so validate_answers has one shape.
    if isinstance(answers, str):
        answers = [answers]
    return {"user_answers": list(answers)}


def validate_answers(state: AgentState, llm: Any = None) -> dict:
    """Separate from clarify on purpose: this is where the (now-safe, since
    we're past interrupt()) LLM call and clarify_rounds counter live."""
    request = state["request"]
    answers = state.get("user_answers", [])
    rounds = state.get("clarify_rounds", 0) + 1
    prompt = (
        f"Original request: role={request.get('role')!r}, location={request.get('location')!r}. "
        f"Clarifying questions asked: {state.get('clarifying_questions')}. "
        f"User answered: {answers}. This is clarify round {rounds} of {MAX_CLARIFY_ROUNDS}. "
        "Decide if the answers are still too vague to search a jobs API on. "
        "Populate resolved_role and resolved_location with the updated, specific role "
        "and location incorporating the user's answers (empty string only if unchanged)."
    )
    result: AnswerAssessment = _invoke_with_fallback(
        lambda m: m.with_structured_output(AnswerAssessment).invoke(prompt), llm
    )

    # Bug fix: the answers used to be logged but never applied, so the search
    # still ran on the vague original (e.g. 'Engineer', 'Texas'). Apply them.
    new_request = dict(request)
    if result.resolved_role.strip():
        new_request["role"] = result.resolved_role.strip()
    if result.resolved_location.strip():
        new_request["location"] = result.resolved_location.strip()

    run_notes = dict(state.get("run_notes", {}))
    run_notes["questions_asked"] = run_notes.get("questions_asked", []) + state.get("clarifying_questions", [])
    run_notes["answers_given"] = run_notes.get("answers_given", []) + answers
    run_notes["clarify_rounds_used"] = rounds

    still_vague = result.is_vague and rounds < MAX_CLARIFY_ROUNDS
    if result.is_vague and rounds >= MAX_CLARIFY_ROUNDS:
        # Out of rounds: proceed anyway with a stated assumption, never loop forever.
        if result.assumption_if_proceeding:
            run_notes["assumptions"] = run_notes.get("assumptions", []) + [result.assumption_if_proceeding]
        return {
            "request": new_request,
            "clarify_rounds": rounds,
            "clarifying_questions": [],
            "run_notes": run_notes,
        }
    if still_vague:
        return {
            "request": new_request,
            "clarify_rounds": rounds,
            "clarifying_questions": result.follow_up_questions,
            "run_notes": run_notes,
        }
    # Clear now.
    return {"request": new_request, "clarify_rounds": rounds, "clarifying_questions": [], "run_notes": run_notes}


def route_after_validate(state: AgentState) -> str:
    """Re-ask once (round < max) if still vague, else proceed to plan_search."""
    return "clarify" if state.get("clarifying_questions") else "plan_search"


def plan_search(state: AgentState) -> dict:
    """Step 3a. Draft a simple search plan. No LLM call needed for this
    simple a plan — title variants are derived deterministically from the
    request; Phase 2 can hand this to the LLM for richer variants without
    changing the node's output contract."""
    request = state["request"]
    role = request.get("role", "").strip()
    seniority = request.get("seniority")
    country_code = map_location_to_country(request.get("location", ""))
    if country_code is None:
        # Edge case: unsupported location. Don't crash — plan with no country
        # and let fetch_postings surface a clear message in run_notes.
        country_code = ""

    title_variants = [role] if role else []
    if seniority:
        title_variants.append(f"{seniority} {role}".strip())

    return {
        "search_plan": {
            "title_variants": title_variants or [role],
            "location_query": request.get("location", ""),
            "max_days_old": 60,
            "target_count": 30,
            "country_code": country_code,
        }
    }


def route_after_plan(state: AgentState) -> str:
    """Good-to-have second pause, OFF by default (APPROVE_PLAN=false), so a
    clear request still goes straight through without an extra pause — the
    PDF only requires one mandatory pause (clarify); this one is optional."""
    from src.config import approve_plan_enabled
    return "review_plan" if approve_plan_enabled() else "fetch_postings"


def review_plan(state: AgentState) -> dict:
    """The second pause. Same rule as `clarify`: no side effects or LLM
    calls before interrupt() — this node re-runs from the top on resume.
    Resume value is either `True` (approve as-is) or a non-empty dict of
    search_plan field overrides (e.g. {"title_variants": [...]}).

    IMPORTANT for callers (CLI/UI) — two real langgraph 0.6.11 quirks found
    empirically while testing this, neither obviously documented:
    1. `Command(resume=None)` raises an `UnboundLocalError` inside
       langgraph's own resume-handling code. Never resume with None.
    2. `Command(resume={})` is *silently misrouted*: langgraph decides
       whether a dict resume value is "one value" vs. "a map of {interrupt_id:
       value}" by checking if every key looks like a hash digest — and
       `all(...)` over an EMPTY dict is vacuously True, so `{}` is treated as
       an (empty) resume-map that doesn't resolve the pending interrupt at
       all; the graph just re-interrupts. So "approve as-is" must resume
       with `True` (or any non-dict truthy value), never an empty dict.
    """
    edits = interrupt({"search_plan": state["search_plan"]})
    if not isinstance(edits, dict) or not edits:
        return {"plan_approved": True}
    plan = dict(state["search_plan"])
    plan.update(edits)
    return {"search_plan": plan, "plan_approved": True}


def _extract_relevance_and_skills(postings: list[dict], role: str, llm: Any = None) -> dict[str, PostingExtractionBatch]:
    """Batched LLM call: for each posting, is it actually relevant to `role`,
    and what skills does its description mention. Batched at config.batch_size()
    so a large fetch stays within the context window, with automatic sub-chunk
    splitting (15 postings) if a free-tier fallback model has a tight TPM cap.
    Returns {posting_id: PostingExtraction}."""
    from src.config import batch_size

    def _build_prompt(items: list[dict]) -> str:
        return (
            f"Target role: {role!r}. For each posting below, decide if it genuinely "
            f"matches this role (is_relevant) and list the skills/technologies its "
            f"description mentions (skills).\n\n"
            + "\n".join(f"- id={p['id']!r} title={p['title']!r} description={p.get('description', '')!r}" for p in items)
        )

    out: dict[str, Any] = {}
    for chunk in _chunk(postings, batch_size()):
        if not chunk:
            continue
        try:
            prompt = _build_prompt(chunk)
            result: PostingExtractionBatch = _invoke_with_fallback(
                lambda m, p=prompt: m.with_structured_output(PostingExtractionBatch).invoke(p), llm
            )
            for item in result.extractions:
                out[item.posting_id] = item
        except Exception as exc:
            # Free-tier fallback models (e.g. Groq 8k TPM) can reject a 50-item
            # batch on token size; retry in smaller 15-item slices before raising.
            if len(chunk) <= 15 or not any(t in str(exc).lower() for t in ("413", "429", "tokens", "too large", "rate_limit")):
                raise
            for sub in _chunk(chunk, 15):
                sub_prompt = _build_prompt(sub)
                sub_res: PostingExtractionBatch = _invoke_with_fallback(
                    lambda m, p=sub_prompt: m.with_structured_output(PostingExtractionBatch).invoke(p), llm
                )
                for item in sub_res.extractions:
                    out[item.posting_id] = item
    return out


MAX_TOOL_CALLS_PER_FETCH = 6


def _tool_calling_fetch(plan: dict, llm: Any = None) -> tuple[list[dict], int, list[str]]:
    """Real LLM-driven tool-calling (architecture rule #4): the MODEL
    decides which title variants, pages, and max_days_old to call
    adzuna_search with, guided by the drafted search_plan — this is the
    actual must-have ("tool calling... with the model deciding how to use
    the tools"), not a direct code call to the tool.

    Deliberately a SINGLE model turn that may contain several tool calls
    (parallel function calling), not a multi-turn loop that re-invokes the
    model after seeing tool results. Found live (not catchable by mocked
    tests) that real Gemini models attach a `thought_signature` to
    function-call message parts that must be echoed back unmodified on any
    later turn — and the installed langchain-google-genai (latest version
    available) does not round-trip it correctly through a second
    model.invoke() call in a bind_tools loop, so a second-round tool call
    reliably fails with INVALID_ARGUMENT ("missing a thought_signature").
    Rather than depend on a library behaviour that's broken against a real
    provider, the model is asked to decide its ENTIRE batch of calls up
    front in one turn (verified live: it does emit multiple tool_calls at
    once when asked to) — still fully "the model deciding how to use the
    tools", just without a second round-trip for it to decide more later.

    Each tool call is invoked via `adzuna_search.invoke(tool_call)` (the
    real ToolCall shape — see tools.py's docstring on why a plain
    `.invoke(dict)` would silently drop the artifact) which returns a
    ToolMessage; only `.content` (a short summary) would ever re-enter the
    LLM's context in a multi-turn design, but since there is no second
    turn here, `.artifact` (the full postings) is simply read off by code.

    Capped at MAX_TOOL_CALLS_PER_FETCH calls processed from that one
    response, in case a model emits an unreasonable number of them.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.tools import adzuna_search

    messages = [
        SystemMessage(content=(
            "You are gathering job postings for a labour-market analysis. "
            "You get exactly ONE turn — you cannot call tools again after "
            "this, so decide your whole search strategy now: call "
            "adzuna_search once per title variant (and, if you judge it "
            "useful, different pages or max_days_old) you want to try, all "
            "in this one response."
        )),
        HumanMessage(content=(
            f"Search plan: title variants={plan['title_variants']!r}, "
            f"location={plan['location_query']!r}, country_code={plan['country_code']!r}, "
            f"max_days_old={plan['max_days_old']}, target_count={plan.get('target_count', 30)}."
        )),
    ]

    new_postings: list[dict] = []
    open_jobs_count = 0
    errors: list[str] = []

    response = _invoke_with_fallback(
        lambda m: m.bind_tools([adzuna_search]).invoke(messages), llm
    )
    tool_calls = (getattr(response, "tool_calls", None) or [])[:MAX_TOOL_CALLS_PER_FETCH]
    for tool_call in tool_calls:
        try:
            tool_message = adzuna_search.invoke(tool_call)
        except Exception as exc:  # jobs API down/misconfigured: degrade, don't crash
            errors.append(f"Fetch call {tool_call.get('args')} failed ({exc}); continuing with what we have.")
            continue
        artifact = tool_message.artifact or {}
        new_postings.extend(artifact.get("postings", []))
        open_jobs_count = max(open_jobs_count, artifact.get("total_count", 0))

    return new_postings, open_jobs_count, errors


def fetch_postings(state: AgentState, llm: Any = None) -> dict:
    """Step 3b: the model decides how to call the adzuna_search tool
    (_tool_calling_fetch), then this code dedupes and relevance-filters +
    extracts skills via a batched LLM call (Step 4's per-posting extraction
    happens here, before the volume check, matching the PDF diagram's
    "Fetch postings: tool calls + dedupe" -> "Enough postings?" ordering —
    "enough" must mean enough RELEVANT postings). Records Adzuna's own
    total-match count separately from our deduped, relevant sample (rule
    #6 — never mix these two numbers)."""
    from src.analysis import dedupe_postings

    plan = state["search_plan"]
    run_notes = dict(state.get("run_notes", {}))

    if not plan.get("country_code"):
        run_notes["assumptions"] = run_notes.get("assumptions", []) + [
            f"Location {state['request'].get('location')!r} is not in our supported "
            "country map; no postings could be fetched."
        ]
        return {"postings": [], "run_notes": run_notes}

    new_postings, open_jobs_count_this_round, fetch_errors = _tool_calling_fetch(plan, llm)
    if fetch_errors:
        run_notes["assumptions"] = run_notes.get("assumptions", []) + fetch_errors
    open_jobs_count = max(run_notes.get("open_jobs_count", 0), open_jobs_count_this_round)

    already_ids = {p.get("id") for p in state.get("postings", [])}
    deduped_new = [
        p for p in dedupe_postings(new_postings) if p.get("id") not in already_ids
    ]

    extractions = _extract_relevance_and_skills(deduped_new, state["request"].get("role", ""), llm)
    relevant_new = [p for p in deduped_new if extractions.get(p["id"], None) and extractions[p["id"]].is_relevant]
    new_skills = {pid: ext.skills for pid, ext in extractions.items() if ext.is_relevant}

    # Bug fix: a posting the model leaves out of a batch used to vanish
    # without trace. It is still excluded (we cannot judge it), but counted.
    n_unclassified = sum(1 for p in deduped_new if p["id"] not in extractions)
    if n_unclassified:
        run_notes["assumptions"] = run_notes.get("assumptions", []) + [
            f"{n_unclassified} fetched postings were not classified by the model and were excluded."
        ]

    run_notes["open_jobs_count"] = open_jobs_count
    return {
        "postings": relevant_new,
        "posting_skills": new_skills,
        "run_notes": run_notes,
    }


def evaluate_enough(state: AgentState):
    """Routing decision #2: Enough (relevant) postings? Threshold from config
    (default 30). If not enough and retries remain, broaden; else proceed —
    fanning out into Send-based parallel batches for the analyse stage
    (architecture rule #13: >200 postings -> batches of `batch_size()`,
    analysed in parallel via Send + an operator.add reducer, then merged).

    Returns either the string "broaden_search" (looked up via path_map in
    graph.py) or a list of Send(...) objects targeting "analyse_batch" —
    LangGraph resolves Send targets by node name directly, no path_map entry
    needed for them.
    """
    from langgraph.types import Send

    from src.config import batch_size, relevant_postings_threshold

    threshold = relevant_postings_threshold()
    postings = state.get("postings", [])
    enough = len(postings) >= threshold
    retries_left = state.get("retry_count", 0) < MAX_RETRIES
    if not enough and retries_left:
        return "broaden_search"

    skills = state.get("posting_skills", {})
    chunks = _chunk(postings, batch_size())
    return [
        Send("analyse_batch", {
            "batch_postings": chunk,
            "batch_skills": {p["id"]: skills.get(p["id"], []) for p in chunk},
        })
        for chunk in chunks
    ]


def analyse_batch(state: dict) -> dict:
    """One Send-fanned-out batch. Receives ONLY its own payload (Send
    replaces, not merges, the state a node sees) — so this node is pure and
    has no access to the rest of AgentState, by design. It does no LLM call
    (skills/relevance were already extracted in fetch_postings); it just
    passes its slice through so merge_analysis can recombine the full,
    un-split dataset and run the real statistics once, in one place
    (analysis.build_facts), rather than duplicating median/IQR logic
    per-batch."""
    return {"analysis_batches": [{
        "postings": state["batch_postings"],
        "skills": state["batch_skills"],
    }]}


def merge_analysis(state: AgentState) -> dict:
    """Join node after the Send fan-out. Recombines every batch's postings
    and skills, then computes the three analysis dimensions in one pass
    over the full set via analysis.build_facts (all numbers code-computed,
    per rule #9)."""
    from src.analysis import build_facts

    batches = state.get("analysis_batches", [])
    all_postings: list[dict] = []
    all_skills: dict[str, list[str]] = {}
    for b in batches:
        all_postings.extend(b["postings"])
        all_skills.update(b["skills"])

    open_jobs_count = state.get("run_notes", {}).get("open_jobs_count", 0)
    facts = build_facts(all_postings, all_skills, open_jobs_count)

    run_notes = dict(state.get("run_notes", {}))
    run_notes["postings_analysed"] = facts["n_postings"]
    return {"merged_analysis": facts, "run_notes": run_notes}


def broaden_search(state: AgentState) -> dict:
    """Step 1: add title synonyms and drop seniority. Step 2: widen location
    (handled by relaxing location_query) and max_days_old. After that,
    evaluate_enough's retries_left check sends us to analyse regardless."""
    plan = dict(state["search_plan"])
    retry_count = state.get("retry_count", 0) + 1
    run_notes = dict(state.get("run_notes", {}))
    run_notes["retries_used"] = retry_count
    run_notes["broadened"] = True

    role = state["request"].get("role", "")
    if retry_count == 1:
        # broaden step 1: synonyms + drop seniority
        synonyms = {
            "engineer": ["developer", "programmer"],
            "data analyst": ["business analyst", "analytics associate"],
        }.get(role.strip().lower(), [])
        plan["title_variants"] = list({*plan.get("title_variants", []), role, *synonyms})
    else:
        # broaden step 2: widen location + recency window
        location = state["request"].get("location", "")
        plan["location_query"] = location.split(",")[0].strip() if "," in location else ""
        plan["max_days_old"] = min(plan.get("max_days_old", 60) * 2, 365)

    return {"search_plan": plan, "retry_count": retry_count, "run_notes": run_notes}


# ---------------------------------------------------------------------------
# Step 5: structured brief
# ---------------------------------------------------------------------------

def _template_brief_from_facts(facts: dict, request: dict, fmt: dict) -> dict:
    """No-LLM fallback (rule #14's last resort): plain, honest wording built
    directly from the formatted facts. Used when the LLM is unavailable,
    returns malformed output twice in a row (primary + fallback model), or
    keeps inventing numbers not in the facts JSON."""
    from src.analysis import template_insight_texts

    top_skills = [s for s, _ in facts.get("top_skills", [])[:5]]
    return {
        "summary": (
            f"{fmt['postings_analysed']} relevant postings were analysed for {request.get('role', 'this role')} "
            f"in {request.get('location', 'this location')}, out of {fmt['open_jobs']} open jobs matching the search. "
            f"{fmt['salaried_postings']} of them disclose a real salary (median {fmt['median_salary']})."
        ),
        "insights": [{"key": k, "text": t} for k, t in template_insight_texts(fmt).items()],
        "recommended_job_title": request.get("role", ""),
        "recommended_salary_band": fmt["salary_band"],
        "recommended_top_skills": top_skills,
        "hiring_outlook_reason": "Rule-based proxy from volume, employer concentration, pay disclosure and recency; see run notes.",
    }


def write_brief(state: AgentState, llm: Any = None) -> dict:
    """Step 5. The LLM writes WORDING ONLY from the facts JSON that
    merge_analysis computed; every number quoted in that wording is
    validated against the facts and the whole call is retried once, then
    retried on FALLBACK_MODEL, then replaced by a no-LLM template — the run
    never crashes and never returns a fabricated number (rule #14/#9)."""
    from src.analysis import (
        INSIGHT_KEYS, confidence_tag, format_facts, insight_support,
        template_insight_texts, text_has_unauthorised_numbers,
    )
    from src.config import COUNTRY_CURRENCY, MissingAPIKeyError, get_llm as _get_llm

    facts = state["merged_analysis"]
    request = state["request"]
    run_notes = dict(state.get("run_notes", {}))
    wording: Optional[dict] = None

    # Pay is reported in the searched country's own currency (Adzuna does no
    # conversion); say so if the user asked for a different one.
    country = state.get("search_plan", {}).get("country_code", "")
    currency = COUNTRY_CURRENCY.get(country, "")
    wanted = (request.get("currency") or "").upper()
    if wanted and currency and wanted != currency:
        run_notes["assumptions"] = run_notes.get("assumptions", []) + [
            f"Requested currency {wanted}, but Adzuna reports pay in {currency}; no conversion was applied."
        ]
    # The model only ever sees these ready-formatted strings ("11.9%",
    # "INR 1,100,000 per year"), so the brief never shows raw ratios.
    fmt = format_facts(facts, currency)

    def _try_call(model) -> Optional[dict]:
        structured = model.with_structured_output(BriefWording)
        prompt = (
            "Write a concise, client-ready hiring-market brief using ONLY the facts below. "
            "Copy numbers, percentages, and currency amounts verbatim as written in Facts "
            "(keep %, currency code, commas, and 'per year'); never invent, convert, or "
            "introduce any other digits (for example say 'interquartile range' rather than '50%'). "
            f"Give exactly one insight per key, using these keys: {list(INSIGHT_KEYS)}. "
            f"Role: {request.get('role')!r}, location: {request.get('location')!r}.\n"
            f"Facts: {fmt}"
        )
        result: BriefWording = structured.invoke(prompt)
        run_notes["llm_calls"] = run_notes.get("llm_calls", 0) + 1
        candidate = result.model_dump()
        all_text = " ".join([
            candidate["summary"], candidate["hiring_outlook_reason"],
            *[i["text"] for i in candidate["insights"]],
        ])
        if text_has_unauthorised_numbers(all_text, facts):
            return None
        return candidate

    primary_model = llm if llm is not None else _get_llm()
    # Attempt 1: primary model. Attempt 2: retry primary once on transient/number
    # errors (skipped immediately on 429/auth errors). Attempt 3: fallback model
    # (e.g. Groq when GROQ_API_KEY is set). Then fall back to the code template.
    skip_primary_retry = False
    for idx, attempt_model in enumerate((primary_model, primary_model, "__fallback__")):
        if idx == 1 and skip_primary_retry:
            continue
        model = attempt_model
        if model == "__fallback__":
            try:
                model = _get_llm(use_fallback=True)
            except MissingAPIKeyError:
                break
        try:
            wording = _try_call(model)
        except Exception as exc:
            if idx == 0 and _is_quota_or_auth_error(exc):
                skip_primary_retry = True
            wording = None
        if wording is not None:
            break

    if wording is None:
        wording = _template_brief_from_facts(facts, request, fmt)
        run_notes["assumptions"] = run_notes.get("assumptions", []) + [
            "LLM brief wording was unavailable or failed validation twice; used the no-LLM template fallback."
        ]

    # Insights are keyed in CODE: one per INSIGHT_KEYS entry, so confidence,
    # n_postings and evidence are always stamped from the real postings. The
    # model only supplies the sentence; a key it skipped gets template text.
    model_text = {i["key"]: i["text"] for i in wording["insights"]}
    fallback_text = template_insight_texts(fmt)
    support = insight_support(facts, state.get("postings", []), state.get("posting_skills", {}))
    insights = []
    for key in INSIGHT_KEYS:
        s = support[key]
        insights.append({
            "key": key,
            "text": model_text.get(key) or fallback_text[key],
            "confidence": confidence_tag(s["n"], s["consistency"]),
            "n_postings": s["n"],
            "evidence_ids": [p["id"] for p in s["evidence"]],
            "evidence_urls": [p["url"] for p in s["evidence"]],
        })

    # Title, band and skills come from code, not the model: the title must be
    # the (clarified) role asked for, and the band/skills must match the facts.
    role = (request.get("role") or "").strip()
    job_title = " ".join(w if any(c.isupper() for c in w) else w.capitalize() for w in role.split())
    if request.get("seniority"):
        sen = " ".join(w if any(c.isupper() for c in w) else w.capitalize() for w in request["seniority"].strip().split())
        if not job_title.lower().startswith(sen.lower()):
            job_title = f"{sen} {job_title}".strip()

    brief = {
        "summary": wording["summary"],
        "insights": insights,
        "recommendations": {
            "job_title": job_title,
            "salary_band": fmt["salary_band"],
            "top_skills": [s for s, _ in facts.get("top_skills", [])[:5]],
        },
        "hiring_outlook": {
            "value": facts["hiring_outlook_value"],
            "reason": wording["hiring_outlook_reason"],
        },
        "run_notes": run_notes,
        # Differentiator: real-data-only ad-planning stats, carried straight
        # from the facts JSON — never passed through the LLM, so there is
        # nothing here for it to invent or get wrong.
        "ad_recommendations": facts.get("ad_recommendations", {}),
    }
    return {"brief": brief, "run_notes": run_notes}


def finalize(state: AgentState) -> dict:
    """Last node. Safety net: if something upstream left `brief` unset
    (shouldn't happen on the happy path, but edge cases are edge cases),
    emit an honest, explicitly Low-confidence brief rather than crash or
    return nothing."""
    if state.get("brief"):
        return {}
    run_notes = dict(state.get("run_notes", {}))
    return {
        "brief": {
            "summary": "No data could be gathered for this request.",
            "insights": [],
            "recommendations": {"job_title": state["request"].get("role", ""), "salary_band": "n/a", "top_skills": []},
            "hiring_outlook": {"value": "Hard to fill", "reason": "No postings were found to assess demand."},
            "run_notes": run_notes,
            "ad_recommendations": {},
        }
    }
