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

from concurrent.futures import ThreadPoolExecutor
import os
import re
from typing import Any, Optional

from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from src.config import COUNTRY_CURRENCY, FX_RATES_AS_OF, USD_EXCHANGE_RATES, map_location_to_country, query_location
from src.schemas import (
    AnswerAssessment, BriefWording, ClarifyingQuestions, PostingExtractionBatch, RoleSynonyms, ValidatedBrief,
)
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


def _extract_tokens(obj: Any) -> int:
    meta = getattr(obj, "usage_metadata", None)
    if isinstance(meta, dict) and isinstance(meta.get("total_tokens"), int):
        return meta["total_tokens"]
    return 0


def _invoke_structured(model: Any, schema: Any, prompt: str) -> tuple[Any, int]:
    """Invoke `with_structured_output(schema, include_raw=True)` when supported
    so `llm_tokens` captures real provider token usage instead of 0, falling
    back cleanly to plain `with_structured_output(schema)` on test doubles."""
    try:
        bound = model.with_structured_output(schema, include_raw=True)
    except TypeError:
        res = model.with_structured_output(schema).invoke(prompt)
        return res, _extract_tokens(res)
    out = bound.invoke(prompt)
    if isinstance(out, dict) and "parsed" in out:
        parsed = out.get("parsed")
        if parsed is None and out.get("parsing_error") is not None:
            raise out["parsing_error"]
        return parsed, _extract_tokens(out.get("raw"))
    return out, _extract_tokens(out)


def _invoke_with_fallback(call_fn, llm: Any = None, run_notes: Optional[dict] = None):
    """Execute `call_fn(model)` on primary `get_llm()`, retrying once on
    transient errors and automatically failing over to `get_llm(use_fallback=True)`
    (for example Groq when Gemini quota is exhausted)."""
    from src.config import MissingAPIKeyError, get_llm as _get_llm

    def _unpack_and_record(out):
        tokens = 0
        val = out
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], int):
            val, tokens = out
        else:
            tokens = _extract_tokens(out)
        if val is None:
            return None
        if run_notes is not None:
            run_notes["llm_calls"] = run_notes.get("llm_calls", 0) + 1
            run_notes["llm_tokens"] = run_notes.get("llm_tokens", 0) + tokens
        return val

    primary: Any = None
    last_exc: Optional[Exception] = None
    if llm is not None:
        primary = llm
    else:
        try:
            primary = _get_llm()
        except MissingAPIKeyError as exc:
            last_exc = exc

    if primary is not None:
        for _ in range(2):
            try:
                val = _unpack_and_record(call_fn(primary))
                if val is not None:
                    return val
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
            val = _unpack_and_record(call_fn(fallback))
            if val is not None:
                return val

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
    No-op if no store is configured or currency is unset/unrecognised."""
    if store is None:
        return {}
    currency = (state["request"].get("currency") or "").strip().upper()
    if not currency or currency not in USD_EXCHANGE_RATES:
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
    run_notes = dict(state.get("run_notes", {}))
    loc = request.get("location", "")
    mapped_cc = map_location_to_country(loc)
    country_hint = (
        f" Note: location={loc!r} is NOT in our supported country map yet; mark "
        "is_clear=False and ask which country it is in (answer as 'City, Country')."
        if mapped_cc is None else ""
    )
    prompt = (
        "A hiring request was given with role={role!r} and location={location!r}. "
        "A specific job title plus a specific city/metro in a supported country is CLEAR "
        "(set is_clear=True and do NOT ask about seniority, salary, or remote work). "
        "Mark is_clear=False ONLY if the role is a broad single-word umbrella noun "
        "(e.g. 'Engineer', 'Analyst', 'Designer', 'Consultant', 'Manager', 'Developer', 'Specialist') "
        "or the location is an entire state/country or unmapped place. "
        "When unclear, ask AT MOST ONE question about the role specialty (if the role is broad) "
        "and AT MOST ONE question about the target city (if the location is broad) - NEVER ask "
        "two redundant location questions such as city and province separately.{hint}"
    ).format(role=request.get("role", ""), location=loc, hint=country_hint)
    result: ClarifyingQuestions = _invoke_with_fallback(
        lambda m: _invoke_structured(m, ClarifyingQuestions, prompt), llm, run_notes
    )
    questions = [] if result.is_clear else list(result.questions)[:3]
    return {"clarifying_questions": questions, "run_notes": run_notes}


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
    run_notes = dict(state.get("run_notes", {}))
    prior_q = run_notes.get("questions_asked", [])
    prior_a = run_notes.get("answers_given", [])
    history_text = f" Earlier Q&A: {list(zip(prior_q, prior_a))}." if prior_q else ""
    prompt = (
        f"Original request: role={request.get('role')!r}, location={request.get('location')!r}.{history_text} "
        f"Clarifying questions asked this round: {state.get('clarifying_questions')}. "
        f"User answered: {answers}. This is clarify round {rounds} of {MAX_CLARIFY_ROUNDS}. "
        "Decide if the answers are still too vague to search a jobs API on. "
        "Populate resolved_role with a concise, standard 2-3 word job-board title (e.g. "
        "'Management Consultant', 'IT Consultant', 'Software Engineer' - never join two "
        "titles with '&' or '/'), and populate resolved_location with the updated specific "
        "city/region (empty string only if unchanged)."
    )
    result: AnswerAssessment = _invoke_with_fallback(
        lambda m: _invoke_structured(m, AnswerAssessment, prompt), llm, run_notes
    )

    # Apply clarified role/location back into state['request'].
    new_request = dict(request)
    if result.resolved_role.strip():
        new_request["role"] = result.resolved_role.strip()
    if result.resolved_location.strip():
        new_request["location"] = result.resolved_location.strip()

    run_notes["questions_asked"] = prior_q + state.get("clarifying_questions", [])
    run_notes["answers_given"] = prior_a + answers
    run_notes["clarify_rounds_used"] = rounds

    still_vague = result.is_vague and rounds < MAX_CLARIFY_ROUNDS
    if result.is_vague and rounds >= MAX_CLARIFY_ROUNDS:
        # Out of rounds: proceed anyway with a stated assumption, never loop forever.
        assumption = result.assumption_if_proceeding.strip() or (
            f"Clarifying answers remained broad after {rounds} rounds; proceeded using "
            f"role={new_request.get('role')!r} and location={new_request.get('location')!r}."
        )
        run_notes["assumptions"] = run_notes.get("assumptions", []) + [assumption]
        return {
            "request": new_request,
            "clarify_rounds": rounds,
            "clarifying_questions": [],
            "run_notes": run_notes,
        }
    if still_vague:
        follow_ups = list(result.follow_up_questions)[:3] or [
            "Please specify the exact job title and city/country to search."
        ]
        return {
            "request": new_request,
            "clarify_rounds": rounds,
            "clarifying_questions": follow_ups,
            "run_notes": run_notes,
        }
    # Clear now.
    return {"request": new_request, "clarify_rounds": rounds, "clarifying_questions": [], "run_notes": run_notes}


def route_after_validate(state: AgentState) -> str:
    """Re-ask once (round < max) if still vague, else proceed to plan_search."""
    return "clarify" if state.get("clarifying_questions") else "plan_search"


def _expand_compound_role(role: str) -> list[str]:
    """Split compound user titles like 'Management & IT Strategy Consultant' or
    'UI/UX Designer' into clean 2-3 word job-board queries ('Management Consultant',
    'IT Strategy Consultant', 'UI Designer', 'UX Designer') so Adzuna's literal
    AND matching does not return 0 results on '&' or '/' compounds."""
    cleaned = role.strip()
    if not cleaned:
        return []
    if not re.search(r"\s*(?:&|/|\band\b)\s*", cleaned, flags=re.IGNORECASE):
        return [cleaned]
    words = cleaned.split()
    head_noun = words[-1]
    parts = [p.strip() for p in re.split(r"\s*(?:&|/|\band\b)\s*", cleaned, flags=re.IGNORECASE) if p.strip()]
    expanded: list[str] = []
    for idx, part in enumerate(parts):
        if idx < len(parts) - 1 and not part.lower().endswith(head_noun.lower()):
            expanded.append(f"{part} {head_noun}".strip())
        else:
            expanded.append(part)
    return list(dict.fromkeys(expanded))


def plan_search(state: AgentState) -> dict:
    """Step 3a. Draft the initial search plan from the clarified request,
    splitting any '&'/'/' compound roles and seeding built-in synonyms so the
    bound model has clean, high-recall title variants on turn 1."""
    request = state["request"]
    role = request.get("role", "").strip()
    seniority = request.get("seniority")
    country_code = map_location_to_country(request.get("location", ""))
    if country_code is None:
        country_code = ""

    base_roles = _expand_compound_role(role)
    title_variants: list[str] = []
    for base in base_roles:
        if seniority and base:
            title_variants.append(f"{seniority} {base}".strip())
        if base:
            title_variants.append(base)
            for syn in _BUILTIN_ROLE_SYNONYMS.get(base.lower(), [])[:2]:
                if syn not in title_variants:
                    title_variants.append(syn)
    title_variants = list(dict.fromkeys(title_variants))[:4] or [role]

    return {
        "search_plan": {
            "title_variants": title_variants,
            "location_query": query_location(request.get("location", "")),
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


def _extract_relevance_and_skills(
    postings: list[dict],
    role: str,
    llm: Any = None,
    seniority: Optional[str] = None,
    remote: Optional[bool] = None,
    run_notes: Optional[dict] = None,
) -> dict[str, Any]:
    """Batched LLM call: for each posting, is it actually relevant to `role`
    (respecting requested seniority and work arrangement), and what concrete
    skills does its description mention. Multi-batch fetches (>batch_size())
    run concurrently via ThreadPoolExecutor(max_workers=4), with automatic
    15-item sub-chunk splitting if a free-tier fallback hits a TPM limit.
    Returns {posting_id: PostingExtraction}."""
    from src.config import batch_size

    if not postings:
        return {}

    arrangement = "any" if remote is None else ("remote" if remote else "on-site/hybrid")
    sen_clause = f" Requested seniority: {seniority!r} (reject clearly mismatched levels such as internships when Senior is asked)." if seniority else ""
    rem_clause = f" Work arrangement: {arrangement} (reject explicitly contradictory postings)." if remote is not None else ""

    def _build_prompt(items: list[dict]) -> str:
        return (
            f"Target role: {role!r}.{sen_clause}{rem_clause} "
            "For each posting below, set is_relevant=true ONLY if the job genuinely "
            "matches this function (reject unrelated domains or mismatched seniority). "
            "In skills, list ONLY specific technical tools, languages, methods, or domain "
            "competencies the CANDIDATE is asked to use or possess (e.g. 'SQL', 'Python', "
            "'Tableau', 'Kubernetes', 'Financial Modelling'). "
            "Ignore the employer's marketing description of itself, its products, industry, "
            "or team (e.g. 'We are an AI-native platform' or 'leading cloud company' does "
            "NOT make 'AI' or 'Cloud' a candidate skill). "
            "Do NOT list the job family itself ('Analytics', 'Data Analytics', 'Software', "
            "'Engineering') or vague soft traits. Use concise canonical names, and return "
            "an empty list if no concrete candidate skills are stated.\n\n"
            + "\n".join(f"- id={p['id']!r} title={p['title']!r} description={p.get('description', '')!r}" for p in items)
        )

    def _run_chunk(chunk: list[dict]) -> tuple[list[Any], int, int]:
        local_notes: dict[str, int] = {"llm_calls": 0, "llm_tokens": 0}
        try:
            prompt = _build_prompt(chunk)
            result: PostingExtractionBatch = _invoke_with_fallback(
                lambda m, p=prompt: _invoke_structured(m, PostingExtractionBatch, p), llm, local_notes
            )
            return list(result.extractions), local_notes["llm_calls"], local_notes["llm_tokens"]
        except Exception as exc:
            # Free-tier fallback models (e.g. Groq 8k TPM) can reject a 50-item
            # batch on token size; retry in smaller 15-item slices before raising.
            if len(chunk) <= 15 or not any(t in str(exc).lower() for t in ("413", "429", "tokens", "too large", "rate_limit")):
                raise
            items_out: list[Any] = []
            for sub in _chunk(chunk, 15):
                sub_prompt = _build_prompt(sub)
                sub_res: PostingExtractionBatch = _invoke_with_fallback(
                    lambda m, p=sub_prompt: _invoke_structured(m, PostingExtractionBatch, p), llm, local_notes
                )
                items_out.extend(sub_res.extractions)
            return items_out, local_notes["llm_calls"], local_notes["llm_tokens"]

    # Groq free-tier models enforce an 8k tokens-per-minute (TPM) window, so
    # serialize 25-item extraction chunks on Groq instead of firing 4 chunks at
    # once into the same 60-second TPM bucket.
    provider = (os.environ.get("LLM_PROVIDER") or "gemini").lower()
    is_groq = llm is None and provider == "groq"
    extract_chunk_size = min(batch_size(), 25) if is_groq else batch_size()
    chunks = [c for c in _chunk(postings, extract_chunk_size) if c]
    out: dict[str, Any] = {}
    if len(chunks) == 1 or is_groq:
        chunk_results = [_run_chunk(c) for c in chunks]
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
            chunk_results = list(pool.map(_run_chunk, chunks))

    for extractions, calls, tokens in chunk_results:
        if run_notes is not None:
            run_notes["llm_calls"] = run_notes.get("llm_calls", 0) + calls
            run_notes["llm_tokens"] = run_notes.get("llm_tokens", 0) + tokens
        for item in extractions:
            out[item.posting_id] = item
    return out


MAX_TOOL_CALLS_PER_FETCH = 6


def _tool_calling_fetch(plan: dict, llm: Any = None, run_notes: Optional[dict] = None) -> tuple[list[dict], int, list[str]]:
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

    from src.config import MissingAPIKeyError
    from src.tools import adzuna_search, redact_secrets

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
        lambda m: m.bind_tools([adzuna_search]).invoke(messages), llm, run_notes
    )
    tool_calls = (getattr(response, "tool_calls", None) or [])[:MAX_TOOL_CALLS_PER_FETCH]
    plan_cc = plan.get("country_code", "")
    if not tool_calls and plan_cc and plan.get("title_variants"):
        tool_calls = [
            {"name": "adzuna_search", "args": {"title": t}, "id": f"plan_{i}", "type": "tool_call"}
            for i, t in enumerate(plan["title_variants"][:MAX_TOOL_CALLS_PER_FETCH])
            if t
        ]
        if tool_calls and run_notes is not None:
            run_notes["assumptions"] = run_notes.get("assumptions", []) + [
                "Model emitted no tool call; executed the drafted search plan directly."
            ]
    for raw_call in tool_calls:
        # Clamp country_code, location, recency, and page bounds to the search
        # plan so a hallucinated tool call cannot search a different city/role.
        tool_call = dict(raw_call)
        args = dict(tool_call.get("args") or {})
        if plan_cc:
            args["country_code"] = plan_cc
        variants = plan.get("title_variants") or [""]
        allowed_lower = {v.lower(): v for v in variants if v}
        chosen_title = str(args.get("title") or "").strip()
        if not chosen_title or (allowed_lower and chosen_title.lower() not in allowed_lower):
            args["title"] = variants[0]
        args["location"] = plan.get("location_query", "")
        args["max_days_old"] = int(plan.get("max_days_old", 60))
        try:
            raw_page = int(args.get("page", 1))
        except (TypeError, ValueError):
            raw_page = 1
        args["page"] = min(max(raw_page, 1), 5)
        args["results_per_page"] = min(max(int(args.get("results_per_page", 50) or 50), 1), 50)
        tool_call["args"] = args
        try:
            tool_message = adzuna_search.invoke(tool_call)
        except MissingAPIKeyError:
            raise
        except Exception as exc:  # jobs API down/misconfigured: record redacted error
            safe_err = redact_secrets(str(exc))
            safe_args = {k: v for k, v in args.items() if k in ("title", "country_code", "location", "page")}
            errors.append(f"Fetch call {safe_args} failed ({safe_err}); continuing with available postings.")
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
        note = (
            f"Location {state['request'].get('location')!r} is not in our supported "
            "country map; no postings could be fetched."
        )
        existing_notes = run_notes.get("assumptions", [])
        if note not in existing_notes:
            run_notes["assumptions"] = existing_notes + [note]
        return {"postings": [], "run_notes": run_notes}

    new_postings, open_jobs_count_this_round, fetch_errors = _tool_calling_fetch(plan, llm, run_notes)
    if fetch_errors and not new_postings and not state.get("postings"):
        raise RuntimeError(f"Jobs API unavailable: {fetch_errors[0]}")
    if fetch_errors:
        run_notes["assumptions"] = run_notes.get("assumptions", []) + fetch_errors
    # Keep the local market's open_jobs_count once established so Retry 2's
    # regional/country-wide widening (e.g. Jaipur -> all India) does not
    # overwrite the city's open-job count with a national 15,000+ figure.
    prev_open = run_notes.get("open_jobs_count", 0)
    location_widened = state.get("retry_count", 0) >= 2
    if location_widened and prev_open > 0:
        open_jobs_count = prev_open
    else:
        open_jobs_count = max(prev_open, open_jobs_count_this_round)

    # Cross-round dedupe: combine existing postings first so a re-posted ad
    # returned under a new ID on retry 1 or 2 still collapses on (title, company, location).
    existing_postings = state.get("postings", [])
    already_ids = {p.get("id") for p in existing_postings}
    combined_deduped = dedupe_postings(existing_postings + new_postings)
    deduped_new = [p for p in combined_deduped if p.get("id") not in already_ids]

    req = state["request"]
    extractions = _extract_relevance_and_skills(
        deduped_new,
        req.get("role", ""),
        llm,
        seniority=req.get("seniority"),
        remote=req.get("remote"),
        run_notes=run_notes,
    )
    relevant_new = [p for p in deduped_new if extractions.get(p["id"], None) and extractions[p["id"]].is_relevant]
    valid_relevant_ids = {p["id"] for p in relevant_new}
    new_skills = {pid: ext.skills for pid, ext in extractions.items() if pid in valid_relevant_ids}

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
    has_country = bool(state.get("search_plan", {}).get("country_code"))
    enough = len(postings) >= threshold
    retries_left = state.get("retry_count", 0) < MAX_RETRIES
    if has_country and not enough and retries_left:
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
    """One Send-fanned-out batch worker. Receives ONLY its own slice payload
    (Send replaces, not merges, the state a worker sees) and passes its slice
    to merge_analysis via the `operator.add` reducer on `analysis_batches` so
    exact global quartiles, 1.5x IQR bounds, and cross-employer skill checks
    run once over the recombined dataset."""
    return {"analysis_batches": [{
        "postings": state["batch_postings"],
        "skills": state["batch_skills"],
    }]}


def merge_analysis(state: AgentState) -> dict:
    """Join node after the Send fan-out. Combines all batch payloads and runs
    the global quartiles, 1.5x IQR filter, and 2-employer skill check in one
    authoritative pass via analysis.build_facts (all numbers code-computed)."""
    from src.analysis import build_facts, convert_facts_currency
    from src.config import fx_multiplier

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

    country = state.get("search_plan", {}).get("country_code", "")
    native_ccy = COUNTRY_CURRENCY.get(country, "")
    wanted_ccy = (state.get("request", {}).get("currency") or "").strip().upper()
    if wanted_ccy and native_ccy and wanted_ccy != native_ccy:
        rate = fx_multiplier(native_ccy, wanted_ccy)
        if rate is not None:
            facts = convert_facts_currency(facts, native_ccy, wanted_ccy, rate)
            inv = 1.0 / rate if rate else 0.0
            fx_note = (
                f"Converted compensation from native {native_ccy} to requested {wanted_ccy} "
                f"using static reference rate as of {FX_RATES_AS_OF} (1 {wanted_ccy} ≈ {inv:,.2f} {native_ccy})."
            )
        else:
            facts["currency"] = native_ccy
            fx_note = f"Requested currency {wanted_ccy} is not in the static FX table; reported pay in native {native_ccy}."
        if fx_note not in run_notes.get("assumptions", []):
            run_notes["assumptions"] = run_notes.get("assumptions", []) + [fx_note]
    elif native_ccy:
        facts["currency"] = native_ccy

    if facts.get("n_salary_outliers_excluded", 0) > 0:
        note = f"Excluded {facts['n_salary_outliers_excluded']} non-predicted salary outlier(s) outside plausibility/1.5x IQR bounds."
        if note not in run_notes.get("assumptions", []):
            run_notes["assumptions"] = run_notes.get("assumptions", []) + [note]
    return {"merged_analysis": facts, "run_notes": run_notes}


_BUILTIN_ROLE_SYNONYMS: dict[str, list[str]] = {
    "engineer": ["developer", "programmer"],
    "software engineer": ["software developer", "backend engineer"],
    "data analyst": ["business analyst", "analytics associate"],
    "data scientist": ["machine learning engineer", "applied scientist"],
    "product manager": ["product owner", "technical product manager"],
    "devops engineer": ["site reliability engineer", "platform engineer"],
}


def broaden_search(state: AgentState, llm: Any = None) -> dict:
    """Retry 1: drop seniority and add title synonyms (via built-in table or a
    small RoleSynonyms structured call for unseen roles). Retry 2: widen
    'City, Region' to 'Region' (or country-wide if single-part) and double
    max_days_old up to 365. Every broadening step is recorded in run_notes."""
    plan = dict(state["search_plan"])
    retry_count = state.get("retry_count", 0) + 1
    run_notes = dict(state.get("run_notes", {}))
    run_notes["retries_used"] = retry_count
    run_notes["broadened"] = True

    role = state["request"].get("role", "").strip()
    if retry_count == 1:
        synonyms = list(_BUILTIN_ROLE_SYNONYMS.get(role.lower(), []))
        if not synonyms and role:
            try:
                syn_prompt = (
                    f"Give 2-3 close job-board title synonyms for {role!r} "
                    "(exclude seniority prefixes; return concise titles only)."
                )
                syn_res: RoleSynonyms = _invoke_with_fallback(
                    lambda m: _invoke_structured(m, RoleSynonyms, syn_prompt), llm, run_notes
                )
                synonyms = [s.strip() for s in syn_res.synonyms if s.strip()][:3]
            except Exception:
                # Fall back to safe suffix/token expansion when offline or unqueued in unit tests.
                synonyms = [f"{role} Specialist"] if " " not in role else [role.split()[-1]]
        # Drop seniority-prefixed variants from initial plan and deduplicate preserving order.
        plan["title_variants"] = list(dict.fromkeys(v for v in [role, *synonyms] if v))
        variants_label = ", ".join(plan["title_variants"])
        note = (
            f"Retry 1 broadened title variants to {variants_label} "
            "(seniority dropped from search query; still applied in relevance screening)."
        )
    else:
        location = state["request"].get("location", "")
        parts = [p.strip() for p in query_location(location).split(",") if p.strip()]
        # 'Austin, Texas' -> 'Texas' (broader region); 'Bangalore, India' -> '' (whole country).
        widened_loc = parts[1] if len(parts) > 1 else ""
        plan["location_query"] = widened_loc
        plan["max_days_old"] = min(plan.get("max_days_old", 60) * 2, 365)
        target_desc = repr(widened_loc) if widened_loc else f"country-wide ({plan.get('country_code', '').upper()})"
        note = (
            f"Retry 2 widened location from {location!r} to {target_desc} "
            f"and extended recency window to {plan['max_days_old']} days."
        )

    run_notes["assumptions"] = run_notes.get("assumptions", []) + [note]
    return {"search_plan": plan, "retry_count": retry_count, "run_notes": run_notes}


# ---------------------------------------------------------------------------
# Step 5: structured brief
# ---------------------------------------------------------------------------

def _template_brief_from_facts(facts: dict, request: dict, fmt: dict) -> dict:
    """No-LLM fallback (rule #14's last resort): plain, honest wording built
    directly from the formatted facts. Used when the LLM is unavailable,
    returns malformed output twice in a row (primary + fallback model), or
    keeps inventing numbers not in the facts JSON."""
    from src.analysis import outlook_reason, template_insight_texts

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
        "hiring_outlook_reason": outlook_reason(facts, fmt),
    }


def write_brief(state: AgentState, llm: Any = None) -> dict:
    """Step 5. The LLM writes WORDING ONLY from the facts JSON that
    merge_analysis computed; every number quoted in that wording is
    validated against the facts and the whole call is retried once, then
    retried on FALLBACK_MODEL, then replaced by a no-LLM template — the run
    never crashes and never returns a fabricated number (rule #14/#9)."""
    from src.analysis import (
        INSIGHT_KEYS, confidence_tag, format_facts, insight_support,
        outlook_reason, template_insight_texts, text_has_unauthorised_numbers,
    )
    from src.config import COUNTRY_CURRENCY, MissingAPIKeyError, get_llm as _get_llm, relevant_postings_threshold

    facts = state["merged_analysis"]
    request = state["request"]
    run_notes = dict(state.get("run_notes", {}))
    wording: Optional[dict] = None

    def _add_note(note: str) -> None:
        existing = run_notes.get("assumptions", [])
        if note not in existing:
            run_notes["assumptions"] = existing + [note]

    # Pay currency: use the converted currency stamped on facts (if user asked
    # for GBP/USD/etc.), else fall back to the searched country's native currency.
    plan = state.get("search_plan", {})
    country = plan.get("country_code", "")
    currency = facts.get("currency") or COUNTRY_CURRENCY.get(country, "")
    if country:
        _add_note(f"Search window covered postings up to {plan.get('max_days_old', 60)} days old in Adzuna ({country.upper()}).")
    if facts.get("n_salary_predicted", 0) > 0:
        _add_note(
            f"Excluded {facts['n_salary_predicted']} Adzuna ML-predicted salary estimate(s) from compensation benchmarks."
        )
    threshold = relevant_postings_threshold()
    if 0 < facts["n_postings"] < threshold:
        _add_note(
            f"Thin sample ({facts['n_postings']} relevant postings, below the {threshold}-posting target); treat benchmarks as directional."
        )
    if request.get("seniority"):
        _add_note(f"Applied seniority filter {request['seniority']!r} during relevance screening.")
    if request.get("remote") is not None:
        _add_note(f"Applied work-arrangement filter ({'remote' if request['remote'] else 'on-site/hybrid'}) during relevance screening.")

    if facts.get("n_postings", 0) > 0:
        n_sk = facts.get("n_postings_with_skills", facts["n_postings"])
        if n_sk < facts["n_postings"]:
            _add_note(
                f"{n_sk} of {facts['n_postings']} analysed postings contained extractable candidate skills in their snippet."
            )
    dropped_single = facts.get("single_employer_skills_dropped") or []
    if dropped_single:
        dropped_desc = ", ".join(f"{s} ({c})" for s, c in dropped_single)
        _add_note(f"Excluded single-employer skills from lead ranking (require 2+ employers): {dropped_desc}.")

    # The model only ever sees these ready-formatted strings ("11.9%",
    # "INR 1,100,000 per year"), so the brief never shows raw ratios.
    fmt = format_facts(facts, currency)
    thin_hint = (
        f" Mention clearly in the summary that the sample is thin ({facts['n_postings']} relevant postings)."
        if 0 < facts["n_postings"] < threshold else ""
    )
    low_pay_hint = (
        f" Note that compensation rests on only {facts['n_salaried_non_predicted']} salaried postings (low-confidence directional band)."
        if 0 < facts.get("n_salaried_non_predicted", 0) < 10 else ""
    )

    def _try_call(model) -> Optional[dict]:
        prompt = (
            "Write a concise, factual hiring-market brief using ONLY the facts below. "
            "Copy numbers, percentages, and currency amounts verbatim as written in Facts "
            "(keep %, currency code, commas, and 'per year'); never invent, convert, or "
            "introduce any other digits (for example say 'interquartile range' rather than '50%'). "
            "Do NOT use unsupported hype adjectives ('strong', 'healthy', 'rapid', 'booming'); "
            "state the measured figures plainly, and write '{postings_analysed} relevant postings "
            "analysed out of {open_jobs} open market matches' rather than 'jobs across postings'. "
            "In the skills insight, name the top skills in exact order from Facts['top_skills']. "
            f"Give exactly one insight per key, using these keys: {list(INSIGHT_KEYS)}.{thin_hint}{low_pay_hint} "
            f"Role: {request.get('role')!r}, location: {request.get('location')!r}.\n"
            f"Facts: {fmt}"
        )
        result, tokens = _invoke_structured(model, BriefWording, prompt)
        run_notes["llm_calls"] = run_notes.get("llm_calls", 0) + 1
        run_notes["llm_tokens"] = run_notes.get("llm_tokens", 0) + tokens
        candidate = result.model_dump()
        all_text = " ".join([
            candidate["summary"],
            *[i["text"] for i in candidate["insights"]],
        ])
        if text_has_unauthorised_numbers(all_text, facts):
            return None
        return candidate

    primary_model: Any = None
    if llm is not None:
        primary_model = llm
    else:
        try:
            primary_model = _get_llm()
        except MissingAPIKeyError:
            # If GROQ_API_KEY / FALLBACK_PROVIDER is configured, try fallback
            # before failing; otherwise preserve MissingAPIKeyError for clear UI/CLI messaging.
            try:
                _get_llm(use_fallback=True)
            except MissingAPIKeyError:
                raise

    # Attempt 1: primary model. Attempt 2: retry primary once on transient/number
    # errors (skipped immediately on 429/auth errors or missing primary key).
    # Attempt 3: fallback model (e.g. Groq when GROQ_API_KEY is set). Then code template.
    skip_primary_retry = primary_model is None
    for idx, attempt_model in enumerate((primary_model, primary_model, "__fallback__")):
        if attempt_model is None:
            continue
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

    if run_notes.get("retries_used", 0) >= 2:
        where = plan.get("location_query") or f"all of {country.upper()}"
        wording["summary"] = (
            f"Caution: too few local postings were found, so the figures below cover {where} "
            f"rather than only {request.get('location', 'the requested city')}. "
            + wording["summary"]
        )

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

    raw_brief = {
        "summary": wording["summary"],
        "insights": insights,
        "recommendations": {
            "job_title": job_title,
            "salary_band": fmt["salary_band"],
            "top_skills": [s for s, _ in facts.get("top_skills", [])[:5]],
        },
        "hiring_outlook": {
            "value": facts["hiring_outlook_value"],
            "reason": outlook_reason(facts, fmt),
        },
        "run_notes": run_notes,
        "ad_recommendations": facts.get("ad_recommendations", {}),
    }
    brief = ValidatedBrief.model_validate(raw_brief).model_dump()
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
