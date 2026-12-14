"""Shared test fixtures: a scripted fake LLM (no network, no real provider)
and canned postings. get_llm() is monkeypatched at its single source of
truth (src.config.get_llm), per the factory design that makes this possible
without ever importing a provider SDK in tests.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class _BoundToolsLLM:
    """Returned by ScriptedStructuredLLM.bind_tools(...). Mimics a real
    bind_tools()-bound chat model's .invoke(messages) -> AIMessage, popping
    pre-scripted AIMessage responses from the parent's own queue (separate
    from the with_structured_output queues, since this is a different
    calling convention — messages in, AIMessage with/without tool_calls out)."""

    def __init__(self, parent: "ScriptedStructuredLLM"):
        self._parent = parent

    def invoke(self, messages):
        with self._parent._lock:
            self._parent.calls.append(("bind_tools", messages))
            if not self._parent._tool_responses:
                raise AssertionError("ScriptedStructuredLLM has no queued tool-calling response")
            return self._parent._tool_responses.pop(0)


class _BoundStructuredLLM:
    """Thread-safe structured-output handle for a specific Pydantic schema."""

    def __init__(self, parent: "ScriptedStructuredLLM", schema_name: str):
        self._parent = parent
        self._schema_name = schema_name

    def invoke(self, prompt):
        return self._parent._invoke_schema(self._schema_name, prompt)


class ScriptedStructuredLLM:
    """Mimics `model.with_structured_output(Schema).invoke(prompt)` and
    `model.bind_tools([...]).invoke(messages)`.

    Structured-output responses are queued PER SCHEMA (keyed by class name),
    not in one global sequence — nodes call different schemas in an order
    that's an implementation detail (e.g. how many posting-extraction
    batches one fetch needs), so scripting "the 3rd call returns X" would be
    brittle. Instead: `llm.queue(ClarifyingQuestions, [...])` and each
    with_structured_output(ClarifyingQuestions).invoke(...) pops the next
    one from that schema's own queue.

    Tool-calling responses are queued separately via `queue_tool_responses`
    (a list of AIMessage, each optionally carrying .tool_calls) — see
    `_BoundToolsLLM`.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._queues: dict[str, list] = {}
        self._raise_on: dict[str, Exception] = {}
        self._tool_responses: list = []
        self.calls: list[tuple[str, str]] = []  # (schema_name, prompt)
        self._bound_schema_name: str | None = None

    def queue(self, schema, responses: list):
        with self._lock:
            self._queues.setdefault(schema.__name__, []).extend(responses)
        return self

    def raise_next(self, schema, exc: Exception):
        with self._lock:
            self._raise_on[schema.__name__] = exc
        return self

    def queue_tool_responses(self, responses: list):
        with self._lock:
            self._tool_responses.extend(responses)
        return self

    def bind_tools(self, tools):
        return _BoundToolsLLM(self)

    def with_structured_output(self, schema, **kwargs):
        self._bound_schema_name = schema.__name__
        return _BoundStructuredLLM(self, schema.__name__)

    def _invoke_schema(self, name: str | None, prompt):
        with self._lock:
            self.calls.append((name, prompt))
            if name in self._raise_on:
                exc = self._raise_on.pop(name)
                raise exc
            queue = self._queues.get(name, [])
            if not queue:
                raise AssertionError(f"ScriptedStructuredLLM has no queued response for {name}")
            return queue.pop(0)

    def invoke(self, prompt):
        return self._invoke_schema(self._bound_schema_name, prompt)


def make_posting(i: int, salary_predicted: bool = False, days_old: int = 5, company: str = None,
                  salary_min=800000, salary_max=1200000) -> dict:
    from datetime import datetime, timedelta, timezone
    created = (datetime.now(timezone.utc) - timedelta(days=days_old)).isoformat()
    return {
        "id": f"p{i}",
        "title": "Data Analyst",
        # distinct company per posting by default: identical (title, company,
        # location) triples would legitimately collapse under the
        # same-triple dedupe pass, which is correct for real re-posted ads
        # but wrong for a fixture meant to represent N distinct postings.
        "company": company or f"Company {i}",
        "location": "Bangalore, India",
        "url": f"https://example.com/{i}",
        "description": "Analyse data using SQL and Python.",
        "created": created,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": salary_predicted,
        "salary_period": "annual",
        "country": "in",
    }


class FakeToolMessage:
    """Stands in for the real ToolMessage returned by
    `adzuna_search.invoke(tool_call)` — just the two attributes production
    code (nodes._tool_calling_fetch) actually reads."""
    def __init__(self, content, artifact):
        self.content = content
        self.artifact = artifact


def make_fake_adzuna_tool(postings: list[dict], total_count: int = 500):
    """A stand-in for the whole `adzuna_search` tool object, used via
    `monkeypatch.setattr("src.tools.adzuna_search", ...)`. Ignores the
    tool_call's args (title/page/etc) and always returns the given
    postings — enough to test the surrounding graph logic without needing
    the model's exact tool-call arguments to matter."""
    class FakeTool:
        def invoke(self, tool_call):
            summary = f"Fetched {len(postings)} postings. Adzuna reports {total_count} total open matches."
            return FakeToolMessage(content=summary, artifact={"postings": postings, "total_count": total_count})
    return FakeTool()


def queue_simple_fetch(monkeypatch, llm, postings: list[dict], total_count: int = 500, n_rounds: int = 1):
    """Patches adzuna_search and scripts _tool_calling_fetch's SINGLE-TURN
    call (see its docstring: real Gemini models don't support a second
    bind_tools turn reliably, so this is one model.invoke() per
    fetch_postings call, not a multi-turn loop) for n_rounds separate
    fetch_postings node calls (1 per initial fetch + each broaden retry):
    each round gets exactly one AIMessage making one tool call."""
    from langchain_core.messages import AIMessage

    monkeypatch.setattr("src.tools.adzuna_search", make_fake_adzuna_tool(postings, total_count))
    for _ in range(n_rounds):
        llm.queue_tool_responses([
            AIMessage(content="", tool_calls=[{
                "name": "adzuna_search", "args": {}, "id": "call_1", "type": "tool_call",
            }]),
        ])


def make_extraction(postings: list[dict], relevant: bool = True, skills=None):
    from src.schemas import PostingExtraction, PostingExtractionBatch
    skills = skills or ["Python", "SQL"]
    return PostingExtractionBatch(extractions=[
        PostingExtraction(posting_id=p["id"], is_relevant=relevant, skills=skills) for p in postings
    ])


@pytest.fixture
def many_postings():
    return [make_posting(i) for i in range(35)]


@pytest.fixture
def few_postings():
    return [make_posting(i) for i in range(5)]


def pytest_collection_modifyitems(config, items):
    """Keep default `pytest` strictly offline: skip @pytest.mark.live tests
    unless the caller explicitly opted in via `-m live`."""
    markexpr = (config.option.markexpr or "").strip()
    if "live" in markexpr and "not live" not in markexpr:
        return
    skip_live = pytest.mark.skip(reason="opt-in live smoke test; run with: pytest -m live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
