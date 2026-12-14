"""Unit tests for nodes._tool_calling_fetch — the real bind_tools LLM-driven
call (architecture rule #4). Single-turn-with-parallel-calls design (see the
function's docstring for why: a real Gemini model's thought_signature isn't
round-tripped correctly by langchain-google-genai across a second turn in a
bind_tools loop — found live, not something mocked tests could ever catch,
and the reason this isn't a multi-round loop). These tests cover the loop
mechanics directly: multiple tool calls in the one turn, the cap, and error
handling mid-batch.
"""
from __future__ import annotations

from langchain_core.messages import AIMessage

from src.nodes import MAX_TOOL_CALLS_PER_FETCH, _tool_calling_fetch
from tests.conftest import ScriptedStructuredLLM, make_fake_adzuna_tool, make_posting


def _tool_call(call_id="call_1", title="Data Analyst"):
    return {"name": "adzuna_search", "args": {"title": title}, "id": call_id, "type": "tool_call"}


def test_model_can_make_multiple_tool_calls_in_one_turn(monkeypatch):
    """The model decides to call the tool twice (e.g. two title variants)
    in a single turn — both must be executed and their postings merged."""
    postings = [make_posting(i, company=f"Co {i}") for i in range(5)]
    monkeypatch.setattr("src.tools.adzuna_search", make_fake_adzuna_tool(postings, total_count=100))

    llm = ScriptedStructuredLLM()
    llm.queue_tool_responses([
        AIMessage(content="", tool_calls=[_tool_call("call_1", "Data Analyst"), _tool_call("call_2", "Analytics Associate")]),
    ])

    plan = {"title_variants": ["Data Analyst", "Analytics Associate"], "location_query": "Bangalore", "country_code": "in", "max_days_old": 60, "target_count": 30}
    fetched_postings, open_jobs_count, errors = _tool_calling_fetch(plan, llm)

    assert len(fetched_postings) == 10  # same 5 postings returned per call, both calls executed
    assert open_jobs_count == 100
    assert errors == []
    assert len(llm._tool_responses) == 0  # exactly one invoke() happened, no second turn


def test_loop_falls_back_to_plan_if_model_makes_no_tool_calls(monkeypatch):
    """H3: if a model emits zero tool_calls despite a valid search plan, execute
    the drafted title_variants directly and record the assumption rather than
    returning 0 postings as 'Hard to fill'."""
    postings = [make_posting(0)]
    monkeypatch.setattr("src.tools.adzuna_search", make_fake_adzuna_tool(postings, total_count=12))
    llm = ScriptedStructuredLLM()
    llm.queue_tool_responses([AIMessage(content="I don't think this needs a search.")])
    plan = {"title_variants": ["Data Analyst"], "location_query": "Bangalore", "country_code": "in", "max_days_old": 60, "target_count": 30}
    notes: dict = {"assumptions": []}
    fetched, open_jobs_count, errors = _tool_calling_fetch(plan, llm, notes)
    assert len(fetched) == 1
    assert open_jobs_count == 12
    assert errors == []
    assert any("executed the drafted search plan directly" in a for a in notes["assumptions"])


def test_calls_are_capped_at_max_tool_calls_per_fetch(monkeypatch):
    """A model that emits more tool calls than the cap in its one turn is
    still bounded — only MAX_TOOL_CALLS_PER_FETCH are executed."""
    postings = [make_posting(0)]
    calls_made = {"n": 0}

    class CountingFakeTool:
        def invoke(self, tool_call):
            calls_made["n"] += 1
            return make_fake_adzuna_tool(postings, total_count=5).invoke(tool_call)
    monkeypatch.setattr("src.tools.adzuna_search", CountingFakeTool())

    llm = ScriptedStructuredLLM()
    llm.queue_tool_responses([
        AIMessage(content="", tool_calls=[_tool_call(f"call_{i}") for i in range(MAX_TOOL_CALLS_PER_FETCH + 5)]),
    ])

    plan = {"title_variants": ["x"], "location_query": "y", "country_code": "in", "max_days_old": 60, "target_count": 30}
    _tool_calling_fetch(plan, llm)
    assert calls_made["n"] == MAX_TOOL_CALLS_PER_FETCH  # not all 11 requested calls, only the cap


def test_one_failing_call_does_not_block_the_others(monkeypatch):
    """If one of several tool calls in the batch errors (e.g. a transient
    Adzuna failure), the others still get processed and the error is
    recorded, not raised."""
    postings = [make_posting(0)]

    class FlakyFakeTool:
        def __init__(self):
            self.n = 0
        def invoke(self, tool_call):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("simulated transient failure")
            return make_fake_adzuna_tool(postings, total_count=5).invoke(tool_call)
    monkeypatch.setattr("src.tools.adzuna_search", FlakyFakeTool())

    llm = ScriptedStructuredLLM()
    llm.queue_tool_responses([
        AIMessage(content="", tool_calls=[_tool_call("call_1"), _tool_call("call_2")]),
    ])

    plan = {"title_variants": ["x", "y"], "location_query": "z", "country_code": "in", "max_days_old": 60, "target_count": 30}
    fetched_postings, _open_jobs, errors = _tool_calling_fetch(plan, llm)
    assert len(fetched_postings) == 1  # the second (successful) call's posting
    assert len(errors) == 1
    assert "simulated transient failure" in errors[0]
