"""Graph wiring: intake -> recall preferences (Store) -> clarify (pause) ->
plan/fetch -> broaden loop -> Send-based parallel batch analysis -> merge ->
write_brief -> remember preferences (Store) -> finalize.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (
    analyse_batch,
    broaden_search,
    check_clarity,
    clarify,
    evaluate_enough,
    fetch_postings,
    finalize,
    intake,
    merge_analysis,
    plan_search,
    recall_preferences,
    remember_preferences,
    review_plan,
    route_after_clarity,
    route_after_plan,
    route_after_validate,
    validate_answers,
    write_brief,
)
from src.state import AgentState


def build_graph(checkpointer=None, store=None):
    graph = StateGraph(AgentState)

    graph.add_node("intake", intake)
    graph.add_node("recall_preferences", recall_preferences)
    graph.add_node("check_clarity", check_clarity)
    graph.add_node("clarify", clarify)
    graph.add_node("validate_answers", validate_answers)
    graph.add_node("plan_search", plan_search)
    graph.add_node("review_plan", review_plan)
    graph.add_node("fetch_postings", fetch_postings)
    graph.add_node("broaden_search", broaden_search)
    graph.add_node("analyse_batch", analyse_batch)
    graph.add_node("merge_analysis", merge_analysis)
    graph.add_node("write_brief", write_brief)
    graph.add_node("remember_preferences", remember_preferences)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "recall_preferences")
    graph.add_edge("recall_preferences", "check_clarity")

    # Routing decision #1: Request clear?
    graph.add_conditional_edges(
        "check_clarity", route_after_clarity,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    graph.add_edge("clarify", "validate_answers")
    graph.add_conditional_edges(
        "validate_answers", route_after_validate,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )

    # Good-to-have second pause, OFF by default (APPROVE_PLAN=false).
    graph.add_conditional_edges(
        "plan_search", route_after_plan,
        {"review_plan": "review_plan", "fetch_postings": "fetch_postings"},
    )
    graph.add_edge("review_plan", "fetch_postings")

    # Routing decision #2: Enough (relevant) postings? Returns either
    # "broaden_search" or a list of Send("analyse_batch", ...) payloads.
    # Listing both targets in path_map ensures app.get_graph().draw_mermaid()
    # renders the full downstream graph statically with zero manual patching.
    graph.add_conditional_edges(
        "fetch_postings", evaluate_enough,
        ["broaden_search", "analyse_batch"],
    )
    graph.add_edge("broaden_search", "fetch_postings")

    # Fan-in: every Send-spawned analyse_batch converges here.
    graph.add_edge("analyse_batch", "merge_analysis")
    graph.add_edge("merge_analysis", "write_brief")
    graph.add_edge("write_brief", "remember_preferences")
    graph.add_edge("remember_preferences", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver(), store=store)
