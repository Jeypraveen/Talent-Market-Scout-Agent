#!/usr/bin/env python3
"""CLI entry point: runs the Talent Market Scout Agent, handling the
clarify pause interactively (or from --answers for scripted/sample runs).

Usage:
    python main.py --role "Data Analyst" --location "Bangalore"
    python main.py --role "Engineer" --location "Texas"            # will pause
    python main.py --role "Engineer" --location "Texas" \\
        --answers "Software engineer" "Austin, Texas"               # scripted
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

from dotenv import load_dotenv

load_dotenv()  # must run before src.config reads any env var

from langgraph.types import Command  # noqa: E402

from src.config import MissingAPIKeyError  # noqa: E402
from src.graph import build_graph  # noqa: E402
from src.render import brief_to_markdown  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Talent Market Scout Agent")
    p.add_argument("--role", required=True)
    p.add_argument("--location", required=True)
    p.add_argument("--seniority", default=None)
    p.add_argument("--remote", choices=["true", "false"], default=None)
    p.add_argument("--currency", default=None)
    p.add_argument("--answers", nargs="*", default=None,
                    help="Pre-scripted clarifying answers, in order, for non-interactive/sample runs.")
    p.add_argument("--out", default="output", help="Directory to write brief.json/brief.md/questions_asked.md")
    p.add_argument("--trace", action="store_true",
                    help="Also write trace.json: a per-node JSON run trace, built from the checkpointer's state history after the run.")
    return p.parse_args()


def build_trace(app, cfg) -> list[dict]:
    """Reconstructs a per-node run trace from the checkpointer's state
    history — no extra LLM/tool calls, since it just reads back what
    already happened. Each history snapshot's `.next` names the node(s)
    about to run; diffing consecutive snapshots' values attributes the
    resulting state change to that node."""
    history = list(app.get_state_history(cfg))
    history.reverse()  # oldest first
    trace = []
    for prev, curr in zip(history, history[1:]):
        node_names = list(prev.next) or ["__start__"]
        changed = {
            k: v for k, v in curr.values.items()
            if k not in prev.values or prev.values[k] != v
        }
        trace.append({
            "step": curr.metadata.get("step"),
            "node": node_names,
            "changed_fields": list(changed.keys()),
        })
    return trace


def ask_user(questions: list[str], scripted_answers: list[str]) -> list[str]:
    """Pulls from --answers first (sample-run mode); falls back to a real
    interactive prompt once that list is exhausted."""
    answers = []
    for i, q in enumerate(questions):
        if scripted_answers:
            answers.append(scripted_answers.pop(0))
            print(f"Q: {q}\nA (scripted): {answers[-1]}")
        else:
            answers.append(input(f"Q: {q}\nA: "))
    return answers


def main():
    args = parse_args()
    scripted = list(args.answers) if args.answers else []

    try:
        from langgraph.store.memory import InMemoryStore
        from src.config import load_persisted_store
        store = InMemoryStore()
        load_persisted_store(store)  # stretch goal: remembered currency, if any
        app = build_graph(store=store)
    except Exception as exc:
        print(f"Failed to build the agent graph: {exc}", file=sys.stderr)
        sys.exit(1)

    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "raw_request": f"{args.role}, {args.location}",
        "request": {
            "role": args.role,
            "location": args.location,
            "seniority": args.seniority,
            "remote": None if args.remote is None else args.remote == "true",
            "currency": args.currency,
        },
    }

    questions_log: list[dict] = []
    try:
        result = app.invoke(initial_state, config=cfg)
        while "__interrupt__" in result:
            interrupt_val = result["__interrupt__"][0].value
            if "search_plan" in interrupt_val:
                plan_preview = interrupt_val["search_plan"]
                if scripted or not sys.stdin.isatty():
                    result = app.invoke(Command(resume=True), config=cfg)
                else:
                    raw_edit = input(
                        f"Search plan: titles={plan_preview.get('title_variants')}, "
                        f"location={plan_preview.get('location_query')!r}. "
                        "Press Enter to approve or type comma-separated titles: "
                    ).strip()
                    resume_val = (
                        {"title_variants": [v.strip() for v in raw_edit.split(",") if v.strip()]}
                        if raw_edit else True
                    )
                    result = app.invoke(Command(resume=resume_val), config=cfg)
                continue
            questions = interrupt_val["questions"]
            answers = ask_user(questions, scripted)
            questions_log.append({"questions": questions, "answers": answers})
            result = app.invoke(Command(resume=answers), config=cfg)
    except MissingAPIKeyError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        from src.tools import redact_secrets
        print(f"Run failed ({type(exc).__name__}): {redact_secrets(str(exc))}", file=sys.stderr)
        sys.exit(1)

    brief = result["brief"]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "brief.json"), "w", encoding="utf-8") as f:
        json.dump(brief, f, indent=2)
    with open(os.path.join(args.out, "brief.md"), "w", encoding="utf-8") as f:
        f.write(brief_to_markdown(brief, result.get("request", initial_state["request"])))
    # Raw inputs behind the brief, written alongside it so scripts/verify_brief.py
    # can independently recompute every number and check it against brief.json.
    with open(os.path.join(args.out, "postings.json"), "w", encoding="utf-8") as f:
        json.dump(result.get("postings", []), f, indent=2)
    with open(os.path.join(args.out, "posting_skills.json"), "w", encoding="utf-8") as f:
        json.dump(result.get("posting_skills", {}), f, indent=2)
    with open(os.path.join(args.out, "facts.json"), "w", encoding="utf-8") as f:
        json.dump(result.get("merged_analysis", {}), f, indent=2)
    if args.trace:
        with open(os.path.join(args.out, "trace.json"), "w", encoding="utf-8") as f:
            json.dump(build_trace(app, cfg), f, indent=2, default=str)
    with open(os.path.join(args.out, "questions_asked.md"), "w", encoding="utf-8") as f:
        if questions_log:
            for round_ in questions_log:
                f.write("Questions:\n")
                for q in round_["questions"]:
                    f.write(f"- {q}\n")
                f.write("Answers:\n")
                for a in round_["answers"]:
                    f.write(f"- {a}\n")
                f.write("\n")
        else:
            f.write("The request was clear; no clarifying questions were asked.\n")

    print(f"\nDone. Wrote brief.json, brief.md, questions_asked.md to {args.out}/")
    print(f"\n{brief['summary']}")


if __name__ == "__main__":
    main()
