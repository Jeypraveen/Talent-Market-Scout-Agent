#!/usr/bin/env python3
"""Generates docs/GRAPH_GENERATED.md directly from the compiled graph object
(not hand-drawn) — so the diagram can never silently drift from the real node/
edge wiring in src/graph.py. Run after any change to the graph.

Usage: python scripts/generate_graph_diagram.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph import build_graph  # noqa: E402


def main():
    app = build_graph()
    mermaid = app.get_graph().draw_mermaid()
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs",
        "GRAPH_GENERATED.md",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Compiled StateGraph (Auto-Generated)\n\n")
        f.write(
            "Generated directly from the compiled `StateGraph` by "
            "`scripts/generate_graph_diagram.py`. Re-run the script after any "
            "change to `src/graph.py`.\n\n"
        )
        f.write(
            "**Note on dynamic fan-out:** `analyse_batch` shows no static "
            "incoming edge because `evaluate_enough` dispatches batches at "
            "runtime via LangGraph's `Send(\"analyse_batch\", ...)` API rather "
            "than a static `path_map` entry. See `docs/GRAPH.md` for the "
            "complete styled architecture diagrams including the `Send` fan-out.\n\n"
        )
        f.write("```mermaid\n")
        f.write(mermaid)
        f.write("\n```\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
