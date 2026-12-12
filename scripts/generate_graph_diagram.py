#!/usr/bin/env python3
"""Generates docs/GRAPH.md directly from the compiled graph object (not
hand-drawn) — so the diagram can never silently drift from the real node/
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
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "GRAPH.md")
    with open(out_path, "w") as f:
        f.write("# Graph (auto-generated)\n\n")
        f.write(
            "Generated directly from the compiled `StateGraph` by "
            "`scripts/generate_graph_diagram.py` — this cannot drift from "
            "`src/graph.py`'s real node/edge wiring the way a hand-drawn "
            "diagram could. Re-run the script after any graph change.\n\n"
        )
        f.write(
            "**Caveat:** `analyse_batch` appears with no visible incoming "
            "edge from `fetch_postings`/`broaden_search` — that edge is a "
            "`Send`-based dynamic fan-out (architecture rule #13), which "
            "the static graph structure this tool draws from cannot "
            "represent (it only knows about `add_edge`/`add_conditional_"
            "edges` targets declared via a `path_map`, not Send's runtime-"
            "computed targets). `analyse_batch -> merge_analysis` IS shown, "
            "since that's a plain edge. See `README.md`'s hand-drawn "
            "diagram for the full picture including that edge.\n\n"
        )
        f.write("```mermaid\n")
        f.write(mermaid)
        f.write("\n```\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
