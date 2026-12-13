#!/usr/bin/env python3
"""Generates docs/GRAPH_GENERATED.md directly from the compiled StateGraph
object (src/graph.py) so the exported topology stays synchronized with code.

LangGraph's static reachability walk in `app.get_graph()` stops at dynamic
`Send("analyse_batch", ...)` branches, which otherwise omits downstream static
edges recorded on `app.builder.edges` (`analyse_batch -> merge_analysis -> ...
-> __end__`). This script attaches those remaining `app.builder.edges` plus the
runtime `Send()` branch onto the drawable graph and sets explicit node text
colours so labels render legibly in both GitHub light and dark themes.

Usage: python scripts/generate_graph_diagram.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph import build_graph  # noqa: E402


def main():
    app = build_graph()
    drawable = app.get_graph()

    existing = {(e.source, e.target) for e in drawable.edges}
    if "__end__" not in drawable.nodes:
        drawable.add_node(None, "__end__")
    for src, dst in sorted(app.builder.edges):
        if (src, dst) not in existing and src in drawable.nodes and dst in drawable.nodes:
            drawable.add_edge(drawable.nodes[src], drawable.nodes[dst])
    if ("fetch_postings", "analyse_batch") not in existing:
        drawable.add_edge(
            drawable.nodes["fetch_postings"],
            drawable.nodes["analyse_batch"],
            data="Send()",
            conditional=True,
        )

    mermaid = drawable.draw_mermaid()
    # Ensure explicit dark text on light node fills so GitHub Dark Mode stays crisp.
    mermaid = (
        mermaid.replace(
            "classDef default fill:#f2f0ff,line-height:1.2",
            "classDef default fill:#f1f5f9,stroke:#475569,color:#0f172a,line-height:1.2",
        )
        .replace(
            "classDef first fill-opacity:0",
            "classDef first fill:#e2e8f0,stroke:#334155,color:#0f172a",
        )
        .replace(
            "classDef last fill:#bfb6fc",
            "classDef last fill:#1e3a5f,stroke:#0f2942,color:#ffffff",
        )
    )

    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs",
        "GRAPH_GENERATED.md",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Compiled StateGraph (Auto-Generated)\n\n")
        f.write(
            "Generated directly from the compiled `StateGraph` (`src/graph.py`) by "
            "`scripts/generate_graph_diagram.py`, including static downstream "
            "`builder.edges` across the runtime `Send(\"analyse_batch\", ...)` fan-out. "
            "Re-run the script after any change to `src/graph.py`.\n\n"
        )
        f.write("```mermaid\n")
        f.write(mermaid)
        f.write("\n```\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
