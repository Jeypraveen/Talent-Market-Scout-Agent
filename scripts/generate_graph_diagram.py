#!/usr/bin/env python3
"""Generates docs/GRAPH_GENERATED.md directly from the compiled StateGraph
object (`src/graph.py`) via `app.get_graph().draw_mermaid()` with explicit
high-contrast node styling so labels render legibly in GitHub light and dark
themes.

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
            "Generated directly from the compiled `StateGraph` (`src/graph.py`) via "
            "`app.get_graph().draw_mermaid()` in `scripts/generate_graph_diagram.py`. "
            "Re-run the script after any change to `src/graph.py`.\n\n"
        )
        f.write("```mermaid\n")
        f.write(mermaid)
        f.write("\n```\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
