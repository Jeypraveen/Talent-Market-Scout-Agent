# Talent Market Scout Agent - Technical Write-Up

## 1. Architecture: Graph, State, and Design Rationale

The agent is a compiled LangGraph `StateGraph` (`src/graph.py`) over one typed `AgentState` (`src/state.py`). Stage-owned fields (`request`, `search_plan`, `merged_analysis`, `brief`, `run_notes`) use last-write-wins updates, while multi-round and fan-out fields declare reducers: `postings` (`operator.add`), `posting_skills` (`operator.or_`), and `analysis_batches` (`operator.add`).

> **Architecture Diagrams:** [View System Architecture Diagram](images/system_architecture.png) | [View Compiled StateGraph Topology](images/agent_graph.png) | [View All 4 Interactive Mermaid Diagrams](GRAPH.md)

| Stage | Nodes & Routing (`src/nodes.py`) | Design Rationale |
|---|---|---|
| **1. Intake & Store** | `intake` → `recall_preferences` | Normalises inputs and recalls cross-run currency from `BaseStore` (`.store.json`). |
| **2. Clarity Gate** | `check_clarity` → `route_after_clarity` → (`clarify` → `validate_answers`) | Separates `ClarifyingQuestions` from `interrupt()` so resuming never re-runs the LLM. |
| **3. Plan & Fetch** | `plan_search` → (`review_plan`) → `fetch_postings` → `evaluate_enough` ↔ `broaden_search` | Binds `adzuna_search` (`content_and_artifact`), clamps country codes, cross-round dedupes, and runs concurrent batch extraction (`ThreadPoolExecutor`) before checking the 30-posting floor (`MAX_RETRIES = 2`). |
| **4. Parallel Analysis** | `Send("analyse_batch", ...)` → `merge_analysis` | Slices >200 postings across `Send` workers (`operator.add`), then joins for exact global quartiles, `1.5x IQR` filtering, case-insensitive 2-employer skills, and market-volume outlook scoring (`src/analysis.py`). |
| **5. Validated Brief** | `write_brief` → `remember_preferences` → `finalize` | Passes pre-formatted strings (`12.1%`, `USD 162,350 per year`) to `BriefWording` and rejects unverified numbers (`primary → retry → Groq/fallback → Python template`). |

## 2. Human-in-the-Loop: Pause and Same-Thread Resume

When `check_clarity` detects an ambiguous role, broad region, or unmapped city, `route_after_clarity` routes to `clarify`, which runs zero side effects before `interrupt({"questions": questions})`. `MemorySaver` checkpoints state by `thread_id` across CLI prompts (`main.py`) and Streamlit reruns (`app.py`). Resuming via `Command(resume=answers)` on the same `thread_id` enters `validate_answers`, where `AnswerAssessment` updates `state["request"]` with `resolved_role` and `resolved_location`. If answers stay vague, `route_after_validate` re-asks once (`MAX_CLARIFY_ROUNDS = 2`) before proceeding with an assumption in `run_notes`. Setting `APPROVE_PLAN=true` enables a second `interrupt()` pause (`review_plan`) for search-plan edits.

## 3. Failure Modes

- **Truncated API snippets & employer boilerplate:** Adzuna search returns ~500-character snippets rather than full job ads (under-counting deeper skills), and employer marketing copy can bleed into skill extraction unless filtered out in prompt rules and 2-employer thresholds.
- **Deduplication & widened-search boundaries:** Deduplicating re-posted ads by `(title, company, location)` or `(company, title, description)` can merge simultaneous openings under one title, while Retry 2 regional/country widening mixes broader geography into thin city queries (flagged via an explicit summary caution).
- **Demand-only hiring outlook:** Job boards expose employer demand without applicant supply; `Favourable` / `Competitive` / `Hard to fill` (`Hard to fill` when `n < 10`, `"NOT ASSESSED"` when `n == 0`) is a heuristic demand proxy scored on market open-job volume (`>= 500`), concentration, pay disclosure, and recency.
- **Low pay disclosure & static FX conversion:** Thin salary disclosure (e.g., 2 to 7 non-predicted postings) yields `Low` pay confidence, and cross-currency requests convert via dated static USD-pivot reference rates logged in `run_notes` rather than live spot feeds.
- **Single-turn parallel tool calls:** `_tool_calling_fetch` emits parallel `adzuna_search` calls in one turn per round (with direct plan fallback if 0 calls are emitted) to avoid Gemini `thought_signature` multi-turn issues in `langchain-google-genai`, using `broaden_search` for multi-round expansion.

## 4. What's Next

- **Full-page JD enrichment:** Fetch permitted publisher URLs on top relevant postings to improve skill recall and inline pay recovery.
- **Durable persistence:** Replace `MemorySaver` and `.store.json` with `PostgresSaver` and `PostgresStore` across container restarts.
- **Empirical calibration:** Calibrate outlook thresholds against historical publisher apply rates and time-to-fill benchmarks.
