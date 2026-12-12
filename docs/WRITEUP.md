# Talent Market Scout Agent — Technical Write-Up

![System Architecture & Deterministic Data Pipeline](images/system_architecture.png)

## 1. Architecture — Graph, State, and Design Rationale

The agent is a compiled LangGraph `StateGraph` (`src/graph.py`) over a single typed `AgentState` (`src/state.py`). Scalar and stage-owned fields (`request`, `search_plan`, `merged_analysis`, `brief`, `run_notes`) use last-write-wins semantics, whereas fields populated across iterative fetch rounds or parallel workers declare explicit reducers: `postings` (`Annotated[list[JobPosting], operator.add]`), `posting_skills` (`Annotated[dict[str, list[str]], operator.or_]`), and `analysis_batches` (`Annotated[list[dict], operator.add]`).

| Pipeline Stage | Nodes & Routing (`src/nodes.py`) | Why Structured This Way |
|---|---|---|
| **1. Intake & Store** | `intake` → `recall_preferences` | Normalises inputs and injects cross-run currency preferences from LangGraph `BaseStore` (`.store.json`). |
| **2. Clarity Gate** | `check_clarity` → `route_after_clarity` → (`clarify` → `validate_answers`) | Splits the `ClarifyingQuestions` LLM call from the `interrupt()` node so resuming never re-executes the LLM. |
| **3. Plan & Fetch** | `plan_search` → (`review_plan`) → `fetch_postings` → `evaluate_enough` ↔ `broaden_search` | Binds `adzuna_search` (`@tool(response_format="content_and_artifact")`) to the model, dedupes, and filters relevance *before* checking the 30-posting threshold (capped at `MAX_RETRIES = 2`). |
| **4. Parallel Analysis** | `Send("analyse_batch", ...)` → `merge_analysis` | Slices >200 postings across parallel `Send` workers, then computes global medians, `1.5x IQR` bounds, skill aliases, confidence tags, and outlook scores in Python (`src/analysis.py`). |
| **5. Validated Brief** | `write_brief` → `remember_preferences` → `finalize` | Passes pre-formatted strings (`12.1%`, `USD 162,350 per year`) to `BriefWording` and rejects any unverified number > 9 (`primary → retry → FALLBACK_MODEL → deterministic template`). |

## 2. Human-in-the-Loop — Pause and Same-Thread Resume

When `check_clarity` flags an ambiguous role or location (such as `"Engineer"` in `"Texas"`), `route_after_clarity` routes to `clarify`, which contains zero side effects prior to `interrupt({"questions": questions})`. A `MemorySaver` checkpointer keyed by `thread_id` snapshots the graph across CLI input (`main.py`) and Streamlit reruns (`app.py`). Invoking `Command(resume=answers)` on the same `thread_id` enters `validate_answers`, where `AnswerAssessment` extracts `resolved_role` and `resolved_location` and updates `state["request"]` (e.g., `"Software Engineer"` in `"Austin, Texas"`). If answers remain vague, `route_after_validate` re-asks once (`MAX_CLARIFY_ROUNDS = 2`) before proceeding with an assumption logged in `run_notes`. Setting `APPROVE_PLAN=true` activates a second `interrupt()` checkpoint (`review_plan`) for search-plan edits before fetching.

## 3. Failure Modes

- **Truncated description snippets:** Adzuna search endpoints return short snippets rather than full job descriptions, under-extracting secondary skills mentioned lower in job ads.
- **Triple-key deduplication collisions:** Deduplicating re-posted ads by normalised `(title, company, location)` can collapse multiple simultaneous openings posted under an identical title by the same employer in one city.
- **Demand-only hiring outlook:** Public job-board APIs expose employer demand without applicant-supply volume; `Favourable` / `Competitive` / `Hard to fill` is an explicit rule-based demand proxy rather than a labour-supply ratio.
- **Thin pay disclosure & native currencies:** Markets with low salary transparency (e.g., 8 of 66 Bangalore postings disclosing non-predicted pay) yield `Low` compensation confidence even when overall demand confidence is `High`, and pay stays in native market currency without FX conversion.
- **Single-turn parallel tool calling:** Because `langchain-google-genai` does not round-trip Gemini `thought_signature` tokens across multi-turn `bind_tools` loops, `_tool_calling_fetch` emits parallel tool calls in one turn per fetch round and relies on `broaden_search` for multi-round expansion.

## 4. What's Next

- **Full-page JD enrichment:** Fetch complete job descriptions from permitted publisher URLs on top relevant postings to improve skill recall and recover inline compensation bands.
- **Durable multi-tenant persistence:** Replace `MemorySaver` and JSON-backed `InMemoryStore` with `PostgresSaver` and `PostgresStore` so paused sessions and team preferences persist across cloud container restarts.
- **Supply-and-conversion calibration:** Join live Adzuna demand snapshots with historical publisher click-to-apply rates and cost-per-hire benchmarks to calibrate hiring-outlook thresholds empirically.
