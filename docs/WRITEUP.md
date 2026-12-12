# Talent Market Scout Agent — Technical Write-Up

## Architecture

The application is implemented as a compiled LangGraph `StateGraph` (`src/graph.py`) operating over a single typed `AgentState` (`src/state.py`), with `operator.add` and `operator.or_` reducers on accumulating fields (`postings`, `posting_skills`, `analysis_batches`). Execution flows through `intake` → `recall_preferences` (`Store`) → `check_clarity` → conditional route (*Request clear?*) to `clarify` / `validate_answers` or directly to `plan_search` → optional `review_plan` pause → `fetch_postings` → conditional route (*Enough relevant postings?*) to `broaden_search` (capped at two retries) or parallel `Send("analyse_batch", ...)` slices → `merge_analysis` → `write_brief` → `remember_preferences` (`Store`) → `finalize`.

Three structural boundaries enforce reliability and numerical accuracy:
1. **Relevance filtering precedes the volume gate:** `fetch_postings` invokes the LLM bound with `adzuna_search` (`@tool(response_format="content_and_artifact")`), deduplicates postings by ID/URL and normalised `(title, company, location)`, and runs batched Pydantic relevance/skill extraction (`PostingExtractionBatch`) *before* `evaluate_enough`. Broadening decisions therefore measure genuinely relevant postings rather than raw keyword hits, while full posting payloads stay out of tool-calling message history.
2. **Deterministic computation in Python (`src/analysis.py`):** Every statistic — open-job vs. analysed sample counts, exclusion of Adzuna ML-predicted salaries (`salary_is_predicted`), annualisation, 1.5x IQR outlier removal, quartiles, skill alias merging, confidence tags, per-insight evidence URLs, and hiring-outlook scoring — is computed in code.
3. **Validated structured wording:** `write_brief` passes pre-formatted percentage and currency strings to `BriefWording` and checks every number above 9 against raw facts (`text_has_unauthorised_numbers`), retrying across the primary model, `FALLBACK_MODEL`, and a deterministic no-LLM template fallback.

## Human-in-the-Loop

Ambiguity resolution separates question generation (`check_clarity`) from suspension (`clarify`). Because LangGraph re-executes a paused node from its entry line upon `Command(resume=...)`, `clarify` contains zero LLM calls or mutations prior to `interrupt({"questions": questions})`. A `MemorySaver` checkpointer keyed by `thread_id` preserves thread state across CLI prompts (`main.py`) and Streamlit reruns (`app.py`). On resume, `validate_answers` evaluates user responses via `AnswerAssessment` and propagates `resolved_role` and `resolved_location` directly into `state["request"]` so downstream search planning and title recommendations reflect the clarified scope. Vague answers trigger at most one follow-up round (`MAX_CLARIFY_ROUNDS = 2`), after which execution proceeds with an explicit assumption recorded in `run_notes`. An optional second `interrupt()` node (`review_plan`, enabled via `APPROVE_PLAN=true`) allows search-plan edits prior to fetching.

## Failure Modes

- **Truncated job descriptions:** Adzuna returns short description snippets rather than full job descriptions, undercounting secondary skills that appear lower in a posting.
- **Triple-key deduplication collisions:** Deduplicating by normalised `(title, company, location)` removes re-posted ads under fresh IDs, but also collapses multiple distinct openings posted simultaneously by one employer in the same city under an identical title.
- **Demand-only hiring outlook:** Public job-board APIs lack candidate-supply and applicant-flow data; `Favourable` / `Competitive` / `Hard to fill` is a demand-side proxy derived from volume, employer concentration, pay disclosure, and posting age.
- **Native-currency pay reporting:** Salaries remain in each Adzuna country's native currency without FX conversion, and thin pay disclosure (common in markets such as India) reduces compensation sample size to `Low` or `Medium` confidence even when overall posting volume is `High`.
- **Single-turn tool selection:** `_tool_calling_fetch` issues parallel tool calls in a single model turn per fetch round (working around Gemini `thought_signature` multi-turn client serialization limits), relying on `broaden_search` rather than mid-turn replanning when initial queries under-deliver.

## What's Next

- **Full-page JD enrichment:** Follow `redirect_url` for top relevant postings where terms permit, improving skill recall and capturing pay ranges written inside prose descriptions.
- **Persistent multi-user storage:** Swap `MemorySaver` and JSON-backed `InMemoryStore` for Postgres-backed `PostgresSaver` and `PostgresStore` so paused runs and workspace preferences survive container restarts on cloud deployments.
- **Historical campaign benchmarking:** Join live Adzuna demand snapshots with historical click-to-apply conversion rates and publisher cost-per-applicant metrics to ground hiring-outlook tiers in supply-and-demand outcomes.
