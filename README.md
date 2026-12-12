# Talent Market Scout Agent

A human-in-the-loop LangGraph and LangChain agent that turns a hiring request into an evidence-backed talent market brief — open job volume, verified compensation benchmarks, in-demand skills, and hiring difficulty — computed from live Adzuna job postings.

<!-- DEMO_VIDEO_LINK: Replace # below with the unlisted YouTube, Loom, or Google Drive walkthrough URL -->
**Demo Walkthrough:** [2–3 Minute Architecture & Live Run Video](#)

---

## Table of Contents

- [Features](#features)
- [Architecture & Diagrams](#architecture--diagrams)
- [User Interface Preview](#user-interface-preview)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [Sample Output Excerpt](#sample-output-excerpt)
- [Testing & Verification](#testing--verification)
- [Known Limitations](#known-limitations)
- [Project Layout](#project-layout)
- [Documentation Index](#documentation-index)
- [License](#license)

---

## Features

- **Explicit `StateGraph` control flow:** Typed `AgentState` schema (`src/state.py`) with dedicated reducers (`operator.add`, `operator.or_`) and two core conditional routing decisions (*Request clear?* and *Enough relevant postings?*).
- **Human-in-the-loop clarification (`interrupt()` + `Command(resume=...)`):** Ambiguous requests (such as `"Engineer"` in `"Texas"`) pause cleanly on a `MemorySaver` thread, ask 1–3 targeted questions, update the structured request on resume, and cap re-asking at two rounds before proceeding with a recorded assumption.
- **Optional search-plan review pause:** Setting `APPROVE_PLAN=true` enables a second `interrupt()` checkpoint allowing operators to inspect or edit title variants and location filters prior to API execution.
- **Model-driven `@tool` execution:** Exposes `adzuna_search` via `@tool(response_format="content_and_artifact")` bound with `bind_tools`, keeping compact summaries in model context while routing full posting payloads directly into graph state.
- **Parallel batching via LangGraph `Send`:** Automatically slices large posting sets (including >200 postings) across parallel `analyse_batch` workers before recombining in `merge_analysis`.
- **Deterministic statistics & number-validation guard:** Deduplication, non-predicted salary filtering, annualisation, 1.5x IQR outlier removal, quartiles, skill alias merging (`Postgres` / `PostgreSQL`), confidence tags, per-insight evidence URLs, and hiring-outlook scoring all execute in Python (`src/analysis.py`). Post-hoc validation rejects any LLM prose containing unverified numbers, retrying across primary, `FALLBACK_MODEL`, and a deterministic template fallback.
- **Cross-run preference memory (`Store`):** Bookend `recall_preferences` and `remember_preferences` nodes persist preferred reporting currency across independent threads using LangGraph's `BaseStore` interface.
- **CLI and B2B Streamlit Web UI:** Identical graph runtime accessible from both `main.py` and `app.py`, complete with light/dark theme support, friendly error recovery, and JSON/Markdown exports.

---

## Architecture & Diagrams

### Agent StateGraph

```mermaid
flowchart TD
    START(["START"]):::terminalNode --> intake["intake"]:::normalNode
    intake --> recall_preferences["recall_preferences (Store)"]:::storeNode
    recall_preferences --> check_clarity["check_clarity"]:::normalNode
    check_clarity --> d_clarity{"Request clear?"}:::decisionNode

    d_clarity -. "no (1 to 3 questions)" .-> clarify[["clarify — interrupt()"]]:::pauseNode
    d_clarity -. "yes" .-> plan_search["plan_search"]:::normalNode

    clarify --> validate_answers["validate_answers"]:::normalNode
    validate_answers --> d_validate{"Answers clear or round 2?"}:::decisionNode
    d_validate -. "still vague (round 1)" .-> clarify
    d_validate -. "resolved or max 2 rounds" .-> plan_search

    plan_search --> d_plan{"APPROVE_PLAN enabled?"}:::decisionNode
    d_plan -. "true" .-> review_plan[["review_plan — interrupt()"]]:::pauseNode
    d_plan -. "false (default)" .-> fetch_postings["fetch_postings (bind_tools + dedupe + filter)"]:::normalNode
    review_plan --> fetch_postings

    fetch_postings --> d_enough{"Enough postings or retry 2?"}:::decisionNode
    d_enough -. "too few (under 2 retries)" .-> broaden_search["broaden_search (max 2 retries)"]:::normalNode
    broaden_search --> fetch_postings

    d_enough == "Send('analyse_batch', batch)" ==> analyse_batch["analyse_batch (parallel slices)"]:::normalNode
    analyse_batch --> merge_analysis["merge_analysis"]:::normalNode
    merge_analysis --> write_brief["write_brief"]:::normalNode
    write_brief --> remember_preferences["remember_preferences (Store)"]:::storeNode
    remember_preferences --> finalize["finalize"]:::normalNode
    finalize --> END(["END"]):::terminalNode

    classDef pauseNode fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef decisionNode fill:#DBEAFE,stroke:#1D4ED8,stroke-width:2px,color:#1E3A8A
    classDef storeNode fill:#DCFCE7,stroke:#15803D,stroke-width:2px,color:#14532D
    classDef normalNode fill:#F1F5F9,stroke:#475569,stroke-width:1.5px,color:#0F172A
    classDef terminalNode fill:#E2E8F0,stroke:#334155,stroke-width:2px,color:#0F172A
```

| Visual Element | Meaning |
|---|---|
| Amber double-bordered box `[[...]]` | Human-in-the-loop pause node (`interrupt()`) |
| Blue diamond `{...}` | Conditional routing decision |
| Green rectangle `[...]` | Cross-run LangGraph `Store` preference node |
| Grey rectangle `[...]` | Standard execution node |
| Solid `-->` / Dotted `-.->` / Thick `==>` | Unconditional edge / Conditional branch / Parallel `Send` fan-out |

### System Architecture

```mermaid
flowchart LR
    User(["User (CSM / Recruiter)"])

    subgraph Clients["Entry Points"]
        CLI["CLI (main.py)"]
        UI["Streamlit Web UI (app.py)"]
    end

    subgraph Runtime["LangGraph Application"]
        Graph["Compiled StateGraph (src/graph.py + src/nodes.py)"]
        Analysis["Deterministic Analytics (src/analysis.py + src/render.py)"]
        Factory["Provider Factory get_llm() (src/config.py)"]
        Tool["adzuna_search @tool (src/tools.py)"]
    end

    subgraph StatePersistence["State & Memory"]
        CP[("MemorySaver Checkpointer (same-thread pause/resume)")]
        Store[("InMemoryStore + .store.json (cross-run currency preference)")]
    end

    subgraph External["External APIs & Local Cache"]
        LLM["LLM Provider (Gemini / OpenAI / Anthropic)"]
        Cache[("Disk Cache (.cache/adzuna/*.json)")]
        Adzuna["Adzuna Jobs REST API"]
    end

    User --> CLI
    User --> UI
    CLI -- "invoke / Command(resume)" --> Graph
    UI -- "invoke / Command(resume)" --> Graph

    Graph <--> CP
    Graph <--> Store
    Graph --> Analysis
    Graph --> Factory
    Factory --> LLM
    Graph -- "bind_tools([adzuna_search])" --> Tool
    Tool <--> Cache
    Tool -- "HTTPS + 429/5xx backoff" --> Adzuna
```

See [`docs/GRAPH.md`](docs/GRAPH.md) for all four diagrams (including the pause/resume sequence diagram and the `[CODE]` vs `[LLM]` data pipeline) and [`docs/GRAPH_GENERATED.md`](docs/GRAPH_GENERATED.md) for the raw diagram exported directly from the compiled graph.

---

## User Interface Preview

| Hiring Request Form | Evidence-Backed Market Brief |
|---|---|
| ![Hiring Request Form](docs/images/form.png) | ![Market Brief View](docs/images/brief.png) |

---

## Quick Start

Prerequisites: Python 3.10+ (tested on Python 3.13), an LLM API key (Gemini, OpenAI, or Anthropic), and free Adzuna API credentials.

### Windows (PowerShell)

```powershell
git clone https://github.com/Jeypraveen/Talent-Market-Scout-Agent.git
cd Talent-Market-Scout-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
git clone https://github.com/Jeypraveen/Talent-Market-Scout-Agent.git
cd Talent-Market-Scout-Agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and the API key matching `LLM_PROVIDER` (`GEMINI_API_KEY` by default).

---

## Configuration

Every environment variable read by `src/config.py` and `src/tools.py` is listed below. On Streamlit Community Cloud, identical keys can be supplied via Streamlit `secrets.toml`.

| Variable | Required | Default | Description |
|---|---|---|---|
| `LLM_PROVIDER` | No | `gemini` | Active LLM provider: `gemini`, `openai`, or `anthropic`. |
| `LLM_MODEL` | Conditional | `gemini-flash-latest` (for `gemini`) | Model identifier for `LLM_PROVIDER`. Required explicitly when using `openai` (e.g. `gpt-4o-mini`) or `anthropic` (e.g. `claude-haiku-4-5-20251001`). |
| `FALLBACK_MODEL` | No | *(empty)* | Secondary model attempted if `LLM_MODEL` fails structured-output or number validation twice. |
| `GEMINI_API_KEY` | When `LLM_PROVIDER=gemini` | *(empty)* | Google AI Studio API key (`https://aistudio.google.com/app/apikey`). |
| `OPENAI_API_KEY` | When `LLM_PROVIDER=openai` | *(empty)* | OpenAI API key (`https://platform.openai.com/api-keys`). |
| `ANTHROPIC_API_KEY` | When `LLM_PROVIDER=anthropic` | *(empty)* | Anthropic API key (`https://console.anthropic.com/settings/keys`). |
| `ADZUNA_APP_ID` | Yes (live runs) | *(empty)* | Adzuna application ID (`https://developer.adzuna.com/`). |
| `ADZUNA_APP_KEY` | Yes (live runs) | *(empty)* | Adzuna application secret key (`https://developer.adzuna.com/`). |
| `APPROVE_PLAN` | No | `false` | Set to `true` to pause at `review_plan` before fetching postings. |
| `RELEVANT_POSTINGS_THRESHOLD` | No | `30` | Target count of deduplicated, relevant postings before skipping `broaden_search`. |
| `ANALYSIS_BATCH_SIZE` | No | `50` | Number of postings processed per extraction chunk and `Send` batch slice. |
| `ADZUNA_CACHE` | No | `1` | `1` caches Adzuna responses on disk under `.cache/adzuna/`; `0` forces live fetches. |
| `STORE_FILE` | No | `.store.json` | Local JSON persistence path for cross-run `Store` preferences (such as currency). |

### Switching LLM Providers

`get_llm()` in `src/config.py` is the single model factory across the entire codebase. Switching providers requires only `.env` edits:

- **Google Gemini:** `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-flash-latest`, `GEMINI_API_KEY=...`
- **OpenAI:** `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini`, `OPENAI_API_KEY=...`
- **Anthropic:** `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-haiku-4-5-20251001`, `ANTHROPIC_API_KEY=...`

---

## Usage

### Command-Line Interface (`main.py`)

```bash
# 1. Specific request — runs straight through without pausing
python main.py --role "Data Analyst" --location "Bangalore"

# 2. Ambiguous request — pauses via interrupt() and prompts interactively
python main.py --role "Engineer" --location "Texas"

# 3. Non-interactive scripted resume + per-node execution trace
python main.py --role "Engineer" --location "Texas" \
    --answers "Software engineer" "Austin, Texas" \
    --trace --out output/austin_swe

# 4. Optional constraints (seniority, remote filter, preferred currency remembered via Store)
python main.py --role "Data Analyst" --location "Bangalore" --seniority "Senior" --remote true --currency INR
```

Each CLI run writes `brief.json`, `brief.md`, `questions_asked.md`, `postings.json`, `posting_skills.json`, and `facts.json` (plus `trace.json` when `--trace` is passed) to `--out` (default `output/`).

### Web User Interface (`app.py`)

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Supports interactive form submission, multi-question clarification pauses on the same session `thread_id`, zero-API sample brief previews, headline cards, compensation and skills tables, skills demand chart, collapsible run notes, and JSON/Markdown downloads.

---

## Sample Output Excerpt

Both [`samples/clear_run/`](samples/clear_run/) (`"Data Analyst"`, `"Bangalore"`) and [`samples/ambiguous_run/`](samples/ambiguous_run/) (`"Engineer"`, `"Texas"` clarified to `"Software engineer"`, `"Austin, Texas"`) are unedited live outputs verified against raw postings. Excerpt from [`samples/ambiguous_run/brief.md`](samples/ambiguous_run/brief.md):

```markdown
# Talent Market Brief: Software Engineer — Austin, Texas

## Summary
The market for Software Engineer roles in Austin, Texas shows strong hiring activity, with 1,573 open jobs and 42.5% posted in the last 7 days. Benchmark compensation reflects a median salary of USD 162,350 per year, spanning a salary band of USD 123,909 - 181,787 per year across 20 salaried postings. Hiring remains focused on specialized technical requirements, led by top employers like Elastic.

## Insights
- **[High]** Across the market, there are 1,573 open jobs, with 87 postings analysed and 42.5% posted within the last 7 days. _(based on 87 postings)_
  - Evidence: [1](https://www.adzuna.com/details/6001439415), [2](https://www.adzuna.com/details/6001194900), [3](https://www.adzuna.com/land/ad/6000390924), [4](https://www.adzuna.com/details/5999600918), [5](https://www.adzuna.com/details/5999307225)
- **[Medium]** Compensation transparency is at 23.0% across 20 salaried postings, yielding a median salary of USD 162,350 per year and a salary band of USD 123,909 - 181,787 per year. _(based on 20 postings)_
  - Evidence: [1](https://www.adzuna.com/land/ad/5996272974), [2](https://www.adzuna.com/land/ad/5996272946), [3](https://www.adzuna.com/land/ad/5994422570), [4](https://www.adzuna.com/details/5989355920), [5](https://www.adzuna.com/details/5989004465)

## Recommendations
- **Job title:** Software Engineer
- **Salary band:** USD 123,909 - 181,787 per year
- **Top skills to lead the JD with:** AI, Elasticsearch, cloud-native, C++, Java

## Hiring Outlook
**Competitive** — The hiring outlook is Competitive driven by rapid hiring velocity, with 42.5% of openings posted in the last 7 days and a median posting age of 9 days.
```

---

## Testing & Verification

### 1. Offline Test Suite (Default — Zero Keys, Zero Network)

```bash
pytest -q
```

Runs **66 offline unit and integration tests** (`66 passed, 3 skipped`) covering graph routing, `interrupt()` / `Command(resume=...)` pause mechanics, vague-answer re-ask caps, search broadening retry caps, `Send` parallel batching over >200 postings, salary normalisation and IQR outlier exclusion, number-validation guards, `Store` cross-run persistence, CLI execution, and Streamlit UI flows and error states.

### 2. Opt-In Live Smoke Tests (`pytest -m live`)

Live tests in `tests/test_live_smoke.py` are skipped by default and run only when `-m live` is requested:

| Test | External Calls Used | Purpose |
|---|---|---|
| `pytest -m live -k location_map` | **0 LLM, 0 Adzuna** | Validates 20 real cities/states/countries across `map_location_to_country`. |
| `pytest -m live -k llm` | **3 LLM, 0 Adzuna** | Verifies plain invoke, `with_structured_output`, and `bind_tools` against the configured LLM. |
| `pytest -m live -k adzuna` | **0 LLM, 1 Adzuna** | Makes **1 live Adzuna call** (`results_per_page=1`) and verifies every required response field. |

### 3. Independent Brief Verification

```bash
python scripts/verify_brief.py samples/clear_run samples/ambiguous_run
```

Recomputes every statistic, per-insight posting count, IQR outlier count, and evidence ID/URL alignment directly from `postings.json` and `posting_skills.json`, exiting `0` only on full agreement.

---

## Known Limitations

- **Adzuna predicted salaries:** Adzuna marks ML-estimated pay figures with `salary_is_predicted="1"`. These are excluded from compensation medians, quartiles, and pay-disclosure rates and counted separately (`n_salary_predicted`).
- **Truncated descriptions:** Adzuna search responses return description snippets rather than full job descriptions, so skill extraction reflects skills surfaced in titles and snippets.
- **No exchange-rate conversion:** Salaries are reported in the native currency of the queried Adzuna country market (`COUNTRY_CURRENCY`). When a user requests a different currency, `run_notes.assumptions` records that native market currency was retained without conversion.
- **Demand-side hiring outlook:** Because public job-board APIs provide no candidate-supply telemetry, `Favourable` / `Competitive` / `Hard to fill` is a transparent rule-based demand proxy derived from posting volume, top-employer concentration, pay disclosure, and posting recency.
- **Supported country map:** `map_location_to_country` covers 19 Adzuna country markets using whole-word matching. Locations outside those markets degrade cleanly to a zero-posting brief with an explicit assumption note rather than guessing a country code.
- **Single-turn parallel tool calling:** `_tool_calling_fetch` requests the model's parallel `adzuna_search` tool calls in one turn per fetch round rather than a multi-turn conversation loop, avoiding client-library `thought_signature` round-trip incompatibilities on newer Gemini models while keeping search query selection model-driven.

---

## Project Layout

```text
.
├── app.py                          # Streamlit B2B web UI
├── main.py                         # CLI entry point with interrupt/resume loop
├── assets/
│   └── favicon.png                 # Custom application icon
├── src/
│   ├── state.py                    # Typed AgentState and sub-schemas
│   ├── config.py                   # Env/secrets loader, country map, get_llm() factory
│   ├── schemas.py                  # Flat Pydantic v2 structured-output models
│   ├── tools.py                    # adzuna_search @tool, disk cache, 429/5xx backoff
│   ├── analysis.py                 # Dedupe, pay stats, IQR, skills, outlook, number guard
│   ├── nodes.py                    # Graph node implementations in pipeline order
│   ├── graph.py                    # StateGraph wiring, checkpointer, and Store binding
│   ├── render.py                   # Markdown brief renderer
│   └── skill_aliases.json          # Canonical skill alias dictionary
├── scripts/
│   ├── verify_brief.py             # Independent raw-posting brief auditor
│   └── generate_graph_diagram.py   # Exports docs/GRAPH_GENERATED.md from compiled graph
├── samples/
│   ├── clear_run/                  # Live verified run ("Data Analyst", "Bangalore")
│   └── ambiguous_run/              # Live verified run ("Engineer", "Texas" -> Austin SWE)
├── tests/                          # 66 offline tests + 3 opt-in @pytest.mark.live tests
├── docs/                           # One-page write-up, diagrams, design notes, walkthroughs
├── .streamlit/config.toml          # Streamlit theme configuration
├── .env.example                    # Commented environment variable template
├── pytest.ini                      # Pytest marker configuration
├── requirements.txt                # Pinned Python dependencies
└── LICENSE                         # MIT License
```

---

## Documentation Index

- [`docs/WRITEUP.md`](docs/WRITEUP.md) — One-page technical write-up (Architecture, Human-in-the-Loop, Failure Modes, What's Next).
- [`docs/DESIGN_NOTES.md`](docs/DESIGN_NOTES.md) — Extended engineering notes on LangGraph semantics, Gemini tool-calling findings, and statistical rules.
- [`docs/GRAPH.md`](docs/GRAPH.md) — Four architecture and pipeline Mermaid diagrams with legends.
- [`docs/GRAPH_GENERATED.md`](docs/GRAPH_GENERATED.md) — Auto-generated `StateGraph` Mermaid export.
- [`docs/CODE_WALKTHROUGH.md`](docs/CODE_WALKTHROUGH.md) — File-by-file design rationale and interview Q&A reference.
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — 2–3 minute live walkthrough script and technical Q&A.
- [`SUBMISSION_GUIDE.md`](SUBMISSION_GUIDE.md) — Pre-submission verification, deployment, and submission checklist.
- [`HANDOFF.md`](HANDOFF.md) — Requirement status matrix, live verification findings, and do-not-break invariants.
- [`PROGRESS.md`](PROGRESS.md) — Chronological engineering log and defect resolution record.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Jeypraveen.
