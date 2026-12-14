# Talent Market Scout Agent

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1E3A5F)
![LangGraph 0.6](https://img.shields.io/badge/LangGraph-0.6.11-1D4ED8)
![LangChain 0.3](https://img.shields.io/badge/LangChain-0.3.30-0F766E)
![Offline Tests](https://img.shields.io/badge/Offline_Tests-85_Passing-15803D)
![License: MIT](https://img.shields.io/badge/License-MIT-475569)

A human-in-the-loop LangGraph and LangChain agent that transforms a hiring request into an evidence-backed talent market brief (open job volume, verified non-predicted compensation benchmarks, most-requested skills, and hiring difficulty) computed deterministically from live Adzuna job postings.

> 💡 **Tip for Reviewers:** To view the video or write-up in a new tab without losing this page, please **Cmd + Click** (For Mac) or **Ctrl + Click** (For Windows) the buttons below.

<br>

[![Watch Demo Video](https://img.shields.io/badge/▶_Watch_Demo_Video-1FA463?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1bNm04sHAu8-hhrfIhhLblULaY-c5X6bv/view?usp=sharing)&emsp;[![Read Technical Write-Up](https://img.shields.io/badge/📄_Read_Technical_Write--Up-1E3A5F?style=for-the-badge&logo=github&logoColor=white)](docs/WRITEUP.md)
<br>

---

## Table of Contents

- [Capabilities & Design Highlights](#capabilities--design-highlights)
- [Architecture & Graph Design](#architecture--graph-design)
- [Web User Interface](#web-user-interface)
- [Quick Start](#quick-start)
- [Configuration & Provider Switching](#configuration--provider-switching)
- [Usage (CLI & Streamlit UI)](#usage-cli--streamlit-ui)
- [Live Verified Sample Runs](#live-verified-sample-runs)
- [Testing & Independent Verification](#testing--independent-verification)
- [Known Limitations](#known-limitations)
- [Project Layout](#project-layout)
- [Documentation Index](#documentation-index)
- [License](#license)

---

## Capabilities & Design Highlights

- **Explicit LangGraph `StateGraph` (`src/graph.py`, `src/state.py`):** 14 single-responsibility nodes over one typed `AgentState` schema with `Annotated` reducers (`operator.add`, `operator.or_`) and two primary conditional routing gates (*Request clear?* and *Enough relevant postings?*).
- **Idempotent Human-in-the-Loop Pause (`interrupt()` + `Command(resume=...)`):** Separates LLM question generation (`check_clarity`) from thread suspension (`clarify`) so resuming on a `MemorySaver` `thread_id` never re-fires an LLM call. `validate_answers` updates `state["request"]` with clarified role and location values and caps re-asking at two rounds (`MAX_CLARIFY_ROUNDS = 2`).
- **Optional Search-Plan Approval Pause (`APPROVE_PLAN=true`):** Enables a second zero-side-effect `interrupt()` checkpoint (`review_plan`) allowing operators to approve or override title variants and location filters before querying Adzuna.
- **Model-Driven Tool Calling (`@tool` + `bind_tools`):** Exposes `adzuna_search` with `response_format="content_and_artifact"` so the bound LLM selects query variants and pages while full posting dicts travel out-of-band in `ToolMessage.artifact` rather than inflating prompt context.
- **Parallel Batching (`ThreadPoolExecutor` + LangGraph `Send`):** Runs multi-batch relevance/skill extraction concurrently (`max_workers=4`) and dispatches >200-posting datasets across parallel `Send("analyse_batch", ...)` workers before recombining in `merge_analysis` for exact global percentiles.
- **100% Code-Computed Statistics & Number-Validation Guard (`src/analysis.py`):** Two-pass cross-round deduplication, exclusion of Adzuna ML-predicted pay (`salary_is_predicted`), `1.5x IQR` outlier filtering, quartiles, case-insensitive skill alias merging requiring 2+ distinct employers (`reporting` / `Reporting`, `OCI` / `Oracle Cloud Infrastructure`), deterministic outlook causation (`outlook_reason`), confidence tags, and up to 5 real posting URLs per insight execute in Python. Post-hoc validation (`text_has_unauthorised_numbers`) rejects any LLM wording containing unverified numbers across a `primary → retry → Groq/FALLBACK_MODEL → deterministic template` chain.
- **Cross-Run Preference Memory (`BaseStore`):** Bookend `recall_preferences` and `remember_preferences` nodes persist preferred reporting currency across independent threads via LangGraph's `Store` interface (`.store.json`).

---

## Architecture & Graph Design

### System Architecture

![System Architecture & Deterministic Data Pipeline](docs/images/system_architecture.png)

### Compiled StateGraph Topology

![Compiled LangGraph StateGraph Topology](docs/images/agent_graph.png)

<details>
<summary><strong>View Interactive Mermaid Source (StateGraph &amp; System Architecture)</strong></summary>

#### Agent StateGraph (Mermaid)

```mermaid
flowchart TD
    START(["START"]):::terminalNode --> intake["intake"]:::normalNode
    intake --> recall_preferences["recall_preferences (Store)"]:::storeNode
    recall_preferences --> check_clarity["check_clarity"]:::normalNode
    check_clarity --> d_clarity{"Request clear?"}:::decisionNode

    d_clarity -. "no (1 to 3 questions)" .-> clarify[["clarify: interrupt()"]]:::pauseNode
    d_clarity -. "yes" .-> plan_search["plan_search"]:::normalNode

    clarify --> validate_answers["validate_answers"]:::normalNode
    validate_answers --> d_validate{"Answers clear or round 2?"}:::decisionNode
    d_validate -. "still vague (round 1)" .-> clarify
    d_validate -. "resolved or max 2 rounds" .-> plan_search

    plan_search --> d_plan{"APPROVE_PLAN enabled?"}:::decisionNode
    d_plan -. "true" .-> review_plan[["review_plan: interrupt()"]]:::pauseNode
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

#### System Architecture (Mermaid)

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

</details>

See [`docs/GRAPH.md`](docs/GRAPH.md) for all four architecture diagrams (including the pause/resume sequence diagram and `[CODE]` vs. `[LLM]` pipeline) and [`docs/GRAPH_GENERATED.md`](docs/GRAPH_GENERATED.md) for the raw diagram exported from `app.get_graph().draw_mermaid()`.

---

### Typed `AgentState` Schema

Each field in `AgentState` (`src/state.py`) declares an explicit reducer policy across its designated pipeline nodes:

| State Field | Type & Reducer | Written By | Purpose |
|---|---|---|---|
| `raw_request` | `str` (last-write) | `intake` | Original user prompt preserved for auditability. |
| `request` | `HiringRequest` (last-write) | `intake`, `recall_preferences`, `validate_answers` | Structured `role`, `location`, `seniority`, `remote`, `currency` (updated when user answers clarifying questions). |
| `clarifying_questions` | `list[str]` (last-write) | `check_clarity`, `validate_answers` | 1–3 targeted questions; empty list signals the request is clear. |
| `user_answers` | `list[str]` (last-write) | `clarify` | Resumed user answers returned from `interrupt()`. |
| `clarify_rounds` | `int` (last-write) | `intake`, `validate_answers` | Clarification round counter, hard-capped at `MAX_CLARIFY_ROUNDS = 2`. |
| `search_plan` | `SearchPlan` (last-write) | `plan_search`, `review_plan`, `broaden_search` | `title_variants`, `location_query`, `country_code`, `max_days_old`, `target_count`. |
| `plan_approved` | `bool` (last-write) | `review_plan` | Records approval from the optional second HITL checkpoint. |
| `postings` | `Annotated[list[JobPosting], operator.add]` | `fetch_postings` | Accumulates deduplicated, relevance-filtered postings across broadening rounds. |
| `posting_skills` | `Annotated[dict[str, list[str]], operator.or_]` | `fetch_postings` | Maps `posting_id -> raw extracted skills` across fetch rounds. |
| `retry_count` | `int` (last-write) | `intake`, `broaden_search` | Search broadening counter, hard-capped at `MAX_RETRIES = 2`. |
| `analysis_batches` | `Annotated[list[dict], operator.add]` | `analyse_batch` | Accumulates parallel slices emitted via `Send("analyse_batch", ...)`. |
| `merged_analysis` | `dict` (last-write) | `merge_analysis` | Single-source-of-truth `facts` JSON computed in Python (`analysis.build_facts`). |
| `brief` | `Brief` (last-write) | `write_brief`, `finalize` | Final validated brief (`summary`, `insights`, `recommendations`, `hiring_outlook`, `run_notes`). |
| `run_notes` | `RunNotes` (last-write) | Pipeline nodes | Questions, answers, open vs. analysed counts, retries, assumptions. |

---

### Structured Output & Statistical Methodology

#### Pydantic Schemas (`src/schemas.py`)

| Schema | Node | Role & Safety Boundary |
|---|---|---|
| `ClarifyingQuestions` | `check_clarity` | Determines `is_clear` and drafts 1–3 targeted questions when role or location is ambiguous. |
| `AnswerAssessment` | `validate_answers` | Evaluates whether answers resolve ambiguity and extracts `resolved_role` / `resolved_location`. |
| `PostingExtractionBatch` | `fetch_postings` | Classifies per-posting `is_relevant` (honouring seniority & remote filters) and extracts canonical skill mentions in bounded 50-posting chunks. |
| `RoleSynonyms` | `broaden_search` | Generates 2-3 alternative job-board title synonyms on retry 1 when an unseen role yields fewer than 30 relevant postings. |
| `ValidatedBrief` | `write_brief` | Validates the complete assembled brief (`summary`, `insights`, `recommendations`, `hiring_outlook`, `run_notes`) through Pydantic v2 before returning. |

#### Confidence Tag Thresholds (`src/analysis.py`)

Each insight key (`demand_volume`, `compensation`, `skills`, `employers`) receives its own true backing count `n` and up to 5 real posting URLs (`analysis.insight_support`):

| Tag | Threshold Rule | Rationale |
|---|---|---|
| **`High`** | `n >= 30` and `consistency >= 0.60` | `30` matches `RELEVANT_POSTINGS_THRESHOLD`; high confidence requires meeting the full sample floor with consistent backing. |
| **`Medium`** | `10 <= n < 30` (or `n >= 30` with `< 0.60` share) | Moderate sample size or partial coverage (e.g., mid-tier skill or partial salary disclosure); share with context. |
| **`Low`** | `n < 10` | Thin sample (e.g., markets where fewer than 10 postings disclose non-predicted pay); directional signal only. |

#### Hiring Outlook Scoring Proxy (`src/analysis.py`)

Because job-board APIs expose demand rather than candidate supply, `hiring_outlook_value` returns `Hard to fill` directly when `n_postings < 10` (with an explicit `"NOT ASSESSED"` placeholder note when `n_postings == 0`) and otherwise sums four transparent demand indicators (`max(open_jobs_count, n_postings) >= 500`, `top_employer_share >= 0.30`, `pay_disclosure_rate < 0.30`, `median_days_old <= 7`), while `outlook_reason` generates the causal explanation deterministically in code:

| Score | Outlook Tier | Interpretation |
|---|---|---|
| `0 – 1` | **`Favourable`** | Moderate posting competition and healthy pay transparency; standard market pay is competitive. |
| `2` | **`Competitive`** | Active multi-employer demand or rapid refresh velocity; competitive pay band and clear JD positioning matter. |
| `3 – 4` (or `n < 10`) | **`Hard to fill`** | Thin/scarce posting volume, concentrated hiring, low pay transparency, or rapid re-posting churn; expect longer time-to-hire. |

---

### Edge-Case & Failure Resilience

| Edge Case | Handling Mechanism | Test Coverage |
|---|---|---|
| **>200 postings** | Concurrent batched extraction (`ANALYSIS_BATCH_SIZE=50`, `ThreadPoolExecutor`) + parallel `Send("analyse_batch", ...)` fan-out and exact global merge in `merge_analysis`. | `tests/test_graph_phase2.py` |
| **Niche roles / zero postings** | Broadens up to 2 times (`RoleSynonyms + drop seniority` → `wider region & 120d window`), rates `<10` postings `Hard to fill` (directional), and logs thin-sample caveats in `run_notes`. | `tests/test_graph_phase1.py`, `tests/test_graph_phase2.py` |
| **Vague request or vague answer** | Pauses via `interrupt()`, re-asks at most once (`MAX_CLARIFY_ROUNDS = 2`), then proceeds with a stated assumption in `run_notes.assumptions`. | `tests/test_graph_phase1.py` |
| **Messy / predicted / missing pay** | Excludes `salary_is_predicted=True`, supports period normalisation (`×2080`/`×260`/`×12`) in `analysis._annualise` (Adzuna search returns annualised figures), drops values outside `[1k, 100M]` and `1.5x IQR`, and handles `0` salaried postings cleanly. | `tests/test_analysis.py` |
| **LLM hallucinated numbers / outage** | `text_has_unauthorised_numbers` strips entity names (`Java 17`) and rejects any number `> 9` outside 1% of `facts`; fails over across `primary → retry → Groq/FALLBACK_MODEL → deterministic Python template`. | `tests/test_analysis.py`, `tests/test_graph_phase2.py` |
| **Jobs API 429 / 5xx / 401 / outage** | Exponential backoff (`Retry-After` / `1s, 2s`) on `429`/`5xx`, immediate fail-fast on `400`/`401`/`403`, full credential redaction (`redact_secrets`), error raise on total API outage, and friendly CLI/Streamlit recovery. | `tests/test_config_and_tools.py`, `tests/test_app_ui.py` |

---

## Web User Interface

`app.py` provides a clean B2B Streamlit interface over the same compiled graph, supporting light and dark themes, custom favicon, multi-question HITL pause/resume on `st.session_state.thread_id`, zero-API sample brief previews, headline KPI cards, compensation and skills tables, skills bar chart, collapsible run notes, friendly error recovery across five failure categories, and JSON/Markdown downloads.

![Talent Market Scout: Streamlit Web UI](docs/images/form.png)

---

## Quick Start

Prerequisites: Python 3.10+ (verified on Python 3.13), an LLM API key (Gemini, OpenAI, or Anthropic), and free Adzuna API credentials.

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

Edit `.env` to set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and the API key matching `LLM_PROVIDER` (`GEMINI_API_KEY` by default).

---

## Configuration & Provider Switching

Every environment variable read by `src/config.py` and `src/tools.py` is documented below and in [`.env.example`](.env.example). On Streamlit Community Cloud, the same keys are read automatically from `secrets.toml`.

| Variable | Required | Default | Description |
|---|---|---|---|
| `LLM_PROVIDER` | No | `gemini` | Active LLM provider: `gemini`, `openai`, `anthropic`, or `groq`. |
| `LLM_MODEL` | Conditional | `gemini-flash-latest` (for `gemini`) | Model name for `LLM_PROVIDER`. Required explicitly for `openai` (e.g. `gpt-4o-mini`) and `anthropic` (e.g. `claude-haiku-4-5-20251001`). |
| `FALLBACK_PROVIDER` | No | *(empty)* | Optional provider used when the primary hits a quota (429), auth, or validation failure. Defaults to Groq automatically when `GROQ_API_KEY` is set. |
| `FALLBACK_MODEL` | No | *(empty)* | Optional model name for the fallback provider. |
| `GEMINI_API_KEY` | When `LLM_PROVIDER=gemini` | *(empty)* | Google AI Studio key (`https://aistudio.google.com/app/apikey`). |
| `GROQ_API_KEY` | For automatic fallback (or `LLM_PROVIDER=groq`) | *(empty)* | Groq free-tier key (`https://console.groq.com/keys`). |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq model used for fallback (supports structured output and tool calling). |
| `OPENAI_API_KEY` | When `LLM_PROVIDER=openai` | *(empty)* | OpenAI API key (`https://platform.openai.com/api-keys`). |
| `ANTHROPIC_API_KEY` | When `LLM_PROVIDER=anthropic` | *(empty)* | Anthropic API key (`https://console.anthropic.com/settings/keys`). |
| `ADZUNA_APP_ID` | Yes (live runs) | *(empty)* | Adzuna application ID (`https://developer.adzuna.com/`). |
| `ADZUNA_APP_KEY` | Yes (live runs) | *(empty)* | Adzuna application secret key (`https://developer.adzuna.com/`). |
| `APPROVE_PLAN` | No | `false` | `true` enables the second HITL pause (`review_plan`) prior to fetching postings. |
| `RELEVANT_POSTINGS_THRESHOLD` | No | `30` | Minimum deduplicated, relevant postings required to skip `broaden_search`. |
| `ANALYSIS_BATCH_SIZE` | No | `50` | Postings per extraction chunk and parallel `Send` slice. |
| `ADZUNA_CACHE` | No | `1` | `1` caches raw Adzuna responses in `.cache/adzuna/`; `0` forces live HTTP calls. |
| `ADZUNA_CACHE_TTL_HOURS` | No | `72` | Hours before cached Adzuna responses expire on disk. |
| `STORE_FILE` | No | `.store.json` | Local JSON file persisting cross-run `Store` preferences (such as currency). |

### Switching Providers (Zero Code Changes)

`get_llm()` in `src/config.py` is the sole model constructor across the repository:

- **Google Gemini:** `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-flash-latest`, `GEMINI_API_KEY=...`
- **OpenAI:** `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini`, `OPENAI_API_KEY=...`
- **Anthropic:** `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-haiku-4-5-20251001`, `ANTHROPIC_API_KEY=...`
- **Groq (primary):** `LLM_PROVIDER=groq`, `GROQ_API_KEY=...`, `GROQ_MODEL=openai/gpt-oss-120b`

### Automatic Fallback (Gemini quota exhausted)

Set `GROQ_API_KEY` in `.env` and every LLM call site (clarification, answer validation, tool selection, batch extraction, and brief wording) retries once on the primary model and then fails over to Groq on a `429` quota, rate-limit, or auth error. Quota and auth errors skip the primary retry so the failover takes about two seconds. Override with `FALLBACK_PROVIDER` / `FALLBACK_MODEL` for any other provider. If neither is configured, the brief falls back to the deterministic Python template.

---

## Usage (CLI & Streamlit UI)

### Command-Line Interface (`main.py`)

```bash
# 1. Clear request: executes end-to-end without pausing
python main.py --role "Data Analyst" --location "Bangalore"

# 2. Ambiguous request: pauses via interrupt() and prompts interactively in the terminal
python main.py --role "Engineer" --location "Texas"

# 3. Non-interactive scripted resume + per-node checkpoint trace
python main.py --role "Engineer" --location "Texas" \
    --answers "Software engineer" "Austin, Texas" \
    --trace --out output/austin_swe

# 4. Optional seniority, remote, and currency constraints (currency remembered across runs via Store)
python main.py --role "Data Analyst" --location "Bangalore" --seniority "Senior" --remote true --currency INR
```

Each run writes `brief.json`, `brief.md`, `questions_asked.md`, `postings.json`, `posting_skills.json`, and `facts.json` (plus `trace.json` when `--trace` is enabled) to `--out` (default `output/`).

### Web User Interface (`app.py`)

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Includes two zero-API sample preview buttons below the request form so reviewers can inspect complete market briefs without spending API quota.

---

## Live Verified Sample Runs

Both directories under [`samples/`](samples/) contain single-run live CLI outputs (`main.py --trace`) executed against Groq (`openai/gpt-oss-120b`) and the Adzuna Jobs API, verified across 42 checks each by `scripts/verify_brief.py`:

| Metric / Execution Detail | [`samples/clear_run/`](samples/clear_run/brief.md) | [`samples/ambiguous_run/`](samples/ambiguous_run/brief.md) |
|---|---|---|
| **Initial Request** | `"Data Analyst"`, `"Bangalore"` | `"Engineer"`, `"Texas"` |
| **HITL Pause Triggered?** | No (0 questions asked) | Yes (2 questions asked; resumed on same `thread_id`) |
| **Clarified Scope** | `Data Analyst`, `Bangalore` (`in`) | `Software Engineer`, `Austin, Texas` (`us`) |
| **Adzuna Open Jobs / Analysed** | `292` open / `37` relevant analysed | `1,632` open / `39` relevant analysed |
| **Non-Predicted Salaried Postings** | `5` disclosed (`13.5%`, `0` predicted) | `1` disclosed (`2.6%`, `38` predicted excluded) |
| **Median Annual Salary** | `INR 950,000 per year` | `USD 135,000 per year` |
| **Recommended Band (IQR)** | `INR 750,000 - INR 1,100,000 per year` | `insufficient pay disclosure (<5 salaried postings)` |
| **Top Skills Extracted** | `SQL`, `Data Science`, `Python` | `C`, `C++`, `Java`, `Linux`, `Python` |
| **Hiring Outlook** | `Favourable` (`1 of 4` pressure signals) | `Competitive` (`2 of 4` pressure signals) |

### Sample Output Views (`samples/clear_run`: Data Analyst, Bangalore)

#### 1. Headline Metrics, Executive Summary, and Hiring Outlook

![Sample Output: Headline KPIs, Summary, and Hiring Outlook](docs/images/brief.png)

#### 2. Evidence-Backed Insights with Confidence Tags and Posting Sources

![Sample Output: Confidence-Tagged Insights and Traceable Source Links](docs/images/brief_insights.png)

#### 3. Campaign Recommendations and Compensation & Skills Tables

![Sample Output: Recommendations, Salary Percentiles, and Skills Table](docs/images/brief_tables.png)

#### 4. Top Skills Demand Chart, Run Notes, and JSON / Markdown Exports

![Sample Output: Top Skills Bar Chart, Run Notes, and Export Actions](docs/images/brief_chart.png)

### Markdown Excerpt (`samples/ambiguous_run/brief.md`)

```markdown
# Talent Market Brief: Software Engineer - Austin, Texas

## Summary
Caution: too few local postings were found, so the figures below cover Texas rather than only Austin, Texas. In Austin, Texas, 39 relevant postings were analysed out of 1,632 open market matches. Median salary is USD 135,000 per year, though compensation data comes from only one salaried posting. The hiring outlook is Competitive.

## Insights
- **[High]** 39 relevant postings were analysed out of 1,632 open market matches. _(based on 39 postings)_
  - Evidence: [1](https://www.adzuna.com/land/ad/6000488072), [2](https://www.adzuna.com/land/ad/5998828794), [3](https://www.adzuna.com/land/ad/5998828680), [4](https://www.adzuna.com/land/ad/5998727785), [5](https://www.adzuna.com/land/ad/5996789173)
- **[Low]** Compensation data is based on a single salaried posting, with a median salary of USD 135,000 per year and a pay disclosure rate of 2.6%. _(based on 1 postings)_
  - Evidence: [1](https://www.adzuna.com/land/ad/5975947797)
- **[Low]** The most frequently required skills are C (4 postings), C++ (4 postings), Java (3 postings), Linux (3 postings), and Python (3 postings). _(based on 8 postings)_
  - Evidence: [1](https://www.adzuna.com/land/ad/6000488072), [2](https://www.adzuna.com/land/ad/5996789173), [3](https://www.adzuna.com/land/ad/5996234281), [4](https://www.adzuna.com/land/ad/5993735106), [5](https://www.adzuna.com/land/ad/5989978241)

## Recommendations
- **Job title:** Software Engineer
- **Salary band:** insufficient pay disclosure (1 salaried postings; median USD 135,000 per year)
- **Top skills to lead the JD with:** C, C++, Java, Linux, Python

## Hiring Outlook
**Competitive** - Rated Competitive with 2 of 4 demand-pressure signals firing (1,632 open market matches (high market demand); only 2.6% of postings disclosing pay); a demand-side proxy only, with no candidate-supply data.
```

---

## Testing & Independent Verification

### 1. Offline Test Suite (Default: Zero API Keys, Zero Network)

```bash
pytest -q
```

Executes **85 offline tests** (`85 passed, 3 skipped` in ~4.4s) using `ScriptedStructuredLLM` and mocked Adzuna tool artifacts.

### 2. Opt-In Live Smoke Suite (`pytest -m live`)

Live checks in `tests/test_live_smoke.py` are skipped unless `-m live` is passed explicitly:

| Command | External Calls | Verification Target |
|---|---|---|
| `pytest -q -m live -k location_map` | **0 LLM, 0 Adzuna** | Resolves 20 cities, states, and countries across `map_location_to_country`. |
| `pytest -q -m live -k llm` | **3 LLM, 0 Adzuna** | Tests plain generation, `with_structured_output`, and `bind_tools` against the live model (fails over to Groq on Gemini quota errors). |
| `pytest -q -m live -k adzuna` | **0 LLM, 1 Adzuna** | Makes **1 live Adzuna call** (`results_per_page=1`) and asserts every required schema field. |

### 3. Raw-Posting Brief Reproducibility Verifier

```bash
python scripts/verify_brief.py samples/clear_run samples/ambiguous_run
```

Reproduces every count, salary quartile, IQR outlier count, outlook tier and causal reason, top-skill ranking, per-insight denominator, confidence tag, prose number check, and evidence URL mapping from `postings.json` and `posting_skills.json` using the production formulas in `src/analysis.py`.

---

## Known Limitations

- **Adzuna predicted & annualised salaries:** Adzuna search endpoints report salaries already annualised and flag ML-imputed estimates with `salary_is_predicted="1"`. Predicted estimates are excluded from compensation medians, quartiles, and disclosure rates (`n_salary_predicted`); hourly/daily/monthly conversion helpers in `src/analysis.py` cover custom or offline posting feeds.
- **Description snippet length:** Adzuna search endpoints return truncated description snippets rather than full job descriptions, so extracted skills reflect requirements surfaced in titles and lead summaries.
- **Static cross-currency FX conversion:** Adzuna reports salaries in each country's native currency (`COUNTRY_CURRENCY`). When a different currency is requested (or recalled from `Store`), compensation benchmarks convert via deterministic static USD-pivot reference rates (`USD_EXCHANGE_RATES`) and log the applied rate in `run_notes.assumptions`.
- **Demand-side hiring outlook:** Public job-board APIs provide no applicant-supply telemetry, so `Favourable` / `Competitive` / `Hard to fill` is computed as an explicit demand-side proxy.
- **Country coverage:** `map_location_to_country` supports 19 Adzuna country markets via whole-word matching; unsupported locations return a clean zero-posting brief rather than guessing a country code.
- **Single-turn parallel tool selection:** `_tool_calling_fetch` requests parallel `adzuna_search` calls in one model turn per fetch round to avoid `thought_signature` multi-turn round-trip issues in `langchain-google-genai` on newer Gemini models, using `broaden_search` for multi-round query expansion.

---

## Project Layout

```text
.
├── app.py                          # Streamlit B2B web UI
├── main.py                         # CLI entry point with interrupt/resume loop
├── assets/
│   └── favicon.png                 # Custom corporate analytics icon
├── docs/
│   ├── WRITEUP.md                  # One-page technical write-up (Deliverable 3)
│   ├── DESIGN_NOTES.md             # Extended LangGraph & Gemini protocol notes
│   ├── GRAPH.md                    # Four architecture & pipeline diagrams
│   ├── GRAPH_GENERATED.md          # Raw compiled StateGraph Mermaid export
│   └── images/                     # High-DPI architecture diagrams & UI preview
├── samples/
│   ├── clear_run/                  # Live verified run ("Data Analyst", "Bangalore")
│   └── ambiguous_run/              # Live verified run ("Engineer", "Texas" -> Austin SWE)
├── scripts/
│   ├── verify_brief.py             # Independent raw-posting brief auditor
│   └── generate_graph_diagram.py   # Exports docs/GRAPH_GENERATED.md
├── src/
│   ├── state.py                    # Typed AgentState and sub-schemas
│   ├── config.py                   # Env/secrets loader, country map, get_llm() factory
│   ├── schemas.py                  # Flat Pydantic v2 structured-output schemas
│   ├── tools.py                    # adzuna_search @tool, disk cache, 429/5xx backoff
│   ├── analysis.py                 # Dedupe, pay stats, IQR, skills, outlook, number guard
│   ├── nodes.py                    # 14 graph nodes & routing functions
│   ├── graph.py                    # StateGraph wiring, MemorySaver, and BaseStore
│   ├── render.py                   # Markdown brief renderer
│   └── skill_aliases.json          # Canonical skill alias map
└── tests/                          # 85 offline tests + 3 opt-in @pytest.mark.live tests
```

---

## Documentation Index

| Document | Purpose |
|---|---|
| [Demo Video Walkthrough (2-3 min)](https://drive.google.com/file/d/1bNm04sHAu8-hhrfIhhLblULaY-c5X6bv/view?usp=sharing) | **Live walkthrough video** covering System Architecture, Human-in-the-Loop execution, Market Brief phases, and Sample Runs. |
| [`docs/WRITEUP.md`](docs/WRITEUP.md) | **One-page technical write-up** covering Architecture, Human-in-the-Loop, Failure Modes, and What's Next. |
| [`docs/GRAPH.md`](docs/GRAPH.md) | Visual architecture reference: `StateGraph`, System Topology, HITL Sequence, and `[CODE]` vs. `[LLM]` Pipeline. |
| [`docs/GRAPH_GENERATED.md`](docs/GRAPH_GENERATED.md) | Raw `StateGraph` Mermaid topology exported directly via `scripts/generate_graph_diagram.py`. |
| [`docs/DESIGN_NOTES.md`](docs/DESIGN_NOTES.md) | Deep-dive notes on `interrupt()` idempotency, `Send()` state semantics, `BaseStore` injection, and Gemini tool calling. |
| [`samples/README.md`](samples/README.md) | Summary, visual walkthrough, and verification commands for both live sample runs. |

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Jeypraveen.
