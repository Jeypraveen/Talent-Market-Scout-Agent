# Architecture & Graph Diagrams

Visual reference for the Talent Market Scout Agent's control flow, runtime components, human-in-the-loop pause/resume protocol, and deterministic data pipeline. High-DPI rendered diagrams live in [`docs/images/agent_graph.png`](images/agent_graph.png) and [`docs/images/system_architecture.png`](images/system_architecture.png); for the raw diagram emitted directly by `app.get_graph().draw_mermaid()`, see [`docs/GRAPH_GENERATED.md`](GRAPH_GENERATED.md).

![Compiled LangGraph StateGraph Topology](images/agent_graph.png)

![System Architecture & Deterministic Data Pipeline](images/system_architecture.png)

---

## 1. Agent StateGraph

The compiled `StateGraph` (`src/graph.py`) separates side-effectful LLM nodes (`check_clarity`, `validate_answers`) from zero-side-effect `interrupt()` nodes (`clarify`, `review_plan`) so resuming a thread never re-executes an LLM call.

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

### Graph Legend

| Visual Element | Meaning | Nodes / Edges |
|---|---|---|
| Amber double-bordered box `[[...]]` | Human-in-the-loop pause node (`interrupt()`) | `clarify`, `review_plan` |
| Blue diamond `{...}` | Conditional routing decision in `src/graph.py` | `route_after_clarity`, `route_after_validate`, `route_after_plan`, `evaluate_enough` |
| Green rectangle `[...]` | Cross-run LangGraph `Store` preference node | `recall_preferences`, `remember_preferences` |
| Grey rectangle `[...]` | Standard execution node | `intake`, `check_clarity`, `validate_answers`, `plan_search`, `fetch_postings`, `broaden_search`, `analyse_batch`, `merge_analysis`, `write_brief`, `finalize` |
| Solid arrow `-->` | Unconditional transition | Sequential pipeline edges |
| Dotted arrow `-.->` | Conditional branch | Clarify/skip, plan review, broaden/proceed |
| Thick arrow `==>` | Dynamic parallel fan-out (`Send` API) | `evaluate_enough` to `analyse_batch` |

---

## 2. System Architecture

Both the CLI (`main.py`) and the Streamlit UI (`app.py`) drive the same compiled LangGraph application, sharing the provider factory, checkpointer/store persistence, Adzuna `@tool`, and local SHA-256 disk cache.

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

---

## 3. Clarifying Pause and Resume Sequence

When a request is ambiguous (for example `"Engineer"` in `"Texas"`), `clarify` suspends execution via `interrupt()` and checkpoints the thread; `Command(resume=...)` resumes from `clarify` on the same `thread_id` and updates `state["request"]` before planning the search.

```mermaid
sequenceDiagram
    actor User
    participant App as CLI / Streamlit UI
    participant Graph as LangGraph StateGraph
    participant CP as MemorySaver Checkpointer
    participant LLM as LLM Provider

    User->>App: Submit request ("Engineer", "Texas")
    App->>Graph: invoke(initial_state, config={thread_id})
    Graph->>LLM: check_clarity -> ClarifyingQuestions schema
    LLM-->>Graph: is_clear=false, questions=[Q1, Q2]
    Graph->>CP: clarify calls interrupt({questions}) & saves checkpoint
    Graph-->>App: Return {"__interrupt__": [questions]}
    App-->>User: Show 1-3 clarifying questions

    User->>App: Submit answers ("Software engineer", "Austin, Texas")
    App->>Graph: invoke(Command(resume=answers), same thread_id)
    CP-->>Graph: Restore thread state; interrupt() returns answers
    Graph->>LLM: validate_answers -> AnswerAssessment schema
    LLM-->>Graph: is_vague=false, resolved_role="Software Engineer", resolved_location="Austin, Texas"
    Graph->>Graph: Update request -> plan_search -> fetch_postings -> write_brief
    Graph-->>App: Return structured Market Brief (JSON + Markdown)
    App-->>User: Render brief, metrics, and evidence links
```

---

## 4. Deterministic vs. LLM Data Pipeline

Every quantitative metric in the brief is computed in Python (`[CODE]`). The LLM (`[LLM]`) is restricted to choosing tool-call arguments, classifying per-posting relevance/skills, and drafting prose that passes a post-hoc number-validation guard.

```mermaid
flowchart TD
    P1["[LLM] Search Tool Selection — model bound with adzuna_search chooses title variants and pages"]:::llmStep
    P2["[CODE] Adzuna Fetch & Normalisation — content summary vs full postings artifact; strip tracking query params"]:::codeStep
    P3["[CODE] Two-Pass Deduplication — pass 1 by posting id or URL; pass 2 by normalised (title, company, location)"]:::codeStep
    P4["[LLM] Batched Relevance & Skill Extraction — PostingExtractionBatch filters off-role postings and extracts raw skills"]:::llmStep
    P5["[CODE] Volume Check & Parallel Send Fan-Out — broaden search (up to 2 retries) or split into Send('analyse_batch') slices"]:::codeStep
    P6["[CODE] Deterministic Statistics — exclude predicted pay, annualise, 1.5x IQR outlier filter, quartiles, skill alias merge, outlook proxy"]:::codeStep
    P7["[LLM] Structured Brief Wording — BriefWording drafts prose strictly from pre-formatted currency and percentage strings"]:::llmStep
    P8{"[CODE] Number-Validation Guard — every number above 9 present in facts within 1%?"}:::guardStep
    P8Fallback["[CODE] Deterministic Template Fallback — plain brief built directly from formatted facts"]:::codeStep
    P9["[CODE] Brief Assembly & Verification — stamp confidence tags, true n_postings, up to 5 real evidence URLs into brief.json & brief.md"]:::codeStep

    P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8
    P8 -. "rejected (retry primary, then FALLBACK_MODEL)" .-> P7
    P8 -. "still invalid or LLM unavailable" .-> P8Fallback
    P8 -- "valid" --> P9
    P8Fallback --> P9

    classDef codeStep fill:#DCFCE7,stroke:#15803D,stroke-width:1.5px,color:#14532D
    classDef llmStep fill:#FEF3C7,stroke:#D97706,stroke-width:1.5px,color:#78350F
    classDef guardStep fill:#DBEAFE,stroke:#1D4ED8,stroke-width:2px,color:#1E3A8A
```
