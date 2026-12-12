# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data
Analyst, Bangalore") into an evidence-backed market brief: how many jobs are
open, what they pay, what skills employers want, and how hard the role will
be to fill — built for Joveo's AI Enablement Intern technical assessment.

## Demo

**[Demo walkthrough video](#)** — _link to be added_

## What it does

Given a role and location, the agent:
1. Asks clarifying questions if the request is ambiguous (e.g. "Engineer" —
   software, civil, mechanical? "Texas" — which city, or the whole state?),
   pausing with LangGraph's `interrupt()` and resuming on the same thread.
2. Plans a search, then the model itself decides how to call the [Adzuna](https://developer.adzuna.com/) jobs API (a real `bind_tools` loop — title variants, pages, recency window are the model's call, not hard-coded), with results deduped and filtered for relevance.
3. If there aren't enough relevant postings, broadens the search (synonyms,
   then wider location/recency) up to twice, then proceeds anyway.
4. Analyses demand/volume, compensation, and skills — all numbers computed
   in code, never by the LLM — splitting into parallel batches via
   LangGraph's `Send` API once postings exceed 200.
5. Writes a structured brief (summary, confidence-tagged insights,
   recommendations, a rule-based hiring-outlook proxy, and run notes) as
   both JSON and Markdown, with every number in the LLM's wording validated
   against the underlying facts.

## Architecture & Graph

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

See [`docs/GRAPH.md`](docs/GRAPH.md) for all four architecture diagrams (including the pause/resume sequence diagram and the `[CODE]` vs `[LLM]` data pipeline), and [`docs/GRAPH_GENERATED.md`](docs/GRAPH_GENERATED.md) for the raw diagram generated directly from the compiled `StateGraph` via `scripts/generate_graph_diagram.py`.

## Setup (clean machine)

```bash
git clone <this-repo-url>
cd talent-market-scout-agent
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`:
- A free **Gemini** key: https://aistudio.google.com/app/apikey (or switch
  `LLM_PROVIDER` to `openai`/`anthropic` and set that provider's key instead)
- A free **Adzuna** key: https://developer.adzuna.com/

## Run it

```bash
# Clear request — straight through, no pause
python main.py --role "Data Analyst" --location "Bangalore"

# Ambiguous request — pauses for clarifying questions (type answers when prompted)
python main.py --role "Engineer" --location "Texas"

# Or script the answers non-interactively (used for the sample runs in samples/):
python main.py --role "Engineer" --location "Texas" --answers "Software engineer" "Austin, Texas"
```

Output goes to `./output/` by default (`--out` to change it): `brief.json`,
`brief.md`, `questions_asked.md`.

## Provider switching

Set `LLM_PROVIDER=openai` or `LLM_PROVIDER=anthropic` in `.env`, set
`LLM_MODEL` to that provider's model name, and set the matching
`OPENAI_API_KEY`/`ANTHROPIC_API_KEY`. `src/config.py`'s `get_llm()` is the
only place in the codebase a model is constructed — nothing else needs to
change.

## Extras

- **Web UI**: `streamlit run app.py` — same graph, a form instead of a CLI prompt.
- **Currency memory (stretch goal)**: if you don't specify `--currency`, the
  agent checks a LangGraph `Store` for one remembered from a previous run,
  persisted to `.store.json` next to the project (gitignored). Delete that
  file to forget it.
- **Per-node run trace**: `python main.py ... --trace` additionally writes
  `trace.json` — which node changed which state fields, in order.
- **Verify a brief independently**: `python scripts/verify_brief.py samples/clear_run`
  recomputes every number in a brief from its raw postings and reports
  pass/fail per field.
- **Auto-generated graph diagram**: `python scripts/generate_graph_diagram.py`
  writes `docs/GRAPH_GENERATED.md` directly from the compiled graph object.

## Tests

```bash
pytest tests/ -v
```

All tests mock the LLM (`ScriptedStructuredLLM` in `tests/conftest.py`) and
the Adzuna tool — no network access or API keys needed to run the suite.

## Known limitations

- **Adzuna salary data**: many postings have ML-*predicted* (not disclosed)
  salaries; these are excluded from pay statistics and the disclosure rate,
  and reported separately (`n_salary_predicted` in the brief's facts).
- **No currency conversion**: the brief reports pay in whatever currency
  Adzuna's country returns; if you ask for a different currency, the run
  notes say so rather than silently converting.
- **Truncated descriptions**: Adzuna returns a snippet, not the full job
  description, so skill extraction only sees what's in that snippet.
- **Hiring outlook is a proxy, not real supply data**: Adzuna has no
  candidate-supply signal, so "Favourable/Competitive/Hard to fill" is a
  transparent, rule-based proxy from volume, employer concentration, pay
  disclosure, and recency — stated as such in every brief.
- **Country support**: only the countries in `src/config.py`'s
  `COUNTRY_MAP` are recognised; an unsupported location returns an honest
  "no postings could be fetched" brief instead of crashing or guessing.
- **`gemini-2.0-flash`/`gemini-2.5-flash` are deprecated/restricted by
  Google for new users as of this writing**; use `gemini-flash-latest`
  (confirmed live-working with the pinned `langchain-google-genai`
  version — see `HANDOFF.md` section 4 for what else was tried and why).
- **Gemini's `bind_tools` loop is deliberately single-turn, not multi-turn**:
  a real Gemini model's `thought_signature` isn't round-tripped correctly
  by the client library across a second tool-calling turn, so the model
  decides its whole batch of calls in one turn instead (verified live that
  it does emit multiple parallel tool calls when asked to) — see
  `nodes._tool_calling_fetch`'s docstring.
- All automated tests mock both providers (see `tests/`), by design — but
  both `samples/clear_run/` and `samples/ambiguous_run/` are genuine live
  runs (real Gemini + Adzuna), independently verified field-by-field via
  `scripts/verify_brief.py`. See `samples/README.md` for details.

## Project layout

```
src/
  state.py       typed graph state
  config.py      env config + get_llm() provider factory
  schemas.py     Pydantic structured-output schemas
  tools.py       Adzuna @tool
  analysis.py    all numeric computation (dedupe, stats, confidence, outlook)
  nodes.py       graph node functions
  graph.py       StateGraph wiring
  render.py      brief -> Markdown
main.py          CLI with the interrupt/resume loop
tests/           pytest suite (mocked LLM + Adzuna)
samples/         two example runs
docs/            write-up, demo script, code walkthrough
```

See `docs/WRITEUP.md` for architecture/HITL/failure-mode detail,
`HANDOFF.md` for what's tested vs. not and the live test plan, and
`SUBMISSION_GUIDE.md` for testing this yourself, recording the demo,
pushing to GitHub, and (optionally) deploying to Streamlit Community Cloud.
