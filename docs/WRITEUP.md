# Write-up

## Architecture

The graph is a `StateGraph` over one typed `AgentState` (see `src/state.py`,
every field documented). It follows the assessment's reference flow:
`intake` → `check_clarity` → (pause via `clarify`/`validate_answers`, or
skip) → `plan_search` → `fetch_postings` → (`broaden_search` loop, capped at
2 retries, or proceed) → `analyse_batch` (parallel, via `Send`) →
`merge_analysis` → `write_brief` → `finalize`.

Two design choices depart from the literal step order in the assessment,
both to fix logic issues rather than for convenience:

- **Relevance filtering happens inside `fetch_postings`, before the "enough
  postings?" check**, not as a separate downstream step. "Enough" has to
  mean enough *relevant* postings, not enough raw results — filtering
  before the count check is the only ordering that makes the check mean
  what it says.
- **`check_clarity` (LLM call, writes questions) and `clarify` (the actual
  `interrupt()`) are separate nodes.** `interrupt()` re-runs its whole node
  from the top on resume. If the LLM call lived in the same node as the
  pause, it would fire twice — once before the pause, once again on resume.
  Splitting them means `clarify` does nothing but read
  `clarifying_questions` from state and call `interrupt()` — no side
  effects before the pause.

Within `fetch_postings`, the Adzuna fetch is a real `bind_tools` call
(`nodes._tool_calling_fetch`): the model is handed the drafted search plan
and decides, in a single turn, which title variants (and pages/recency
windows, if useful) to call `adzuna_search` with. Verified live that a real
Gemini model does emit several parallel tool calls at once when asked to
decide its whole batch up front.

This is deliberately single-turn rather than a multi-round loop. Gemini
attaches a `thought_signature` to function-call message parts that must be
echoed back unmodified on any later turn, and the installed
`langchain-google-genai` client doesn't round-trip it correctly across a
second `bind_tools` call — a second-round tool call reliably failed with
an API error that no mocked test could have surfaced (see `HANDOFF.md`
§4). The full postings are read off each `ToolMessage.artifact` by code
and never touch the LLM's context either way, which also keeps a large
fetch from blowing the context window regardless of how many postings
come back.

All numbers in the brief — counts, medians, quartiles, confidence tags,
the hiring-outlook proxy — are computed in plain code (`src/analysis.py`).
The LLM's only two jobs are per-posting relevance/skill extraction, and
writing the wording of the brief from a facts JSON it's given. After each
LLM wording call, code checks every number mentioned against the facts
JSON and rejects the response (retry, then fallback model, then a no-LLM
template) if it finds one that doesn't match. This is the main guard
against a model inventing a statistic.

## Human-in-the-loop

The pause is `interrupt()` + `Command(resume=...)` on a `MemorySaver`
checkpointer, keyed by `thread_id`. `main.py`'s CLI loop is a simple
`while "__interrupt__" in result:` — ask the questions, collect answers,
resume on the same thread. A vague answer gets one re-ask
(`clarify_rounds`, capped at 2); after that the agent proceeds anyway and
records the assumption it made in `run_notes`, rather than looping forever
or blocking on an answer that won't get sharper.

## Failure modes

- **Dedupe is title+company+location based** for the second pass, which
  will occasionally merge two genuinely distinct but identically-worded
  postings from the same company/location — a real false merge, caught in
  an early test fixture.
- **Relevance and skill extraction run on Adzuna's truncated description
  snippet**, not the full job description. A posting that's relevant but
  whose snippet happens to be generic could be misjudged.
- **The hiring-outlook value is a proxy with no real supply-side data.**
  It's deliberately simple and explainable in one sentence, but it is not
  a labour-economics model — stated explicitly in every brief's wording.
- **The LLM's wording is only as good as what the facts JSON hands it.**
  If `merge_analysis` computed something wrong, the wording will
  faithfully describe the wrong thing. The number-validation guard catches
  *fabricated* numbers, not *wrong-but-present* ones.
- **Live testing covers Gemini only, across two runs.** Both
  `samples/clear_run/` and `samples/ambiguous_run/` are real,
  independently verified live runs (real Gemini + Adzuna data,
  `scripts/verify_brief.py` passes on every field in both). That testing
  surfaced and fixed two genuine bugs that 50+ mocked tests never caught —
  a number-validation false positive from comparing number strings
  instead of values, and a `bind_tools` multi-turn design that broke
  against a real model's `thought_signature` requirement (both detailed in
  `HANDOFF.md` §4). Two live runs is encouraging, not conclusive:
  OpenAI/Anthropic, >200-posting batching, the second pause, the Store
  stretch goal, and real 429 handling all remain untested against a live
  provider.

## What's next

Every item on the assessment's must-have/good-to-have/stretch/
differentiator list is built, and the core path has been live-verified
twice (see `PROGRESS.md`/`HANDOFF.md` for the full breakdown):

- Run a wider variety of live requests (different roles, locations, niche
  cases, >200 postings) — two live runs prove the pipeline works, not
  that a real model always uses the single-turn tool-calling design well.
- Exercise the second pause and the Store stretch goal against a real
  model — both are mocked-tested only so far.
- If a live run surfaces a wrong number, check `merge_analysis`'s facts
  computation first — it's the single source of truth, and the fix is
  almost certainly there rather than in prompt-tuning the wording.
