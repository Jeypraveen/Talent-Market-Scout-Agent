# Extended Engineering & Design Notes

Supplementary implementation details supporting the one-page summary in [`docs/WRITEUP.md`](WRITEUP.md).

---

## 1. Why `check_clarity`, `clarify`, and `validate_answers` Are Three Nodes

In LangGraph (`0.6.11`), calling `interrupt(payload)` raises an internal GraphInterrupt exception that halts the superstep and snapshots state to the checkpointer. When the caller invokes `app.invoke(Command(resume=value), config=cfg)` on the same `thread_id`, LangGraph **re-runs the interrupted node function from the very first line**, substituting `value` as the return value of `interrupt()`.

Placing an LLM call or counter increment above `interrupt()` inside `clarify` would cause that LLM call to execute twice (potentially generating different questions on resume than the ones already answered). Splitting the stage into:
1. `check_clarity`: calls `ClarifyingQuestions` once and writes `clarifying_questions` to state,
2. `clarify`: reads `clarifying_questions` and calls `interrupt()` with zero side effects beforehand, and
3. `validate_answers`: evaluates the resumed answers, increments `clarify_rounds`, and writes `resolved_role` / `resolved_location` back into `state["request"]`

guarantees idempotent pause/resume behavior. The optional second pause (`review_plan`) follows the identical zero-side-effect pattern.

---

## 2. Two Empirical `Command(resume=...)` Edge Cases in LangGraph 0.6.11

Testing `review_plan` surfaced two non-obvious runtime behaviors in `langgraph==0.6.11`:
- **`Command(resume=None)` raises `UnboundLocalError`** inside LangGraph's internal resume loop because an internal variable is bound only inside an `if resume is not None:` branch and referenced unconditionally afterwards.
- **`Command(resume={})` fails to resolve the pending interrupt.** LangGraph distinguishes a single dict resume payload from an `{interrupt_id: value}` map by testing whether all keys look like xxh3 hex digests, a predicate that evaluates vacuously `True` on an empty dict `{}`. Consequently, `"approve plan as-is"` uses `Command(resume=True)` rather than `None` or `{}`.

---

## 3. Single-Turn Parallel `bind_tools` vs. Multi-Turn Tool Loops on Gemini

Newer Gemini models attach a cryptographic `thought_signature` to function-call parts that must be echoed verbatim on any subsequent turn in the same tool-calling conversation. In live verification with `langchain-google-genai==2.1.12`, re-invoking a `bind_tools` model after appending a `ToolMessage` failed on turn 2 with `400 INVALID_ARGUMENT: Function call is missing a thought_signature`, even with `thinking_budget=0`.

Additionally:
- `gemini-2.0-flash` and `gemini-2.5-flash` return `404` for newly provisioned keys.
- `gemini-3.5-flash-lite` supports plain text generation but rejects `with_structured_output` and `bind_tools` schemas with `400 INVALID_ARGUMENT`.
- `gemini-flash-latest` supports plain calls, Pydantic `with_structured_output`, and parallel `bind_tools` invocations reliably.

`_tool_calling_fetch` therefore instructs the bound model to emit its full set of parallel `adzuna_search` tool calls (across title variants, pages, or recency windows, capped at `MAX_TOOL_CALLS_PER_FETCH = 6`) in a single model turn per fetch round. If total deduplicated relevant postings remain below `RELEVANT_POSTINGS_THRESHOLD`, `evaluate_enough` routes through `broaden_search` for up to two broadened rounds.

---

## 4. `content_and_artifact` Tool Invocation Contract

`adzuna_search` is decorated with `@tool(response_format="content_and_artifact")` and strips tracking query strings (`?utm_medium=api&utm_source=...`) from `redirect_url` so application IDs never enter saved outputs. Calling `adzuna_search.invoke(plain_args_dict)` returns **only** the `content` string and discards `artifact`; passing the full `ToolCall` dict emitted in `AIMessage.tool_calls` (`{"name": ..., "args": ..., "id": ..., "type": "tool_call"}`) returns a `ToolMessage` carrying both `.content` (compact summary) and `.artifact` (`{"postings": [...], "total_count": int}`).

---

## 5. `Send()` Payload Semantics and Exact Global Percentiles

In LangGraph, `Send("analyse_batch", payload)` passes `payload` as the **entire** input state seen by `analyse_batch` rather than merging `payload` into `AgentState`. Each `analyse_batch` worker emits its slice into `analysis_batches` (`Annotated[list[dict], operator.add]`), and `merge_analysis` (reached via a standard fan-in edge, which receives the full `AgentState`) recombines all slices before running `analysis.build_facts`. Computing medians and IQR bounds on the recombined array ensures batched results (>200 postings) are mathematically identical to unbatched results, avoiding median-of-medians distortion.

---

## 6. `BaseStore` Type-Annotation Injection

LangGraph inspects node function type annotations at compile time to inject the configured `Store`. Declaring `store: Optional[BaseStore] = None` triggers automatic injection, whereas `store: Any = None` receives `None` even when `build_graph(store=store)` is passed a valid `InMemoryStore`. Both `recall_preferences` and `remember_preferences` preserve the `Optional[BaseStore]` annotation and degrade cleanly to no-ops when `store` is `None`.

---

## 7. Confidence Thresholds, Hiring-Outlook Proxy, and Number Guard

- **Confidence tags (`analysis.confidence_tag`):**
  - `High`: `n_postings >= 30` and `consistency >= 0.60` (`30` aligns with `RELEVANT_POSTINGS_THRESHOLD`, so `High` confidence requires meeting the volume target on the backing subset).
  - `Medium`: `n_postings >= 10`.
  - `Low`: `n_postings < 10`.
  - Each deterministic insight key (`demand_volume`, `compensation`, `skills`, `employers`) computes its own backing count `n` and up to 5 most-recent backing posting IDs and URLs (`analysis.insight_support`), independently audited by `scripts/verify_brief.py`.
- **Hiring-outlook score (`analysis.hiring_outlook_value`):** Sums four binary demand indicators (`max(open_jobs_count, n_postings) >= 500`, `top_employer_share >= 0.30`, `pay_disclosure_rate < 0.30`, `median_days_old <= 7`): score `0–1` → `Favourable`, `2` → `Competitive`, `3–4` (or `n_postings < 10`) → `Hard to fill`.
- **Number-validation guard (`analysis.text_has_unauthorised_numbers`):** Recursively collects every numeric leaf across `facts` (plus `round(v * 100)` and `round(v * 100, 1)` for `[0, 1]` rates) and verifies every number `> 9` extracted from LLM prose matches an allowed value within `1%` relative tolerance.
