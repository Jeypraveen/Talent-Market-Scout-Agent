# Compiled StateGraph (Auto-Generated)

Generated directly from the compiled `StateGraph` by `scripts/generate_graph_diagram.py`. Re-run the script after any change to `src/graph.py`.

**Note on dynamic fan-out:** `analyse_batch` shows no static incoming edge because `evaluate_enough` dispatches batches at runtime via LangGraph's `Send("analyse_batch", ...)` API rather than a static `path_map` entry. See `docs/GRAPH.md` for the complete styled architecture diagrams including the `Send` fan-out.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__(<p>__start__</p>)
	intake(intake)
	recall_preferences(recall_preferences)
	check_clarity(check_clarity)
	clarify(clarify)
	validate_answers(validate_answers)
	plan_search(plan_search)
	review_plan(review_plan)
	fetch_postings(fetch_postings)
	broaden_search(broaden_search)
	analyse_batch(analyse_batch)
	merge_analysis(merge_analysis)
	write_brief(write_brief)
	remember_preferences(remember_preferences)
	finalize(finalize)
	__start__ --> intake;
	broaden_search --> fetch_postings;
	check_clarity -.-> clarify;
	check_clarity -.-> plan_search;
	clarify --> validate_answers;
	fetch_postings -.-> broaden_search;
	intake --> recall_preferences;
	plan_search -.-> fetch_postings;
	plan_search -.-> review_plan;
	recall_preferences --> check_clarity;
	review_plan --> fetch_postings;
	validate_answers -.-> clarify;
	validate_answers -.-> plan_search;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
