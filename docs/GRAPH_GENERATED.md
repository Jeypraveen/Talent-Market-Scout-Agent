# Compiled StateGraph (Auto-Generated)

Generated directly from the compiled `StateGraph` (`src/graph.py`) via `app.get_graph().draw_mermaid()` in `scripts/generate_graph_diagram.py`. Re-run the script after any change to `src/graph.py`.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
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
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> merge_analysis;
	broaden_search --> fetch_postings;
	check_clarity -.-> clarify;
	check_clarity -.-> plan_search;
	clarify --> validate_answers;
	fetch_postings -.-> analyse_batch;
	fetch_postings -.-> broaden_search;
	intake --> recall_preferences;
	merge_analysis --> write_brief;
	plan_search -.-> fetch_postings;
	plan_search -.-> review_plan;
	recall_preferences --> check_clarity;
	remember_preferences --> finalize;
	review_plan --> fetch_postings;
	validate_answers -.-> clarify;
	validate_answers -.-> plan_search;
	write_brief --> remember_preferences;
	finalize --> __end__;
	classDef default fill:#f1f5f9,stroke:#475569,color:#0f172a,line-height:1.2
	classDef first fill:#e2e8f0,stroke:#334155,color:#0f172a
	classDef last fill:#1e3a5f,stroke:#0f2942,color:#ffffff

```
