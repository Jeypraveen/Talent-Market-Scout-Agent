# Graph (auto-generated)

Generated directly from the compiled `StateGraph` by `scripts/generate_graph_diagram.py` — this cannot drift from `src/graph.py`'s real node/edge wiring the way a hand-drawn diagram could. Re-run the script after any graph change.

**Caveat:** `analyse_batch` appears with no visible incoming edge from `fetch_postings`/`broaden_search` — that edge is a `Send`-based dynamic fan-out (architecture rule #13), which the static graph structure this tool draws from cannot represent (it only knows about `add_edge`/`add_conditional_edges` targets declared via a `path_map`, not Send's runtime-computed targets). `analyse_batch -> merge_analysis` IS shown, since that's a plain edge. See `README.md`'s hand-drawn diagram for the full picture including that edge.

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
