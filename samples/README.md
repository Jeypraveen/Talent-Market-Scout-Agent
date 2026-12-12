# Sample runs

**Both runs are REAL, live, and independently verified** — real Gemini
(`gemini-flash-latest`) and real Adzuna data, generated and verified
(`scripts/verify_brief.py` → PASS on every field) on 2026-12-12:

- `clear_run/` — `"Data Analyst"`, `"Bangalore"`: goes straight through with no pause (66 relevant postings out of 292 open jobs, median `INR 1,100,000 per year`).
- `ambiguous_run/` — `"Engineer"`, `"Texas"`: triggers the clarifying pause (asks for engineering discipline and Texas city/metro), resumes on the same thread with `"Software engineer"` and `"Austin, Texas"`, updates the search plan to `"Software Engineer"` in `"Austin, Texas"`, and analyses 87 relevant Austin postings out of 1,573 open jobs (median `USD 162,350 per year`, led by Elastic).

Regenerate either one anytime with:

```bash
# Clear request — goes straight through, no pause
python main.py --role "Data Analyst" --location "Bangalore" --trace --out samples/clear_run

# Ambiguous request — triggers the clarifying pause; answer interactively,
# or script it non-interactively:
python main.py --role "Engineer" --location "Texas" --trace --out samples/ambiguous_run \
    --answers "Software engineer" "Austin, Texas"
```

Each run writes `brief.json`, `brief.md`, `questions_asked.md`,
`postings.json`, `posting_skills.json`, and `facts.json`. Verify any run
with:

```bash
python scripts/verify_brief.py samples/clear_run samples/ambiguous_run
```

**Note on API usage**: Adzuna's free tier caps at 25 calls total, and
Gemini's free tier caps at ~20 requests/day per model. Each `main.py` run
makes roughly 4–6 LLM calls (clarify check, extraction, brief wording,
retries) and 1+ Adzuna calls (cached on disk at `.cache/adzuna/` so
identical repeat queries are free) — budget accordingly before running
this repeatedly.
