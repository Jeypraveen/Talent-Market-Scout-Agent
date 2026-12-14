# Sample Runs

Both sample directories contain unedited single-run CLI outputs (`main.py --trace`) executed against Groq (`openai/gpt-oss-120b`) and the Adzuna Jobs API, verified across all 42 checks by `scripts/verify_brief.py`:

- `clear_run/` (`"Data Analyst"`, `"Bangalore"`): passes straight through without pausing (43 relevant postings out of 292 open jobs, median `INR 1,100,000 per year`, IQR `INR 900,000 - INR 1,450,000 per year` across 7 salaried postings, top candidate skills `SQL` and `Python`).
- `ambiguous_run/` (`"Engineer"`, `"Texas"`): pauses at `interrupt()` with two clarifying questions (engineering discipline and Texas city/metro), resumes on the same `thread_id` with `"Software Engineer"` and `"Austin, Texas"`, updates `request` to `"Software Engineer"` in `"Austin, Texas"`, and analyses 31 relevant Austin postings out of 1,573 open jobs (median `USD 123,909 per year`, IQR `USD 112,818 - USD 135,000 per year` across 2 non-predicted salaried postings, top multi-employer candidate skills `C++`, `Java`, `Linux`, `Python`, and `3GPP`).

## Visual Sample Preview (`clear_run`: Data Analyst, Bangalore)

![Sample Output: Headline KPIs and Summary](../docs/images/brief.png)

![Sample Output: Confidence-Tagged Insights](../docs/images/brief_insights.png)

![Sample Output: Recommendations and Breakdown Tables](../docs/images/brief_tables.png)

![Sample Output: Top Skills Demand Chart and Exports](../docs/images/brief_chart.png)

## Regenerating Sample Runs

```bash
# Clear request: runs straight through with no pause
python main.py --role "Data Analyst" --location "Bangalore" --trace --out samples/clear_run

# Ambiguous request: triggers interrupt() and resumes via scripted answers
python main.py --role "Engineer" --location "Texas" --trace --out samples/ambiguous_run \
    --answers "Software engineer" "Austin, Texas"
```

## Independent Verification (Zero API Calls)

```bash
python scripts/verify_brief.py samples/clear_run samples/ambiguous_run
```

## Quota Notes

Adzuna's free tier provides a limited request allowance, and Gemini's free tier enforces per-day and per-minute request limits per Google Cloud project. `ADZUNA_CACHE=1` (enabled by default) caches raw Adzuna JSON responses under `.cache/adzuna/` so repeated identical queries incur zero Adzuna API calls.
