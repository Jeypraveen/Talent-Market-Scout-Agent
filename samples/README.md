# Sample Runs

Both sample directories contain unedited live runs executed against Google Gemini (`gemini-flash-latest`) and the Adzuna Jobs API, audited across all 42 checks by `scripts/verify_brief.py`:

- `clear_run/` (`"Data Analyst"`, `"Bangalore"`): passes straight through without pausing (66 relevant postings out of 292 open jobs, median `INR 1,100,000 per year`, IQR `INR 925,000 - INR 1,525,000 per year` across 8 salaried postings, top skills led by `Reporting`, `AI`, `Data Analytics`, `SQL`, and `Analytics`).
- `ambiguous_run/` (`"Engineer"`, `"Texas"`): pauses at `interrupt()` with two clarifying questions (engineering discipline and Texas city/metro), resumes on the same `thread_id` with `"Software engineer"` and `"Austin, Texas"`, updates `request` to `"Software Engineer"` in `"Austin, Texas"`, and analyses 87 relevant Austin postings out of 1,573 open jobs (median `USD 162,350 per year`, IQR `USD 123,909 - USD 181,787 per year` across 20 salaried postings, top multi-employer skills `AI`, `C++`, `cloud-native`, `Java`, and `C`).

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
