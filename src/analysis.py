"""All numbers in the brief come from here, in plain code — never from an LLM.
(architecture rule #9). The LLM's only jobs are per-posting skill/relevance
extraction (schemas.PostingExtraction) and wording (schemas.BriefWording),
both downstream of the facts JSON this module produces.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from typing import Optional

_ALIAS_PATH = os.path.join(os.path.dirname(__file__), "skill_aliases.json")
with open(_ALIAS_PATH, encoding="utf-8") as _f:
    _RAW_ALIASES: dict[str, str] = json.load(_f)
# normalise alias keys so lookup is case/space-insensitive
SKILL_ALIASES = {k.strip().lower(): v for k, v in _RAW_ALIASES.items()}

# Bounds for "plausibly an annual salary" sanity filtering, post-normalisation.
# Anything outside this is treated as bad data and excluded, with a count of
# how many were dropped reported in run_notes (never silently).
MIN_PLAUSIBLE_ANNUAL = 1_000
MAX_PLAUSIBLE_ANNUAL = 100_000_000  # 10 crore INR; IQR filtering handles tighter per-market outliers


# ---------------------------------------------------------------------------
# Dedupe
# ---------------------------------------------------------------------------

def _normalise_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def dedupe_postings(postings: list[dict]) -> list[dict]:
    """First pass: dedupe by Adzuna id or url (handles the same posting
    returned twice by overlapping title-variant/page queries). Second pass:
    dedupe by normalised (title, company, location) OR (company, title,
    description[:180]) when a description is present — catches the same job
    re-posted under a fresh id or across slightly different borough labels."""
    seen_keys: set[str] = set()
    seen_triples: set[tuple[str, str, str]] = set()
    seen_desc_triples: set[tuple[str, str, str]] = set()
    out: list[dict] = []
    for p in postings:
        id_key = p.get("id") or p.get("url", "")
        if id_key and id_key in seen_keys:
            continue
        norm_title = _normalise_text(p.get("title", ""))
        norm_company = _normalise_text(p.get("company") or "")
        norm_loc = _normalise_text(p.get("location", ""))
        norm_desc = _normalise_text((p.get("description") or "")[:180])
        triple = (norm_title, norm_company, norm_loc)
        if triple in seen_triples:
            continue
        desc_triple = (norm_company, norm_title, norm_loc, norm_desc) if norm_desc else None
        if desc_triple and desc_triple in seen_desc_triples:
            continue
        if id_key:
            seen_keys.add(id_key)
        seen_triples.add(triple)
        if desc_triple:
            seen_desc_triples.add(desc_triple)
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Salary normalisation
# ---------------------------------------------------------------------------

def _annualise(value: float, period: Optional[str]) -> float:
    if period == "hourly":
        return value * 2080
    if period == "daily":
        return value * 260
    if period == "monthly":
        return value * 12
    return value  # already annual, or unknown -> assume annual


def non_predicted_salaried_postings(postings: list[dict]) -> list[dict]:
    """Postings with a real (non-predicted) salary figure, annualised.
    Adzuna's `salary_is_predicted` flag marks ML-estimated salaries, which
    must be excluded from pay statistics and the disclosure rate (rule #7)."""
    out = []
    for p in postings:
        if p.get("salary_is_predicted"):
            continue
        smin, smax = p.get("salary_min"), p.get("salary_max")
        if smin is None and smax is None:
            continue
        period = p.get("salary_period", "annual")
        mid = ((smin or smax) + (smax or smin)) / 2
        out.append({**p, "_annual_mid": _annualise(mid, period)})
    return out


def iqr_filter(values: list[float]) -> tuple[list[float], int]:
    """Drop absurd values outside [MIN,MAX] plausibility bounds, then outside
    1.5*IQR of what remains. Returns (kept_values, n_excluded)."""
    plausible = [v for v in values if MIN_PLAUSIBLE_ANNUAL <= v <= MAX_PLAUSIBLE_ANNUAL]
    n_excluded = len(values) - len(plausible)
    if len(plausible) < 4:
        return plausible, n_excluded
    s = sorted(plausible)
    q1 = median(s[: len(s) // 2])
    q3 = median(s[(len(s) + 1) // 2:])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    kept = [v for v in plausible if lo <= v <= hi]
    n_excluded += len(plausible) - len(kept)
    return kept, n_excluded


def quartiles(values: list[float]) -> tuple[float, float, float]:
    """Returns (q1, median, q3) using the same split as iqr_filter for
    consistency between the outlier report and the reported band."""
    if not values:
        return (0.0, 0.0, 0.0)
    s = sorted(values)
    if len(s) == 1:
        return (s[0], s[0], s[0])
    q1 = median(s[: len(s) // 2])
    q3 = median(s[(len(s) + 1) // 2:])
    return (q1, median(s), q3)


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------

def merge_skill_aliases(raw_skill: str) -> str:
    key = raw_skill.strip().lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    dehyphen = key.replace("-", " ")
    if dehyphen in SKILL_ALIASES:
        return SKILL_ALIASES[dehyphen]
    return raw_skill.strip()


def count_skills(postings_skills: list[list[str]]) -> Counter:
    """Each posting contributes each distinct (alias-merged) skill at most
    once, per the PDF's 'counted once per posting' rule. Matching is
    case-insensitive (so 'reporting' and 'Reporting' are one skill) and the
    first spelling seen (or the alias canonical form) is the display name."""
    counts: Counter = Counter()
    display: dict[str, str] = {}
    for skills in postings_skills:
        keys = set()
        for s in skills:
            if not s.strip():
                continue
            name = merge_skill_aliases(s)
            display.setdefault(name.casefold(), name)
            keys.add(name.casefold())
        counts.update(keys)
    return Counter({display[k]: v for k, v in counts.items()})


# ---------------------------------------------------------------------------
# Confidence tags
# ---------------------------------------------------------------------------

def confidence_tag(n_postings: int, consistency: float = 1.0) -> str:
    """High: n>=30 and the finding holds for >=60% of those postings.
    Medium: n>=10 (any consistency). Else Low.
    Thresholds are a candidate judgement call (the PDF leaves this open) —
    justified in docs/WRITEUP.md: 30 is the volume floor we also use for
    'enough postings' in the fetch loop, so a High-confidence insight always
    means we stopped broadening because we already had enough signal."""
    if n_postings >= 30 and consistency >= 0.6:
        return "High"
    if n_postings >= 10:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Hiring outlook (rule-based proxy — no supply-side data exists)
# ---------------------------------------------------------------------------

def hiring_outlook_value(
    n_postings: int,
    top_employer_share: float,
    pay_disclosure_rate: float,
    median_days_old: float,
    open_jobs_count: int = 0,
) -> str:
    """Transparent, explainable-in-one-sentence proxy from market volume,
    employer concentration, pay disclosure, and recency. Adzuna has no
    supply-side (candidate) data, so this is explicitly a demand-side proxy —
    the brief must say so (rule #12). Volume uses `max(open_jobs_count,
    n_postings) >= 500` (market demand) rather than sample fetch count so the
    tier does not flip depending on how many pages were fetched."""
    score = 0
    if n_postings < 10:
        return "Hard to fill"
    market_volume = max(open_jobs_count, n_postings)
    if market_volume >= 500:
        score += 1
    if top_employer_share >= 0.3:
        score += 1  # one or few employers hoovering up postings = harder to fill
    if pay_disclosure_rate < 0.3:
        score += 1  # low disclosure often correlates with harder-to-fill/niche roles
    if median_days_old <= 7:
        score += 1  # fresh postings re-advertised quickly = churn / hard to fill

    if score >= 3:
        return "Hard to fill"
    if score <= 1:
        return "Favourable"
    return "Competitive"


def outlook_reason(facts: dict, fmt: dict) -> str:
    """One-line reason built in code from the SAME four signals that
    hiring_outlook_value scored, so the stated reason can never contradict
    the rule (an LLM asked to explain a score it cannot see invents causes)."""
    n = facts["n_postings"]
    if n == 0:
        return (
            "NOT ASSESSED: no postings were retrieved for this query, so this tier is "
            "a required-enum placeholder and says nothing about talent supply."
        )
    if n < 10:
        return (f"Only {n} relevant postings were found, too few to judge demand; "
                "treat as directional only (demand-side proxy, no candidate-supply data).")
    hits = []
    market_vol = max(facts.get("open_jobs_count", 0), n)
    if market_vol >= 500:
        hits.append(f"{fmt['open_jobs']} open market matches (high market demand)")
    if facts["top_employer_share"] >= 0.3:
        hits.append(f"one employer holding {fmt['top_employer_share']} of postings")
    if facts["pay_disclosure_rate"] < 0.3:
        hits.append(f"only {fmt['pay_disclosure']} of postings disclosing pay")
    if facts["median_days_old"] <= 7:
        hits.append("a median posting age of 7 days or less")
    why = f"{len(hits)} of 4 demand-pressure signals firing"
    if hits:
        why += " (" + "; ".join(hits) + ")"
    return (f"Rated {facts['hiring_outlook_value']} with {why}; "
            "a demand-side proxy only, with no candidate-supply data.")


# ---------------------------------------------------------------------------
# Facts JSON — the single source of truth handed to the LLM for wording
# ---------------------------------------------------------------------------

def build_facts(
    postings: list[dict],
    postings_skills: dict[str, list[str]],
    open_jobs_count: int,
    as_of: Optional[datetime] = None,
) -> dict:
    """postings: deduped + relevant postings actually analysed.
    postings_skills: posting_id -> extracted skill list (from the LLM).
    open_jobs_count: Adzuna's own total match count (NOT len(postings)).
    as_of: optional UTC timestamp anchor so offline verification of saved runs
    is deterministic across future calendar days."""
    n = len(postings)
    salaried = non_predicted_salaried_postings(postings)
    raw_values = [p["_annual_mid"] for p in salaried]
    kept_values, n_excluded_outliers = iqr_filter(raw_values)
    q1, med, q3 = quartiles(kept_values)

    n_predicted = sum(1 for p in postings if p.get("salary_is_predicted"))
    pay_disclosure_rate = (len(kept_values) / n) if n else 0.0

    employers = Counter(p.get("company") for p in postings if p.get("company"))
    top_employers = sorted(employers.items(), key=lambda kv: (-kv[1], str(kv[0]).casefold()))[:5]
    top_employer_share = (top_employers[0][1] / n) if (top_employers and n) else 0.0

    now = as_of or datetime.now(timezone.utc)
    ages_days = []
    for p in postings:
        try:
            created = datetime.fromisoformat(p["created"].replace("Z", "+00:00"))
            ages_days.append(max(0, (now - created).days))
        except Exception:
            continue
    median_days_old = median(ages_days) if ages_days else 999.0

    skill_counts = count_skills(list(postings_skills.values()))
    single_employer_skills_dropped: list[tuple[str, int]] = []
    # A skill that only one employer's ads mention (e.g. a vendor's own product)
    # says little about the market, so when multiple employers exist in a >=10
    # posting sample, require 2+ distinct employers per lead skill.
    if n >= 10 and len(employers) >= 2:
        company_by_id = {p.get("id"): p.get("company") for p in postings}
        employers_per_skill: dict[str, set] = {}
        for pid, skills in postings_skills.items():
            for s in skills:
                if s.strip():
                    employers_per_skill.setdefault(merge_skill_aliases(s).casefold(), set()).add(company_by_id.get(pid))
        filtered_skills = Counter({
            s: c for s, c in skill_counts.items()
            if len(employers_per_skill.get(s.casefold(), set())) >= 2
        })
        if filtered_skills:
            single_employer_skills_dropped = sorted(
                [(s, c) for s, c in skill_counts.items() if s not in filtered_skills and c >= 2],
                key=lambda kv: (-kv[1], kv[0].casefold()),
            )[:5]
            skill_counts = filtered_skills
    top_skills = sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0].casefold()))[:10]

    n_with_skills = sum(1 for p in postings if any(s.strip() for s in postings_skills.get(p.get("id", ""), [])))
    outlook_value = hiring_outlook_value(n, top_employer_share, pay_disclosure_rate, median_days_old, open_jobs_count)

    return {
        "as_of_utc": now.isoformat(),
        "n_postings": n,
        "n_postings_with_skills": n_with_skills,
        "open_jobs_count": open_jobs_count,
        "median_salary": round(med, 2),
        "q1_salary": round(q1, 2),
        "q3_salary": round(q3, 2),
        "n_salaried_non_predicted": len(kept_values),
        "n_salary_predicted": n_predicted,
        "n_salary_outliers_excluded": n_excluded_outliers,
        "pay_disclosure_rate": round(pay_disclosure_rate, 3),
        "top_employers": top_employers,
        "top_employer_share": round(top_employer_share, 3),
        "median_days_old": median_days_old,
        "top_skills": top_skills,
        "single_employer_skills_dropped": single_employer_skills_dropped,
        "hiring_outlook_value": outlook_value,
        "ad_recommendations": ad_recommendations(postings, ages_days, top_employer_share, pay_disclosure_rate),
    }


# ---------------------------------------------------------------------------
# Ad-focused recommendations — differentiator, real data only, no LLM
# ---------------------------------------------------------------------------

def ad_recommendations(postings: list[dict], ages_days: list[int],
                        top_employer_share: float, pay_disclosure_rate: float) -> dict:
    """Recommendations a CSM could use when briefing a job-ad campaign,
    derived ONLY from the real postings in hand — never invented publisher
    or channel data, per the assessment's explicit constraint.

    - top_title_phrasings: how employers actually word this role in the
      market (title-variant frequency), so an ad can match real search/
      scan behaviour instead of our own internal search query wording.
    - freshness_rate_7d: share of postings under 7 days old — a high rate
      suggests an ad needs to refresh/re-post often to stay competitive.
    - employer_concentration / pay_disclosure_share: carried through from
      the facts already computed, surfaced here for ad-planning convenience.
    """
    title_counts = Counter(_normalise_text(p.get("title", "")) for p in postings if p.get("title"))
    top_title_phrasings = title_counts.most_common(3)
    freshness_rate_7d = (sum(1 for d in ages_days if d <= 7) / len(ages_days)) if ages_days else 0.0
    return {
        "top_title_phrasings": top_title_phrasings,
        "freshness_rate_7d": round(freshness_rate_7d, 3),
        "employer_concentration": round(top_employer_share, 3),
        "pay_disclosure_share": round(pay_disclosure_rate, 3),
    }


# ---------------------------------------------------------------------------
# Display formatting + per-insight evidence (all in code, never the LLM)
#
# The LLM is shown ready-formatted strings ("11.9%", "INR 1,100,000 per year")
# and told to copy them, so raw ratios and unlabelled salaries never reach the
# brief. The number guard below still checks every number against the raw facts.
# ---------------------------------------------------------------------------

INSIGHT_KEYS = ("demand_volume", "compensation", "skills", "employers")
MAX_EVIDENCE = 5  # real postings listed per insight


def format_pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def format_money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}".strip()


def convert_facts_currency(facts: dict, from_currency: str, to_currency: str, rate: float) -> dict:
    """Return a copy of `facts` with median/Q1/Q3 salaries converted from
    `from_currency` to `to_currency` using `rate`, preserving the original
    native currency metadata so verify_brief.py and UI tables stay exact."""
    updated = dict(facts)
    updated["native_currency"] = from_currency
    updated["currency"] = to_currency
    updated["fx_rate_applied"] = round(rate, 6)
    if facts.get("n_salaried_non_predicted", 0) > 0:
        updated["median_salary"] = round(facts["median_salary"] * rate, 2)
        updated["q1_salary"] = round(facts["q1_salary"] * rate, 2)
        updated["q3_salary"] = round(facts["q3_salary"] * rate, 2)
    return updated


MIN_BAND_SAMPLE = 5


def format_facts(facts: dict, currency: str) -> dict:
    """Human-readable version of the facts JSON (strings only)."""
    n_pay = facts["n_salaried_non_predicted"]
    has_pay = n_pay > 0
    employers = facts.get("top_employers") or [("n/a", 0)]
    if n_pay >= MIN_BAND_SAMPLE:
        band_str = f"{format_money(facts['q1_salary'], currency)} - {format_money(facts['q3_salary'], currency)} per year"
    elif has_pay:
        band_str = f"insufficient pay disclosure ({n_pay} salaried postings; median {format_money(facts['median_salary'], currency)} per year)"
    else:
        band_str = "not available"
    return {
        "postings_analysed": str(facts["n_postings"]),
        "open_jobs": f"{facts['open_jobs_count']:,}",
        "salaried_postings": str(n_pay),
        "pay_disclosure": format_pct(facts["pay_disclosure_rate"]),
        "median_salary": f"{format_money(facts['median_salary'], currency)} per year" if has_pay else "not available",
        "salary_band": band_str,
        "top_employer": employers[0][0],
        "top_employer_postings": str(employers[0][1]),
        "top_employer_share": format_pct(facts["top_employer_share"]),
        "median_posting_age": (
            f"{facts['median_days_old']:g} days" if facts["n_postings"] and facts["median_days_old"] < 999 else "not available"
        ),
        "posted_last_7_days": format_pct(facts.get("ad_recommendations", {}).get("freshness_rate_7d", 0.0)),
        "top_skills": [f"{s} ({c} postings)" for s, c in facts.get("top_skills", [])[:5]],
        "hiring_outlook": facts["hiring_outlook_value"],
    }


def template_insight_texts(fmt: dict) -> dict[str, str]:
    """Plain wording per insight key, built from the formatted facts. Used
    for the no-LLM fallback and to fill any key the model skipped."""
    skills = ", ".join(s.split(" (")[0] for s in fmt["top_skills"][:3]) or "none identified"
    age = (f"the median posting is {fmt['median_posting_age']} old"
           if fmt["median_posting_age"] != "not available" else "posting dates are not available")
    has_full_band = not fmt["salary_band"].startswith(("not available", "insufficient"))
    if fmt["median_salary"] == "not available":
        comp_text = "No analysed posting disclosed a real, non-predicted salary, so no pay range can be given."
    elif has_full_band:
        comp_text = (
            f"Only {fmt['pay_disclosure']} of postings disclose real pay ({fmt['salaried_postings']} postings). "
            f"Among them the median is {fmt['median_salary']} and the interquartile range spans {fmt['salary_band']}."
        )
    else:
        comp_text = (
            f"Only {fmt['pay_disclosure']} of postings disclose real pay ({fmt['salaried_postings']} postings), "
            f"yielding a directional median of {fmt['median_salary']} ({fmt['salary_band']})."
        )
    emp_text = (
        f"The largest single employer in the sample, {fmt['top_employer']}, accounts for {fmt['top_employer_share']} "
        f"of analysed postings ({fmt['top_employer_postings']} postings)."
        if fmt["top_employer"] != "n/a"
        else "No employer data was available across zero retrieved postings."
    )
    return {
        "demand_volume": (
            f"{fmt['postings_analysed']} relevant postings were analysed out of {fmt['open_jobs']} open jobs "
            f"matching the search; {age} and "
            f"{fmt['posted_last_7_days']} were posted in the last 7 days."
        ),
        "compensation": comp_text,
        "skills": f"The most requested skills are {skills}.",
        "employers": emp_text,
    }


def insight_support(facts: dict, postings: list[dict], skills: dict[str, list[str]]) -> dict[str, dict]:
    """For each insight key: the TRUE number of postings behind it, a
    consistency score for the confidence tag, and up to MAX_EVIDENCE real
    postings as evidence. Computed from the same postings as build_facts."""
    def newest(ps: list[dict]) -> list[dict]:
        return sorted(ps, key=lambda p: p.get("created", ""), reverse=True)[:MAX_EVIDENCE]

    # Pay: postings whose (non-predicted) salary survived the outlier filter,
    # i.e. exactly the ones the median/quartiles were computed from.
    salaried = non_predicted_salaried_postings(postings)
    kept_values = set(iqr_filter([p["_annual_mid"] for p in salaried])[0])
    pay_posts = [p for p in salaried if p["_annual_mid"] in kept_values]

    # Skills: postings mentioning at least one of the top 3 skills.
    top3 = {s.casefold() for s, _ in facts.get("top_skills", [])[:3]}
    skill_posts = [
        p for p in postings
        if top3 & {merge_skill_aliases(s).casefold() for s in skills.get(p["id"], []) if s.strip()}
    ]

    # Employers: the top employer's own postings are the evidence; require a
    # clear non-tied leader with >=3 postings before rating consistency 1.0 (High).
    emp_list = facts.get("top_employers") or []
    top_name = emp_list[0][0] if emp_list else None
    emp_counts = [c for _, c in emp_list]
    clear_leader = bool(emp_counts) and emp_counts[0] >= 3 and (len(emp_counts) == 1 or emp_counts[0] > emp_counts[1])
    employer_posts = [p for p in postings if top_name and p.get("company") == top_name]

    n = len(postings)
    return {
        "demand_volume": {"n": n, "consistency": 1.0, "evidence": newest(postings), "evidence_pool": postings},
        "compensation": {"n": len(pay_posts), "consistency": 1.0, "evidence": newest(pay_posts), "evidence_pool": pay_posts},
        "skills": {"n": len(skill_posts), "consistency": (len(skill_posts) / n) if n else 0.0,
                   "evidence": newest(skill_posts), "evidence_pool": skill_posts},
        "employers": {"n": n, "consistency": 1.0 if clear_leader else 0.0, "evidence": newest(employer_posts), "evidence_pool": employer_posts},
    }


# ---------------------------------------------------------------------------
# Number validation — reject any number in LLM wording not present in facts
#
# Found live (not catchable by small hand-built mocked facts): comparing
# NUMBER STRINGS is brittle. The LLM is handed the facts dict verbatim in
# its prompt and often echoes a value back with different formatting than
# this module would itself produce — e.g. a whole float as "1100000.0"
# instead of "1100000", or a rate as the raw fraction "0.111" instead of a
# rounded percentage. A hand-picked list of top-level keys also misses
# anything nested (e.g. ad_recommendations' freshness_rate_7d) that the
# model can see in the very same prompt and legitimately cite. The fix:
# walk the ENTIRE facts structure for numeric leaves and compare NUMERIC
# VALUES (with a small tolerance for rounding), not strings — "allowed" is
# then genuinely "anything actually present in what the model was shown",
# which is the real invariant this guard is supposed to enforce.
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")
_NUMBER_TOLERANCE = 0.01


def extract_numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUMBER_RE.findall(text)}


def _iter_numeric_leaves(value):
    """Recursively yields every int/float found anywhere in a nested
    structure of dicts, lists, and tuples (facts.json's actual shape:
    top_employers/top_skills are lists of (str, int) tuples, ad_
    recommendations is a nested dict with its own such lists)."""
    if isinstance(value, bool):
        return  # bool is technically an int subclass; never a "statistic"
    if isinstance(value, (int, float)):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_numeric_leaves(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _iter_numeric_leaves(v)


def allowed_numbers_from_facts(facts: dict) -> set[float]:
    """Every numeric value anywhere in the facts structure, plus each
    value's rounded-percentage form (rate 0.111 -> 11), since models
    sometimes convert a 0-1 rate to a percentage in prose. Returned as a
    set of floats for numeric (not string) comparison."""
    allowed: set[float] = set()
    for v in _iter_numeric_leaves(facts):
        allowed.add(float(v))
        if 0 <= v <= 1:
            allowed.add(round(v * 100))
            allowed.add(round(v * 100, 1))  # the display form, e.g. 0.119 -> 11.9%
    return allowed


def _strip_fact_labels(text: str, facts: dict) -> str:
    """Remove verbatim skill names and employer names (e.g. 'Java 17',
    'Company 12', '401k') before scanning prose for statistical numbers, so
    version digits inside real entity names do not trigger false rejections."""
    cleaned = text
    labels = [s for s, _ in facts.get("top_skills", [])] + [e for e, _ in facts.get("top_employers", [])]
    for label in sorted((lb for lb in labels if lb), key=len, reverse=True):
        cleaned = re.sub(re.escape(str(label)), " ", cleaned, flags=re.IGNORECASE)
    return cleaned


def text_has_unauthorised_numbers(text: str, facts: dict) -> bool:
    # Reject shorthand magnitude words ("1.6 million", "12 lakh", "150k") that
    # would otherwise slip past the <=9 small-integer allowance.
    if re.search(r"\b\d+(?:\.\d+)?\s*(?:million|billion|lakh|lakhs|crore|crores|k)\b", text, re.IGNORECASE):
        return True
    # Any currency-prefixed figure (e.g. "USD 87") must match a real salary
    # metric in `facts`, not a posting count or percentage.
    salary_vals = [float(facts.get(k, 0.0)) for k in ("median_salary", "q1_salary", "q3_salary")]
    for raw_amt in re.findall(
        r"\b(?:USD|INR|GBP|EUR|AUD|CAD|CHF|SGD|NZD|BRL|MXN|PLN|ZAR)\s+(\d[\d,]*\.?\d*)",
        text,
    ):
        amt = float(raw_amt.replace(",", ""))
        if not any(abs(amt - s) <= max(1.0, _NUMBER_TOLERANCE * abs(s)) for s in salary_vals):
            return True

    allowed = allowed_numbers_from_facts(facts)
    found = extract_numbers(_strip_fact_labels(text, facts))
    suspicious = set()
    for n in found:
        value = float(n)
        # small integers (0-9) like "3 sentences" or list counts are never
        # a fabricated statistic worth blocking on
        if value <= 9:
            continue
        if any(abs(value - a) <= _NUMBER_TOLERANCE * max(1, abs(a)) for a in allowed):
            continue
        suspicious.add(n)
    return bool(suspicious)
