from __future__ import annotations

from src import analysis as a


def test_dedupe_by_id_and_by_normalised_triple():
    postings = [
        {"id": "1", "title": "DA", "company": "X", "location": "BLR"},
        {"id": "1", "title": "DA", "company": "X", "location": "BLR"},  # exact dup id
        {"id": "2", "title": " DA ", "company": "x", "location": "blr"},  # same, different id, case/space
        {"id": "3", "title": "Different Role", "company": "Y", "location": "BLR"},
    ]
    out = a.dedupe_postings(postings)
    assert len(out) == 2


def test_salary_normalisation_hourly_daily_monthly():
    assert a._annualise(50, "hourly") == 50 * 2080
    assert a._annualise(500, "daily") == 500 * 260
    assert a._annualise(8000, "monthly") == 8000 * 12
    assert a._annualise(100000, "annual") == 100000
    assert a._annualise(100000, None) == 100000


def test_predicted_salaries_excluded_from_stats():
    postings = [
        {"salary_min": 80000, "salary_max": 90000, "salary_period": "annual", "salary_is_predicted": True},
        {"salary_min": 80000, "salary_max": 90000, "salary_period": "annual", "salary_is_predicted": False},
        {"salary_min": None, "salary_max": None, "salary_period": "annual", "salary_is_predicted": False},
    ]
    out = a.non_predicted_salaried_postings(postings)
    assert len(out) == 1
    assert out[0]["_annual_mid"] == 85000


def test_iqr_filter_drops_absurd_and_outlier_values():
    values = [50000.0, 55000.0, 60000.0, 62000.0, 58000.0, 59000.0, 61000.0, 10_000_000_000.0, 1.0]
    kept, excluded = a.iqr_filter(values)
    assert 10_000_000_000.0 not in kept
    assert 1.0 not in kept
    assert excluded >= 2


def test_skill_alias_merge_and_count_once_per_posting():
    per_posting = [
        ["Postgres", "postgresql", "Python"],  # postgres variants collapse -> counted once
        ["PY", "Postgres"],
    ]
    counts = a.count_skills(per_posting)
    assert counts["PostgreSQL"] == 2
    assert counts["Python"] == 2  # "Python" and "PY" both alias to Python, across both postings


def test_confidence_tag_thresholds():
    assert a.confidence_tag(30, 0.6) == "High"
    assert a.confidence_tag(29, 0.9) == "Medium"
    assert a.confidence_tag(10, 0.1) == "Medium"
    assert a.confidence_tag(9, 1.0) == "Low"


def test_hiring_outlook_rule_based_proxy():
    assert a.hiring_outlook_value(n_postings=60, top_employer_share=0.5, pay_disclosure_rate=0.1, median_days_old=3, open_jobs_count=600) == "Hard to fill"
    assert a.hiring_outlook_value(n_postings=10, top_employer_share=0.05, pay_disclosure_rate=0.8, median_days_old=30, open_jobs_count=100) == "Favourable"
    # market volume flag (open_jobs>=500) + concentration flag (share>=0.3) = score 2 -> Competitive
    assert a.hiring_outlook_value(n_postings=60, top_employer_share=0.35, pay_disclosure_rate=0.8, median_days_old=30, open_jobs_count=600) == "Competitive"


def test_build_facts_reports_open_jobs_vs_postings_analysed_separately():
    postings = [
        {"id": str(i), "company": "Acme", "created": "2024-01-01T00:00:00+00:00",
         "salary_min": 800000, "salary_max": 1200000, "salary_period": "annual",
         "salary_is_predicted": False}
        for i in range(5)
    ]
    facts = a.build_facts(postings, {str(i): ["Python", "SQL"] for i in range(5)}, open_jobs_count=5000)
    assert facts["n_postings"] == 5
    assert facts["open_jobs_count"] == 5000
    assert facts["n_postings"] != facts["open_jobs_count"]


def test_ad_recommendations_uses_only_real_posting_data():
    postings = [
        {"title": "Data Analyst"}, {"title": "Data Analyst"}, {"title": "data analyst"},
        {"title": "Senior Data Analyst"},
    ]
    ages_days = [2, 3, 10, 20]  # 2 of 4 are <=7 days old
    rec = a.ad_recommendations(postings, ages_days, top_employer_share=0.25, pay_disclosure_rate=0.8)
    assert rec["top_title_phrasings"][0] == ("data analyst", 3)  # case/space-insensitive count
    assert rec["freshness_rate_7d"] == 0.5
    assert rec["employer_concentration"] == 0.25
    assert rec["pay_disclosure_share"] == 0.8


def test_build_facts_includes_ad_recommendations():
    postings = [
        {"id": str(i), "title": "Data Analyst", "company": "Acme", "created": "2024-01-01T00:00:00+00:00",
         "salary_min": 800000, "salary_max": 1200000, "salary_period": "annual", "salary_is_predicted": False}
        for i in range(5)
    ]
    facts = a.build_facts(postings, {str(i): ["Python"] for i in range(5)}, open_jobs_count=50)
    assert "ad_recommendations" in facts
    assert facts["ad_recommendations"]["top_title_phrasings"][0][0] == "data analyst"


def test_number_validation_rejects_unauthorised_numbers():
    facts = a.build_facts(
        [{"id": "1", "company": "Acme", "created": "2024-01-01T00:00:00+00:00",
          "salary_min": 800000, "salary_max": 1200000, "salary_period": "annual",
          "salary_is_predicted": False}],
        {"1": ["Python"]},
        open_jobs_count=42,
    )
    good_text = f"We analysed {facts['n_postings']} postings out of {facts['open_jobs_count']} open jobs."
    bad_text = "We analysed 9999 postings out of 123456 open jobs."
    assert not a.text_has_unauthorised_numbers(good_text, facts)
    assert a.text_has_unauthorised_numbers(bad_text, facts)


def test_number_validation_tolerates_formatting_differences_from_real_llm_output():
    """Regression test for a real bug found live (not catchable by the
    simple test above, since its facts/text happened to already match in
    string form): a real model echoes facts back with DIFFERENT formatting
    than this module would itself produce — "1100000.0" for a whole float,
    the raw fraction "0.111" instead of a rounded percentage, and numbers
    from nested ad_recommendations the old hand-picked-key check never
    looked at at all. All of these are legitimate, present-in-facts
    numbers and must NOT be flagged."""
    facts = a.build_facts(
        [{"id": str(i), "company": f"Co {i}", "created": "2024-01-01T00:00:00+00:00",
          "salary_min": 1000000, "salary_max": 1200000, "salary_period": "annual",
          "salary_is_predicted": False}
         for i in range(9)],
        {str(i): ["SQL"] for i in range(9)},
        open_jobs_count=293,
    )
    text = (
        f"The market has {facts['open_jobs_count']} open jobs across {facts['n_postings']} postings. "
        f"Median compensation stands at {facts['median_salary']} with a pay disclosure rate of "
        f"{facts['pay_disclosure_rate']}. Employer concentration is {facts['top_employer_share']} "
        f"and the 7-day freshness rate is {facts['ad_recommendations']['freshness_rate_7d']}."
    )
    assert not a.text_has_unauthorised_numbers(text, facts)
    # a genuinely fabricated number must still be caught
    assert a.text_has_unauthorised_numbers(text + " Also, 55555 more postings exist.", facts)


def test_format_facts_and_number_guard_accept_percentages_and_currency():
    """Formatted strings ('11.9%', 'INR 1,100,000 per year') must be clean for
    display AND accepted by text_has_unauthorised_numbers against raw facts."""
    postings = [
        {"id": str(i), "company": "Eurofins" if i < 3 else f"Co {i}",
         "created": "2024-01-01T00:00:00+00:00",
         "salary_min": 1000000 if i < 8 else None,
         "salary_max": 1200000 if i < 8 else None,
         "salary_period": "annual", "salary_is_predicted": False}
        for i in range(67)
    ]
    facts = a.build_facts(postings, {str(i): ["SQL"] for i in range(67)}, open_jobs_count=293)
    fmt = a.format_facts(facts, "INR")
    assert fmt["pay_disclosure"] == "11.9%"
    assert fmt["median_salary"] == "INR 1,100,000 per year"
    assert "INR " in fmt["salary_band"] and "per year" in fmt["salary_band"]

    prose = (
        f"Out of {fmt['open_jobs']} open jobs and {fmt['postings_analysed']} analysed postings, "
        f"pay disclosure is {fmt['pay_disclosure']} with a median of {fmt['median_salary']}."
    )
    assert not a.text_has_unauthorised_numbers(prose, facts)
    assert a.text_has_unauthorised_numbers(prose + " Bonus averages INR 777,777.", facts)


def test_insight_support_computes_true_counts_and_real_evidence():
    """Compensation n_postings must equal non-predicted outlier-kept salaried
    postings (not total postings), and evidence must contain <=5 real postings
    from the matching subset."""
    postings = [
        {"id": f"p{i}", "url": f"https://jobs.example/{i}",
         "company": "TopCo" if i < 4 else f"Other {i}",
         "created": f"2026-01-{(i % 28) + 1:02d}T00:00:00+00:00",
         "salary_min": 90000 if i < 8 else None,
         "salary_max": 110000 if i < 8 else None,
         "salary_period": "annual",
         "salary_is_predicted": (8 <= i < 12)}
        for i in range(35)
    ]
    skills = {f"p{i}": (["Python", "SQL"] if i < 25 else ["Excel"]) for i in range(35)}
    facts = a.build_facts(postings, skills, open_jobs_count=200)
    sup = a.insight_support(facts, postings, skills)

    assert sup["demand_volume"]["n"] == 35
    assert sup["compensation"]["n"] == 8  # only the 8 real non-predicted salaried postings
    assert len(sup["compensation"]["evidence"]) == 5
    assert all(int(p["id"][1:]) < 8 for p in sup["compensation"]["evidence"])
    assert len(sup["employers"]["evidence"]) == 4  # TopCo only has 4 postings
    assert all(p["company"] == "TopCo" for p in sup["employers"]["evidence"])


def test_case_insensitive_skill_merging_and_two_employer_filter():
    """H3 + M5: 'reporting' and 'Reporting' must collapse into one count, and
    when >=10 postings span 2+ employers, a single-employer vendor product is
    excluded from lead market skills."""
    postings = [
        {"id": f"p{i}", "company": "Elastic" if i < 5 else f"Employer {i}",
         "created": "2026-01-10T00:00:00+00:00", "salary_min": None, "salary_max": None,
         "salary_period": "annual", "salary_is_predicted": False}
        for i in range(15)
    ]
    skills = {}
    for i in range(15):
        row = ["reporting"] if i % 2 == 0 else ["Reporting"]
        if i < 5:
            row.append("VendorOnlyProduct")
        if i < 6:
            row.extend(["oci", "Oracle Cloud Infrastructure"])
        skills[f"p{i}"] = row

    facts = a.build_facts(postings, skills, open_jobs_count=100)
    top_dict = dict(facts["top_skills"])
    assert top_dict.get("Reporting") == 15
    assert "reporting" not in top_dict
    assert top_dict.get("Oracle Cloud Infrastructure") == 6
    assert "VendorOnlyProduct" not in top_dict


def test_thin_or_zero_postings_outlook_is_hard_to_fill_and_reason_is_deterministic():
    """H2 + H4: fewer than 10 postings must never be rated 'Favourable', and
    outlook_reason must explain the exact signals that fired."""
    assert a.hiring_outlook_value(0, 0.0, 0.0, 999.0) == "Hard to fill"
    assert a.hiring_outlook_value(9, 0.1, 0.9, 20.0) == "Hard to fill"

    postings = [
        {"id": f"p{i}", "company": f"Co {i}", "created": "2026-12-01T00:00:00+00:00",
         "salary_min": 150000 if i < 10 else None, "salary_max": 170000 if i < 10 else None,
         "salary_period": "annual", "salary_is_predicted": False}
        for i in range(60)
    ]
    facts = a.build_facts(postings, {f"p{i}": ["Python", "SQL"] for i in range(60)}, open_jobs_count=600)
    fmt = a.format_facts(facts, "USD")
    reason = a.outlook_reason(facts, fmt)
    assert "600 open market matches" in reason
    assert "disclosing pay" in reason
    assert "demand-side proxy" in reason
    assert fmt["salary_band"] == "USD 160,000 - USD 160,000 per year"

    zero_facts = a.build_facts([], {}, open_jobs_count=0)
    zero_reason = a.outlook_reason(zero_facts, a.format_facts(zero_facts, "INR"))
    assert "NOT ASSESSED" in zero_reason


def test_number_guard_allows_digits_inside_known_skill_and_employer_names():
    """M2: version digits inside extracted skills ('Java 17') or employer names
    ('System76') must not trigger false unauthorised-number rejections."""
    postings = [
        {"id": "1", "company": "System76", "created": "2026-12-01T00:00:00+00:00",
         "salary_min": 100000, "salary_max": 120000, "salary_period": "annual",
         "salary_is_predicted": False},
        {"id": "2", "company": "Acme", "created": "2026-12-01T00:00:00+00:00",
         "salary_min": 100000, "salary_max": 120000, "salary_period": "annual",
         "salary_is_predicted": False},
    ]
    facts = a.build_facts(postings, {"1": ["Java 17"], "2": ["Java 17"]}, open_jobs_count=25)
    assert not a.text_has_unauthorised_numbers("System76 leads hiring for Java 17 across 2 postings.", facts)
    assert a.text_has_unauthorised_numbers("System76 leads hiring for Java 17 across 999 postings.", facts)
    # M5: currency-labelled non-salary numbers ('USD 25') and magnitude shorthands ('1.6 million') are rejected
    assert a.text_has_unauthorised_numbers("Median pay is USD 25 per year.", facts)
    assert a.text_has_unauthorised_numbers("Compensation reaches 1.6 million annually.", facts)


def test_dedupe_collapses_same_company_title_and_description_within_same_location():
    """M8: duplicate postings from the same employer with identical title and
    description in the SAME city collapse, whereas distinct cities ('Pune' vs
    'Delhi') are preserved as separate multi-site openings."""
    postings = [
        {"id": "10", "title": "Business Analyst", "company": "Planview", "location": "Bangalore", "description": "Own KPI dashboards and SQL pipelines."},
        {"id": "11", "title": "Business Analyst", "company": "Planview", "location": "Bangalore", "description": "Own KPI dashboards and SQL pipelines."},
        {"id": "12", "title": "Business Analyst", "company": "Planview", "location": "Delhi", "description": "Own KPI dashboards and SQL pipelines."},
    ]
    deduped = a.dedupe_postings(postings)
    assert [p["id"] for p in deduped] == ["10", "12"]


def test_min_salary_band_floor_and_tied_employer_medium_confidence():
    """H2 + H3 + H8 + M7: fewer than 5 salaried postings reports insufficient
    pay disclosure for an IQR band; a tied 2-posting employer leader gets at
    most Medium confidence; outlook_reason counts X of 4 signals explicitly;
    and single-employer dropped skills are recorded."""
    postings = [
        {"id": f"p{i}", "company": f"Co {i // 2}", "created": "2026-12-01T00:00:00+00:00",
         "salary_min": 120000 if i < 2 else None, "salary_max": 140000 if i < 2 else None,
         "salary_period": "annual", "salary_is_predicted": False}
        for i in range(32)
    ]
    skills = {f"p{i}": (["SQL", "VendorTool"] if i < 2 else ["SQL"]) for i in range(32)}
    facts = a.build_facts(postings, skills, open_jobs_count=200)
    fmt = a.format_facts(facts, "USD")
    sup = a.insight_support(facts, postings, skills)

    assert fmt["salary_band"].startswith("insufficient pay disclosure (2 salaried postings")
    assert a.confidence_tag(sup["employers"]["n"], sup["employers"]["consistency"]) == "Medium"
    assert "1 of 4 demand-pressure signals firing" in a.outlook_reason(facts, fmt)
    assert ("VendorTool", 2) in facts["single_employer_skills_dropped"]
