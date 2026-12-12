#!/usr/bin/env python3
"""Independently recompute every number in a brief from its raw postings
and assert it matches what's in the brief/facts files — "trust but verify"
for the agent's own output. Exit 0 on full match, 1 if anything disagrees.

Usage:
    python scripts/verify_brief.py samples/clear_run
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analysis import (  # noqa: E402
    INSIGHT_KEYS, build_facts, insight_support, iqr_filter, non_predicted_salaried_postings,
)


def _load(path, name):
    full = os.path.join(path, name)
    if not os.path.exists(full):
        print(f"FAIL: missing {name} in {path} — run main.py with this --out to regenerate it")
        sys.exit(1)
    with open(full, encoding="utf-8") as f:
        return json.load(f)


def verify(run_dir: str) -> bool:
    brief = _load(run_dir, "brief.json")
    facts_recorded = _load(run_dir, "facts.json")
    postings = _load(run_dir, "postings.json")
    skills = _load(run_dir, "posting_skills.json")

    facts_recomputed = build_facts(postings, skills, facts_recorded.get("open_jobs_count", 0))

    ok = True

    def check(label, recorded, recomputed, tolerance=0.01):
        nonlocal ok
        if isinstance(recorded, (int, float)) and isinstance(recomputed, (int, float)):
            match = abs(recorded - recomputed) <= tolerance * max(1, abs(recomputed))
        else:
            match = recorded == recomputed
        status = "PASS" if match else "FAIL"
        if not match:
            ok = False
        print(f"  [{status}] {label}: brief says {recorded!r}, recomputed {recomputed!r}")

    print(f"Verifying {run_dir} ({len(postings)} postings on disk)...")
    check("n_postings", facts_recorded.get("n_postings"), facts_recomputed["n_postings"])
    check("median_salary", facts_recorded.get("median_salary"), facts_recomputed["median_salary"])
    check("q1_salary", facts_recorded.get("q1_salary"), facts_recomputed["q1_salary"])
    check("q3_salary", facts_recorded.get("q3_salary"), facts_recomputed["q3_salary"])
    check("n_salaried_non_predicted", facts_recorded.get("n_salaried_non_predicted"), facts_recomputed["n_salaried_non_predicted"])
    check("n_salary_predicted", facts_recorded.get("n_salary_predicted"), facts_recomputed["n_salary_predicted"])
    check("pay_disclosure_rate", facts_recorded.get("pay_disclosure_rate"), facts_recomputed["pay_disclosure_rate"])
    check("hiring_outlook_value", facts_recorded.get("hiring_outlook_value"), facts_recomputed["hiring_outlook_value"])

    # Per-insight checks: n_postings must be the TRUE count behind that
    # insight (not the same total everywhere), and every evidence id/url must
    # be a real posting from postings.json (max 5, urls matching their ids).
    support = insight_support(facts_recomputed, postings, skills)
    by_id = {p["id"]: p for p in postings}
    for insight in brief.get("insights", []):
        label = insight.get("key", insight["text"][:30])
        expected = support.get(insight.get("key"))
        if expected is None:
            check(f"insight key ({label})", insight.get("key"), "one of " + ", ".join(INSIGHT_KEYS))
            continue
        check(f"insight n_postings ({label})", insight["n_postings"], expected["n"])
        ids, urls = insight.get("evidence_ids", []), insight.get("evidence_urls", [])
        check(f"evidence present ({label})", bool(ids) or expected["n"] == 0, True)
        check(f"evidence <= 5 and ids/urls aligned ({label})", len(ids) <= 5 and len(ids) == len(urls), True)
        check(f"evidence ids exist in postings ({label})", all(i in by_id for i in ids), True)
        check(f"evidence urls match ids ({label})", all(by_id[i]["url"] == u for i, u in zip(ids, urls) if i in by_id), True)
        allowed_ids = {p["id"] for p in expected["evidence_pool"]}
        check(f"evidence backs the claim ({label})", all(i in allowed_ids for i in ids), True)

    # IQR outlier report: how many salaried postings were excluded as outliers.
    salaried = non_predicted_salaried_postings(postings)
    values = [p["_annual_mid"] for p in salaried]
    _kept, n_excluded = iqr_filter(values)
    print(f"  IQR outlier report: {n_excluded} of {len(values)} non-predicted salaried postings excluded as outliers")
    check("n_salary_outliers_excluded", facts_recorded.get("n_salary_outliers_excluded"), n_excluded)

    print(f"{'PASS' if ok else 'FAIL'}: {run_dir}\n")
    return ok


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/verify_brief.py <run_dir> [<run_dir> ...]")
        sys.exit(1)
    all_ok = True
    for run_dir in sys.argv[1:]:
        all_ok = verify(run_dir) and all_ok
    sys.exit(0 if all_ok else 1)
