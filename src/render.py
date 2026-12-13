"""Render a Brief dict as Markdown. JSON output is just json.dumps(brief,
indent=2) — no dedicated function needed for that half."""
from __future__ import annotations


def _fmt_list(items: list[str] | None, empty_label: str) -> str:
    cleaned = [str(x).strip() for x in (items or []) if str(x).strip()]
    return "; ".join(cleaned) if cleaned else empty_label


def brief_to_markdown(brief: dict, request: dict) -> str:
    lines = [
        f"# Talent Market Brief: {request.get('role', '')} - {request.get('location', '')}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Insights",
    ]
    for insight in brief["insights"]:
        lines.append(
            f"- **[{insight['confidence']}]** {insight['text']} "
            f"_(based on {insight['n_postings']} postings)_"
        )
        if insight.get("evidence_urls"):
            links = ", ".join(f"[{i + 1}]({u})" for i, u in enumerate(insight["evidence_urls"]))
            lines.append(f"  - Evidence: {links}")
    lines += [
        "",
        "## Recommendations",
        f"- **Job title:** {brief['recommendations']['job_title']}",
        f"- **Salary band:** {brief['recommendations']['salary_band']}",
        f"- **Top skills to lead the JD with:** {', '.join(brief['recommendations']['top_skills']) or 'not enough data'}",
        "",
        "## Hiring Outlook",
        f"**{brief['hiring_outlook']['value']}** - {brief['hiring_outlook']['reason']}",
        "",
    ]
    ad = brief.get("ad_recommendations") or {}
    if ad:
        phrasings = ", ".join(f"{title} ({count})" for title, count in ad.get("top_title_phrasings", []))
        lines += [
            "## Ad Planning Notes",
            "_Computed directly from the analysed postings; no invented publisher or channel data._",
            f"- Most common real-world title phrasing: {phrasings or 'not enough data'}",
            f"- Share of postings under 7 days old: {ad.get('freshness_rate_7d', 0) * 100:.1f}%",
            f"- Employer concentration (top employer's share of postings): {ad.get('employer_concentration', 0) * 100:.1f}%",
            f"- Pay disclosure share: {ad.get('pay_disclosure_share', 0) * 100:.1f}%",
            "",
        ]
    lines += [
        "## Run Notes",
    ]
    rn = brief["run_notes"]
    lines += [
        f"- Questions asked: {_fmt_list(rn.get('questions_asked'), 'none (request was clear)')}",
        f"- Answers given: {_fmt_list(rn.get('answers_given'), 'n/a')}",
        f"- Postings analysed: {rn.get('postings_analysed', 0)}",
        f"- Open jobs reported by Adzuna: {rn.get('open_jobs_count', 0):,}",
        f"- Retries used (broaden search): {rn.get('retries_used', 0)}",
        f"- Clarify rounds used: {rn.get('clarify_rounds_used', 0)}",
        f"- LLM calls recorded: {rn.get('llm_calls', 0)}",
        f"- Assumptions and caveats: {_fmt_list(rn.get('assumptions'), 'none')}",
    ]
    return "\n".join(lines) + "\n"
