"""Render a Brief dict as Markdown. JSON output is just json.dumps(brief,
indent=2) — no dedicated function needed for that half."""
from __future__ import annotations


def brief_to_markdown(brief: dict, request: dict) -> str:
    lines = [
        f"# Talent Market Brief: {request.get('role', '')} — {request.get('location', '')}",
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
        f"- **Top skills to lead the JD with:** {', '.join(brief['recommendations']['top_skills'])}",
        "",
        "## Hiring Outlook",
        f"**{brief['hiring_outlook']['value']}** — {brief['hiring_outlook']['reason']}",
        "",
    ]
    ad = brief.get("ad_recommendations") or {}
    if ad:
        phrasings = ", ".join(f"{title} ({count})" for title, count in ad.get("top_title_phrasings", []))
        lines += [
            "## Ad Planning Notes",
            "_Computed directly from the analysed postings — no invented publisher/channel data._",
            f"- Most common real-world title phrasing: {phrasings or 'not enough data'}",
            f"- Share of postings under 7 days old: {round(ad.get('freshness_rate_7d', 0) * 100)}%",
            f"- Employer concentration (top employer's share of postings): {round(ad.get('employer_concentration', 0) * 100)}%",
            f"- Pay disclosure share: {round(ad.get('pay_disclosure_share', 0) * 100)}%",
            "",
        ]
    lines += [
        "## Run Notes",
    ]
    rn = brief["run_notes"]
    lines += [
        f"- Questions asked: {rn.get('questions_asked') or 'none (request was clear)'}",
        f"- Answers given: {rn.get('answers_given') or 'n/a'}",
        f"- Postings analysed: {rn.get('postings_analysed', 0)}",
        f"- Open jobs reported by Adzuna: {rn.get('open_jobs_count', 0)}",
        f"- Retries used (broaden search): {rn.get('retries_used', 0)}",
        f"- Clarify rounds used: {rn.get('clarify_rounds_used', 0)}",
        f"- Assumptions made: {rn.get('assumptions') or 'none'}",
    ]
    return "\n".join(lines) + "\n"
