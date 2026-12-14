"""Streamlit UI for the Talent Market Scout Agent.

Drives the same compiled LangGraph application as main.py. Stores thread_id in
st.session_state so interrupt() / Command(resume=...) survives Streamlit's
script-rerun lifecycle within a browser session.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import altair as alt
import requests
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from src.analysis import format_money, format_pct  # noqa: E402
from src.config import (  # noqa: E402
    COUNTRY_CURRENCY,
    MissingAPIKeyError,
    map_location_to_country,
)
from src.graph import build_graph  # noqa: E402
from src.render import brief_to_markdown  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent
FAVICON_PATH = ROOT_DIR / "assets" / "favicon.png"

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    layout="centered",
)

# Theme-safe styling: uses Streamlit CSS variables (var(--text-color),
# var(--secondary-background-color)) and translucent neutral borders so every
# card, table, and badge stays readable in both Light and Dark mode.
st.markdown(
    """
    <style>
    .block-container {
        max-width: 900px;
        padding-top: 4rem;
        padding-bottom: 3.5rem;
    }
    [data-testid="stDecoration"] {
        display: none;
    }
    .tms-eyebrow {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.65;
        margin-bottom: 0.2rem;
    }
    .tms-metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.68;
        margin-bottom: 0.25rem;
    }
    .tms-metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        line-height: 1.25;
        color: var(--text-color);
        margin-bottom: 0.15rem;
    }
    .tms-metric-sub {
        font-size: 0.78rem;
        opacity: 0.65;
    }
    .tms-badge {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.12rem 0.52rem;
        border-radius: 4px;
        letter-spacing: 0.02em;
        color: var(--text-color);
        margin-right: 0.45rem;
        vertical-align: baseline;
    }
    .tms-badge-high {
        background: rgba(21, 128, 61, 0.15);
        border: 1px solid rgba(21, 128, 61, 0.40);
    }
    .tms-badge-medium {
        background: rgba(180, 83, 9, 0.15);
        border: 1px solid rgba(180, 83, 9, 0.42);
    }
    .tms-badge-low {
        background: rgba(100, 116, 139, 0.16);
        border: 1px solid rgba(100, 116, 139, 0.42);
    }
    .tms-badge-hard {
        background: rgba(185, 28, 28, 0.14);
        border: 1px solid rgba(185, 28, 28, 0.40);
    }
    .tms-meta {
        font-size: 0.80rem;
        opacity: 0.68;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_app():
    from langgraph.store.memory import InMemoryStore
    from src.config import load_persisted_store

    if "ui_store" not in st.session_state:
        store = InMemoryStore()
        # Only load local .store.json when running locally, so a deployed
        # multi-user Streamlit app never leaks one visitor's currency to another.
        if not (st.runtime.exists() and st.secrets.load_if_toml_exists()):
            load_persisted_store(store)
        st.session_state.ui_store = store
    if "ui_app" not in st.session_state:
        st.session_state.ui_app = build_graph(store=st.session_state.ui_store)
    return st.session_state.ui_app


def classify_run_error(exc: Exception) -> tuple[str, str]:
    """Map provider, key, model, quota, and network failures to short, calm,
    secret-free user messages so raw tracebacks never reach the browser."""
    msg = str(exc)
    low = msg.lower()

    if isinstance(exc, MissingAPIKeyError) or any(
        t in low for t in ("missing adzuna_app_id", "missing gemini_api_key", "missing openai_api_key", "missing anthropic_api_key", "missing groq_api_key", "missing llm_model", "missing fallback_model")
    ):
        if "model" in low:
            return (
                "Model configuration missing",
                "No LLM model is configured. Set LLM_MODEL in your .env file "
                "(for example, gemini-flash-latest) and start a new request.",
            )
        return (
            "API key missing",
            "Required API credentials were not found. Add your LLM key and Adzuna "
            "credentials to .env (or Streamlit secrets) and start a new request.",
        )

    if any(t in low for t in ("429", "resourceexhausted", "resource_exhausted", "quota", "rate limit", "rate_limit", "too many requests")):
        return (
            "API quota or rate limit reached",
            "The configured LLM or jobs API returned a quota or rate-limit error. "
            "Wait for your quota window to reset or switch to a fresh API key.",
        )

    if any(t in low for t in ("401", "403", "api_key_invalid", "invalid api key", "invalid_api_key", "permission_denied", "permission denied", "suspended", "expired", "unauthorized", "authentication")):
        return (
            "API key rejected",
            "Authentication failed because the configured API key is invalid, expired, "
            "or belongs to a suspended project. Update the key in .env and try again.",
        )

    if any(t in low for t in ("404", "not found", "not_found", "no longer available", "does not exist")) and (
        "model" in low or "gemini" in low or "gpt" in low or "claude" in low
    ):
        return (
            "Configured model unavailable",
            "The configured LLM_MODEL could not be found by the provider. "
            "Set a supported model name (such as gemini-flash-latest) in .env.",
        )

    if isinstance(exc, (ConnectionError, TimeoutError, requests.RequestException)) or any(
        t in low for t in ("connection", "timed out", "timeout", "unreachable", "name resolution", "network")
    ):
        return (
            "Network connection failed",
            "Could not reach the external API due to a network or timeout failure. "
            "Check your internet connection and start a new request.",
        )

    return (
        "Request could not be completed",
        "An unexpected service error occurred while generating the market brief. "
        "Please start a new request and try again.",
    )


def init_session():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "stage" not in st.session_state:
        st.session_state.stage = "form"  # form -> clarifying -> done | error
    if "result" not in st.session_state:
        st.session_state.result = None
    if "error" not in st.session_state:
        st.session_state.error = None


def reset_session():
    for key in ("thread_id", "stage", "result", "error"):
        st.session_state.pop(key, None)


def load_sample_into_session(sample_name: str, role: str, location: str) -> bool:
    """Load a verified sample brief from samples/<sample_name>/ with zero API calls."""
    sample_dir = ROOT_DIR / "samples" / sample_name
    brief_file = sample_dir / "brief.json"
    facts_file = sample_dir / "facts.json"
    if not brief_file.exists() or not facts_file.exists():
        return False
    brief = json.loads(brief_file.read_text(encoding="utf-8"))
    facts = json.loads(facts_file.read_text(encoding="utf-8"))
    st.session_state.result = {
        "brief": brief,
        "merged_analysis": facts,
        "request": {"role": role, "location": location},
    }
    st.session_state.error = None
    st.session_state.stage = "done"
    return True


def run_graph(payload):
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    wait_notice = st.empty()
    wait_notice.info(
        "Gathering real job postings and compiling your brief — "
        "this usually takes one to two minutes, please keep the tab open."
    )
    try:
        with st.spinner("Running market analysis..."):
            app = get_app()
            result = app.invoke(payload, config=cfg)
    except Exception as exc:
        wait_notice.empty()
        st.session_state.error = classify_run_error(exc)
        st.session_state.stage = "error"
        return

    wait_notice.empty()
    st.session_state.error = None
    st.session_state.result = result
    st.session_state.stage = "clarifying" if "__interrupt__" in result else "done"


def _badge_html(label: str, variant: str) -> str:
    return f'<span class="tms-badge tms-badge-{variant}">{label}</span>'


def _resolve_currency(result: dict) -> str:
    merged_ccy = (result.get("merged_analysis") or {}).get("currency")
    if merged_ccy:
        return merged_ccy
    plan_cc = (result.get("search_plan") or {}).get("country_code")
    loc = (result.get("request") or {}).get("location", "")
    cc = plan_cc or map_location_to_country(loc) or ""
    return COUNTRY_CURRENCY.get(cc, "")


def render_sidebar():
    st.sidebar.markdown('<div class="tms-eyebrow">Talent Intelligence</div>', unsafe_allow_html=True)
    st.sidebar.title("Talent Market Scout")
    st.sidebar.caption(
        "Turns a hiring request into an evidence-backed market brief built from live job postings."
    )
    st.sidebar.divider()
    st.sidebar.markdown("**How it works**")
    st.sidebar.markdown(
        "1. **Scope the role** — Enter a role, location, and optional constraints.\n"
        "2. **Clarify ambiguity** — If the request is broad, answer 1–3 targeted questions.\n"
        "3. **Fetch & verify** — Real postings are fetched via Adzuna, deduplicated, and filtered for relevance.\n"
        "4. **Compute benchmarks** — Volume, annualised non-predicted pay, and top skills are calculated in code."
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Compensation statistics exclude ML-predicted salary estimates and 1.5x IQR outliers. "
        "Every insight cites the exact number of backing postings."
    )


def render_hiring_request_form():
    st.markdown('<div class="tms-eyebrow">Step 1 · Scope Request</div>', unsafe_allow_html=True)
    st.title("Hiring request")
    st.caption("Specify the target role and market location to benchmark live demand, compensation, and skills.")

    with st.form("hiring_request"):
        col_role, col_loc = st.columns(2)
        with col_role:
            role = st.text_input("Role", placeholder="e.g. Data Analyst")
        with col_loc:
            location = st.text_input("Location", placeholder="e.g. Bangalore or Austin, Texas")

        col1, col2, col3 = st.columns(3)
        with col1:
            seniority = st.text_input("Seniority (optional)", placeholder="e.g. Senior")
        with col2:
            currency = st.text_input("Currency (optional)", placeholder="e.g. INR, USD")
        with col3:
            remote = st.selectbox("Work arrangement", ["Unspecified", "Remote", "On-site"])

        submitted = st.form_submit_button("Generate market brief", type="primary")

    if submitted:
        if not role.strip() or not location.strip():
            st.warning("Role and location are both required.")
            return
        remote_val = {"Unspecified": None, "Remote": True, "On-site": False}[remote]
        payload = {
            "raw_request": f"{role.strip()}, {location.strip()}",
            "request": {
                "role": role.strip(),
                "location": location.strip(),
                "seniority": seniority.strip() or None,
                "remote": remote_val,
                "currency": currency.strip().upper() or None,
            },
        }
        run_graph(payload)
        st.rerun()

    # Sample brief preview (placed below the form so form button order is unchanged).
    if (ROOT_DIR / "samples" / "clear_run" / "brief.json").exists():
        st.divider()
        st.caption("Preview a verified live sample brief (uses zero API calls):")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            if st.button("View sample: Data Analyst — Bangalore", use_container_width=True):
                load_sample_into_session("clear_run", "Data Analyst", "Bangalore")
                st.rerun()
        with s_col2:
            if st.button("View sample: Software Engineer — Austin, Texas", use_container_width=True):
                load_sample_into_session("ambiguous_run", "Software Engineer", "Austin, Texas")
                st.rerun()


def render_clarifying_questions():
    interrupt_val = st.session_state.result["__interrupt__"][0].value
    if "search_plan" in interrupt_val:
        st.markdown('<div class="tms-eyebrow">Step 2 · Human-in-the-Loop Plan Review</div>', unsafe_allow_html=True)
        st.title("Review search plan")
        st.caption("Confirm or adjust the search variants and location before querying Adzuna.")
        plan = interrupt_val["search_plan"]
        with st.form("review_plan_form"):
            variants_str = st.text_input(
                "Title variants (comma-separated)",
                value=", ".join(plan.get("title_variants", [])),
            )
            loc_str = st.text_input("Location query", value=plan.get("location_query", ""))
            approved = st.form_submit_button("Approve search plan", type="primary")
        if approved:
            variants = [v.strip() for v in variants_str.split(",") if v.strip()]
            edits: dict[str, object] = {"location_query": loc_str.strip()}
            if variants:
                edits["title_variants"] = variants
            run_graph(Command(resume=edits))
            st.rerun()
        return

    st.markdown('<div class="tms-eyebrow">Step 2 · Human-in-the-Loop Clarification</div>', unsafe_allow_html=True)
    st.title("Clarifying questions")
    st.caption("A few details are needed to narrow the search before querying live job postings.")

    questions = interrupt_val["questions"]
    with st.form("clarify_form"):
        answers = [st.text_input(q, key=f"q_{i}") for i, q in enumerate(questions)]
        submitted = st.form_submit_button("Continue analysis", type="primary")
    if submitted:
        run_graph(Command(resume=answers))
        st.rerun()


def render_error():
    heading, message = st.session_state.error or (
        "Request could not be completed",
        "An unexpected error occurred. Please start a new request.",
    )
    st.markdown('<div class="tms-eyebrow">Run Status</div>', unsafe_allow_html=True)
    st.title(heading)
    st.error(message)
    if st.button("Start a new request", type="primary"):
        reset_session()
        st.rerun()


def render_brief():
    result = st.session_state.result
    brief = result["brief"]
    request = result["request"]
    merged = result.get("merged_analysis") or {}
    rn = brief.get("run_notes") or {}
    currency = _resolve_currency(result)

    st.markdown('<div class="tms-eyebrow">Talent Market Intelligence</div>', unsafe_allow_html=True)
    st.title(f"Market brief: {request.get('role', '')} — {request.get('location', '')}")

    # Headline metric cards
    open_jobs = merged.get("open_jobs_count", rn.get("open_jobs_count", 0))
    n_postings = merged.get("n_postings", rn.get("postings_analysed", 0))
    n_salaried = merged.get("n_salaried_non_predicted", 0)
    median_sal = merged.get("median_salary", 0.0)
    median_display = format_money(median_sal, currency) if n_salaried > 0 else "Not disclosed"
    native_ccy = merged.get("native_currency")
    fx_tag = f" (from {native_ccy})" if (native_ccy and native_ccy != currency) else ""
    median_sub = f"Annual{fx_tag} · {n_salaried} disclosed" if n_salaried > 0 else "No non-predicted pay"
    outlook_val = brief["hiring_outlook"]["value"]

    cards = [
        ("Open jobs", f"{open_jobs:,}", "Total Adzuna matches"),
        ("Postings analysed", f"{n_postings:,}", "Deduplicated & relevant"),
        ("Median salary", median_display, median_sub),
        ("Hiring outlook", outlook_val, "Demand-side indicator"),
    ]
    for col, (label, val, sub) in zip(st.columns(4), cards):
        with col:
            with st.container(border=True):
                st.markdown(
                    f'<div class="tms-metric-label">{label}</div>'
                    f'<div class="tms-metric-value">{val}</div>'
                    f'<div class="tms-metric-sub">{sub}</div>',
                    unsafe_allow_html=True,
                )

    # Executive summary & outlook rationale
    st.subheader("Summary")
    st.write(brief["summary"])

    outlook_variant = {
        "Favourable": "high",
        "Competitive": "medium",
        "Hard to fill": "hard",
    }.get(outlook_val, "low")
    with st.container(border=True):
        st.markdown(
            f"{_badge_html('Outlook: ' + outlook_val, outlook_variant)} "
            f"{brief['hiring_outlook']['reason']}",
            unsafe_allow_html=True,
        )

    # Evidence-backed insights
    st.subheader("Insights")
    for insight in brief["insights"]:
        conf = insight["confidence"]
        conf_variant = {"High": "high", "Medium": "medium", "Low": "low"}.get(conf, "low")
        urls = insight.get("evidence_urls") or []
        links_md = ""
        if urls:
            links = " · ".join(f"[{idx + 1}]({u})" for idx, u in enumerate(urls))
            links_md = f" &nbsp;|&nbsp; Sources: {links}"
        with st.container(border=True):
            st.markdown(
                f"{_badge_html(conf + ' confidence', conf_variant)}"
                f'<span class="tms-meta">based on {insight["n_postings"]} postings{links_md}</span>',
                unsafe_allow_html=True,
            )
            st.write(insight["text"])

    # Campaign recommendations
    st.subheader("Recommendations")
    rec = brief["recommendations"]
    r_col1, r_col2, r_col3 = st.columns([1.1, 1.3, 1.6])
    with r_col1:
        with st.container(border=True):
            st.markdown('<div class="tms-metric-label">Recommended title</div>', unsafe_allow_html=True)
            st.write(rec["job_title"] or "—")
    with r_col2:
        with st.container(border=True):
            st.markdown('<div class="tms-metric-label">Annual salary band (IQR)</div>', unsafe_allow_html=True)
            st.write(rec["salary_band"] or "Not available")
    with r_col3:
        with st.container(border=True):
            st.markdown('<div class="tms-metric-label">Lead JD skills</div>', unsafe_allow_html=True)
            st.write(", ".join(rec["top_skills"]) if rec["top_skills"] else "Not enough data")

    # Salary and skills tables
    top_skills = merged.get("top_skills") or []
    if merged:
        st.subheader("Salary and skills breakdown")
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.caption("Annual compensation benchmarks (non-predicted)")
            sal_rows = [
                {"Benchmark": "25th percentile (Q1)", "Value": format_money(merged.get("q1_salary", 0), currency) if n_salaried else "Not disclosed"},
                {"Benchmark": "Median (50th percentile)", "Value": format_money(median_sal, currency) if n_salaried else "Not disclosed"},
                {"Benchmark": "75th percentile (Q3)", "Value": format_money(merged.get("q3_salary", 0), currency) if n_salaried else "Not disclosed"},
                {"Benchmark": "Pay disclosure rate", "Value": f"{format_pct(merged.get('pay_disclosure_rate', 0.0))} ({n_salaried} of {n_postings})"},
                {"Benchmark": "Predicted estimates excluded", "Value": str(merged.get("n_salary_predicted", 0))},
            ]
            st.dataframe(sal_rows, hide_index=True, use_container_width=True)
        with t_col2:
            st.caption("Most-requested skills (counted once per posting)")
            if top_skills:
                skill_rows = [
                    {
                        "Skill": name,
                        "Postings": count,
                        "Share": format_pct(count / n_postings) if n_postings else "0.0%",
                    }
                    for name, count in top_skills
                ]
                st.dataframe(skill_rows, hide_index=True, use_container_width=True)
            else:
                st.caption("No recurring skills extracted from this posting sample.")

    # Simple bar chart of top skills (explicitly sorted descending by Postings count)
    if top_skills:
        st.subheader("Top skills demand")
        sorted_skills = sorted(top_skills, key=lambda x: (-x[1], x[0].lower()))
        skill_order = [name for name, _ in sorted_skills]
        chart_rows = [{"Skill": name, "Postings": count} for name, count in sorted_skills]
        chart = (
            alt.Chart(alt.Data(values=chart_rows))
            .mark_bar(color="#3B82F6", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Skill:N", sort=skill_order, title="Skill", axis=alt.Axis(labelAngle=-35)),
                y=alt.Y("Postings:Q", title="Postings", axis=alt.Axis(tickMinStep=1)),
                tooltip=["Skill:N", "Postings:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(chart, use_container_width=True)

    # Collapsible run notes
    with st.expander("Run notes and methodology"):
        q_asked = rn.get("questions_asked") or []
        a_given = rn.get("answers_given") or []
        assumptions = rn.get("assumptions") or []
        st.markdown(
            f"- **Questions asked:** {', '.join(q_asked) if q_asked else 'None (request was clear)'}\n"
            f"- **Answers given:** {', '.join(a_given) if a_given else 'n/a'}\n"
            f"- **Postings analysed:** {rn.get('postings_analysed', n_postings)}\n"
            f"- **Open jobs reported by Adzuna:** {rn.get('open_jobs_count', open_jobs):,}\n"
            f"- **Search broadening retries:** {rn.get('retries_used', 0)} (max 2)\n"
            f"- **Clarification rounds:** {rn.get('clarify_rounds_used', 0)}\n"
            f"- **Assumptions / notes:** {'; '.join(assumptions) if assumptions else 'None'}"
        )
        st.json(rn)

    st.divider()
    d_col1, d_col2, d_col3 = st.columns(3)
    with d_col1:
        st.download_button(
            "Download brief.json",
            json.dumps(brief, indent=2),
            "brief.json",
            "application/json",
            use_container_width=True,
        )
    with d_col2:
        st.download_button(
            "Download brief.md",
            brief_to_markdown(brief, request),
            "brief.md",
            "text/markdown",
            use_container_width=True,
        )
    with d_col3:
        if st.button("Start a new request", use_container_width=True):
            reset_session()
            st.rerun()


def main():
    init_session()
    render_sidebar()

    # Optional ?sample=clear_run or ?sample=ambiguous_run shortcut (zero API calls).
    sample_param = st.query_params.get("sample")
    if sample_param and st.session_state.stage == "form":
        meta = {
            "clear_run": ("Data Analyst", "Bangalore"),
            "ambiguous_run": ("Software Engineer", "Austin, Texas"),
        }.get(sample_param)
        if meta and load_sample_into_session(sample_param, meta[0], meta[1]):
            st.query_params.clear()
            st.rerun()

    if st.session_state.stage == "form":
        render_hiring_request_form()
    elif st.session_state.stage == "clarifying":
        render_clarifying_questions()
    elif st.session_state.stage == "error":
        render_error()
    elif st.session_state.stage == "done":
        render_brief()


main()
