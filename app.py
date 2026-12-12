"""Streamlit UI: a minimal, business-plain front end for the same graph
main.py drives from the CLI. Keeps the agent/thread_id in st.session_state
(per-browser-session, not shared across users) so the pause/resume survives
Streamlit's rerun-on-every-interaction model.
"""
from __future__ import annotations

import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from src.config import MissingAPIKeyError  # noqa: E402
from src.graph import build_graph  # noqa: E402
from src.render import brief_to_markdown  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", layout="centered")

st.markdown(
    """
    <style>
    .block-container { max-width: 900px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_app():
    from langgraph.store.memory import InMemoryStore
    from src.config import load_persisted_store
    store = InMemoryStore()
    load_persisted_store(store)  # stretch goal: remembered currency, if any
    return build_graph(store=store)


def init_session():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "stage" not in st.session_state:
        st.session_state.stage = "form"  # form -> clarifying -> done
    if "result" not in st.session_state:
        st.session_state.result = None


def run_graph(payload):
    app = get_app()
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    try:
        result = app.invoke(payload, config=cfg)
    except MissingAPIKeyError as exc:
        st.error(str(exc))
        return
    st.session_state.result = result
    st.session_state.stage = "clarifying" if "__interrupt__" in result else "done"


def render_hiring_request_form():
    st.title("Hiring request")
    with st.form("hiring_request"):
        role = st.text_input("Role", placeholder="e.g. Data Analyst")
        location = st.text_input("Location", placeholder="e.g. Bangalore")
        col1, col2 = st.columns(2)
        with col1:
            seniority = st.text_input("Seniority (optional)", placeholder="e.g. Senior")
        with col2:
            currency = st.text_input("Currency (optional)", placeholder="e.g. INR")
        remote = st.selectbox("Remote?", ["Unspecified", "Yes", "No"])
        submitted = st.form_submit_button("Run agent")

    if submitted:
        if not role or not location:
            st.warning("Role and location are both required.")
            return
        remote_val = {"Unspecified": None, "Yes": True, "No": False}[remote]
        payload = {
            "raw_request": f"{role}, {location}",
            "request": {
                "role": role, "location": location,
                "seniority": seniority or None, "remote": remote_val,
                "currency": currency or None,
            },
        }
        run_graph(payload)
        st.rerun()


def render_clarifying_questions():
    st.title("Clarifying questions")
    st.caption("The request was ambiguous — answer below to continue.")
    questions = st.session_state.result["__interrupt__"][0].value["questions"]
    with st.form("clarify_form"):
        answers = [st.text_input(q, key=f"q_{i}") for i, q in enumerate(questions)]
        submitted = st.form_submit_button("Submit answers")
    if submitted:
        run_graph(Command(resume=answers))
        st.rerun()


def render_brief():
    brief = st.session_state.result["brief"]
    request = st.session_state.result["request"]

    st.title(f"Market brief: {request.get('role', '')} — {request.get('location', '')}")
    st.subheader("Summary")
    st.write(brief["summary"])

    st.subheader("Insights")
    for insight in brief["insights"]:
        st.markdown(f"**[{insight['confidence']}]** {insight['text']}  \n_n={insight['n_postings']} postings_")

    st.subheader("Recommendations")
    rec = brief["recommendations"]
    st.table({
        "Job title": [rec["job_title"]],
        "Salary band": [rec["salary_band"]],
        "Top skills": [", ".join(rec["top_skills"])],
    })

    merged = st.session_state.result.get("merged_analysis", {})
    top_skills = merged.get("top_skills", [])
    if top_skills:
        st.subheader("Top skills (mentions across analysed postings)")
        st.bar_chart({name: count for name, count in top_skills})

    st.subheader("Hiring outlook")
    st.info(f"**{brief['hiring_outlook']['value']}** — {brief['hiring_outlook']['reason']}")

    st.subheader("Run notes")
    st.json(brief["run_notes"])

    col1, col2 = st.columns(2)
    with col1:
        st.download_button("Download brief.json", json.dumps(brief, indent=2), "brief.json", "application/json")
    with col2:
        st.download_button("Download brief.md", brief_to_markdown(brief, request), "brief.md", "text/markdown")

    if st.button("Start a new request"):
        for key in ("thread_id", "stage", "result"):
            st.session_state.pop(key, None)
        st.rerun()


def main():
    init_session()
    st.sidebar.title("Talent Market Scout Agent")
    st.sidebar.caption("Hiring request → market brief, backed by real job postings.")

    if st.session_state.stage == "form":
        render_hiring_request_form()
    elif st.session_state.stage == "clarifying":
        render_clarifying_questions()
    elif st.session_state.stage == "done":
        render_brief()


main()
