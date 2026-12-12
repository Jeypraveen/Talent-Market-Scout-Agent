"""End-to-end CLI test: runs main.main() with mocked LLM/Adzuna, both for a
clear request (straight through) and an ambiguous one (scripted answers via
--answers, simulating the "resume with answers" interactive loop without a
real TTY). Verifies brief.json/brief.md/questions_asked.md are written.
"""
from __future__ import annotations

import json
import sys

from src import config as config_module
from src.schemas import BriefWording, ClarifyingQuestions, InsightWording, PostingExtractionBatch
from tests.conftest import ScriptedStructuredLLM, make_extraction, make_posting, queue_simple_fetch


def test_cli_clear_request_writes_outputs(monkeypatch, tmp_path, many_postings):
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Healthy demand.", insights=[InsightWording(key="demand_volume", text="Many postings.")],
        recommended_job_title="Data Analyst", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    out_dir = str(tmp_path / "clear_run")
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--role", "Data Analyst", "--location", "Bangalore", "--out", out_dir,
    ])

    import main
    main.main()

    brief = json.loads((tmp_path / "clear_run" / "brief.json").read_text())
    assert brief["summary"] == "Healthy demand."
    md = (tmp_path / "clear_run" / "brief.md").read_text()
    assert "Data Analyst" in md
    questions_md = (tmp_path / "clear_run" / "questions_asked.md").read_text()
    assert "request was clear" in questions_md


def test_cli_ambiguous_request_uses_scripted_answers(monkeypatch, tmp_path, many_postings):
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(
        is_clear=False, questions=["Software, civil, or mechanical engineer?", "Which city in Texas?"],
    )])
    from src.schemas import AnswerAssessment
    llm.queue(AnswerAssessment, [AnswerAssessment(is_vague=False, follow_up_questions=[], assumption_if_proceeding="")])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Summary.", insights=[InsightWording(key="demand_volume", text="Text.")],
        recommended_job_title="Engineer", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    out_dir = str(tmp_path / "ambiguous_run")
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--role", "Engineer", "--location", "Texas", "--out", out_dir,
        "--answers", "Software engineer", "Austin, Texas",
    ])

    import main
    main.main()

    questions_md = (tmp_path / "ambiguous_run" / "questions_asked.md").read_text()
    assert "Software, civil, or mechanical engineer?" in questions_md
    assert "Austin, Texas" in questions_md
    brief = json.loads((tmp_path / "ambiguous_run" / "brief.json").read_text())
    assert brief["run_notes"]["answers_given"] == ["Software engineer", "Austin, Texas"]


def test_cli_trace_flag_writes_per_node_trace(monkeypatch, tmp_path, many_postings):
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(many_postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="Healthy demand.", insights=[InsightWording(key="demand_volume", text="Many postings.")],
        recommended_job_title="Data Analyst", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="Reason.",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, many_postings)

    out_dir = str(tmp_path / "traced_run")
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--role", "Data Analyst", "--location", "Bangalore", "--out", out_dir, "--trace",
    ])

    import main
    main.main()

    trace = json.loads((tmp_path / "traced_run" / "trace.json").read_text())
    node_sequence = [step["node"][0] for step in trace]
    assert node_sequence == [
        "__start__", "intake", "recall_preferences", "check_clarity", "plan_search",
        "fetch_postings", "analyse_batch", "merge_analysis", "write_brief",
        "remember_preferences", "finalize",
    ]
    assert any("brief" in step["changed_fields"] for step in trace)


def test_cli_exits_cleanly_on_missing_api_key(monkeypatch, tmp_path):
    from src.config import MissingAPIKeyError

    def raise_missing(*a, **k):
        raise MissingAPIKeyError("Missing GEMINI_API_KEY: copy .env.example to .env")
    monkeypatch.setattr(config_module, "get_llm", raise_missing)

    monkeypatch.setattr(sys, "argv", [
        "main.py", "--role", "Data Analyst", "--location", "Bangalore", "--out", str(tmp_path / "out"),
    ])

    import main
    try:
        main.main()
        raised = False
    except SystemExit as e:
        raised = True
        assert e.code == 1
    assert raised
