"""scripts/verify_brief.py: must PASS on a genuine run's output, and must
FAIL (not silently pass) when a number is deliberately corrupted — proving
the verifier actually checks, not just that it runs.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from src import config as config_module
from src.graph import build_graph
from src.schemas import BriefWording, ClarifyingQuestions, InsightWording, PostingExtractionBatch
from scripts import verify_brief
from tests.conftest import ScriptedStructuredLLM, make_extraction, make_posting, queue_simple_fetch


def _generate_run(monkeypatch, out_dir: Path):
    postings = [make_posting(i, company=f"Co {i}") for i in range(35)]
    llm = ScriptedStructuredLLM()
    llm.queue(ClarifyingQuestions, [ClarifyingQuestions(is_clear=True, questions=[])])
    llm.queue(PostingExtractionBatch, [make_extraction(postings)])
    llm.queue(BriefWording, [BriefWording(
        summary="s", insights=[InsightWording(key="demand_volume", text="t")],
        recommended_job_title="x", recommended_salary_band="n/a",
        recommended_top_skills=["Python"], hiring_outlook_reason="r",
    )])
    monkeypatch.setattr(config_module, "get_llm", lambda *a, **k: llm)
    queue_simple_fetch(monkeypatch, llm, postings, total_count=500)

    app = build_graph()
    result = app.invoke(
        {"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(json.dumps(result["brief"], indent=2), encoding="utf-8")
    (out_dir / "postings.json").write_text(json.dumps(result["postings"], indent=2), encoding="utf-8")
    (out_dir / "posting_skills.json").write_text(json.dumps(result["posting_skills"], indent=2), encoding="utf-8")
    (out_dir / "facts.json").write_text(json.dumps(result["merged_analysis"], indent=2), encoding="utf-8")


def test_verify_brief_passes_on_genuine_run(monkeypatch, tmp_path):
    out_dir = tmp_path / "run"
    _generate_run(monkeypatch, out_dir)
    assert verify_brief.verify(str(out_dir)) is True


def test_verify_brief_fails_on_corrupted_facts(monkeypatch, tmp_path):
    out_dir = tmp_path / "run"
    _generate_run(monkeypatch, out_dir)

    facts_path = out_dir / "facts.json"
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    facts["median_salary"] = 99999999  # corrupt a number that should be checked
    facts_path.write_text(json.dumps(facts, indent=2), encoding="utf-8")

    assert verify_brief.verify(str(out_dir)) is False


def test_verify_brief_fails_on_empty_or_fake_evidence(monkeypatch, tmp_path):
    """verify_brief must reject insights whose evidence_ids are empty (when
    n_postings > 0) or reference a posting id not in postings.json."""
    out_dir = tmp_path / "run"
    _generate_run(monkeypatch, out_dir)

    brief_path = out_dir / "brief.json"
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    brief["insights"][0]["evidence_ids"] = ["nonexistent_id"]
    brief["insights"][0]["evidence_urls"] = ["https://bad.example/1"]
    brief_path.write_text(json.dumps(brief, indent=2), encoding="utf-8")

    assert verify_brief.verify(str(out_dir)) is False


def test_verify_brief_fails_on_corrupted_brief_prose_or_outlook(monkeypatch, tmp_path):
    """M1: verify_brief must inspect brief.json itself (prose numbers, outlook,
    confidence, salary_band, top_skills), not only facts.json."""
    out_dir = tmp_path / "run"
    _generate_run(monkeypatch, out_dir)

    brief_path = out_dir / "brief.json"
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    brief["summary"] = "The market contains 888,888 fabricated openings."
    brief_path.write_text(json.dumps(brief, indent=2), encoding="utf-8")
    assert verify_brief.verify(str(out_dir)) is False


def test_verify_brief_fails_on_missing_file(tmp_path):
    out_dir = tmp_path / "empty_run"
    out_dir.mkdir()
    try:
        verify_brief.verify(str(out_dir))
        raised = False
    except SystemExit as e:
        raised = True
        assert e.code == 1
    assert raised
