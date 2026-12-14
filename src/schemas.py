"""Pydantic v2 schemas used with `.with_structured_output()`.

Kept deliberately flat: no Unions, no free-form dicts, no Optional fields with
tricky defaults. Gemini's structured-output mode is the strictest target we
support, so every schema here is shaped to what it accepts — plain required
fields, lists of flat objects, and str/int/bool/float leaves only.

Numbers that the LLM fills in on *these* schemas (confidence, n_postings,
evidence ids) are never trusted — nodes.py overwrites them from the
code-computed facts JSON after the call returns. The LLM's only real jobs are
wording and per-posting extraction; see analysis.py / nodes.py.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClarifyingQuestions(BaseModel):
    """Output of check_clarity: 0-3 questions. Empty list = request is clear."""
    is_clear: bool = Field(description="True if role+location are unambiguous enough to search on")
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short, specific clarifying questions; empty if is_clear",
    )


class AnswerAssessment(BaseModel):
    """Output of validate_answers: did the user's answers resolve the ambiguity?"""
    is_vague: bool = Field(description="True if the answers are still too vague to search on")
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="If is_vague, 1-2 sharper follow-up questions; else empty",
    )
    assumption_if_proceeding: str = Field(
        default="",
        description="If we'll proceed anyway, the one assumption we're making; else empty string",
    )
    # The answers must change the search, not just be logged: these carry the
    # clarified role/location back into the request (empty = keep the original).
    resolved_role: str = Field(
        default="",
        description="The specific job title after applying the answers, e.g. 'Software Engineer'; empty if unchanged",
    )
    resolved_location: str = Field(
        default="",
        description="The specific location after applying the answers, e.g. 'Austin, Texas'; empty if unchanged",
    )


class PostingExtraction(BaseModel):
    """Per-posting LLM extraction: is this posting relevant, and what skills
    does it mention. Computed once per posting (or small batch) during the
    fetch/filter stage — never re-derives salary/recency/counts, those are
    code-only."""
    posting_id: str
    is_relevant: bool = Field(description="True if this posting genuinely matches the requested role")
    skills: list[str] = Field(default_factory=list, description="Skills/tech mentioned, raw as written")


class PostingExtractionBatch(BaseModel):
    extractions: list[PostingExtraction]


class RoleSynonyms(BaseModel):
    """Output of broaden_search retry 1: 2-4 alternative job titles for an unseen role."""
    synonyms: list[str] = Field(
        default_factory=list,
        description="2-4 closely related job title synonyms for searching a jobs board",
    )


class InsightWording(BaseModel):
    """One insight's text only — confidence/n_postings/evidence are stamped
    on afterwards from the facts JSON, never trusted from the LLM."""
    key: Literal["demand_volume", "compensation", "skills", "employers"] = Field(
        description="Facts-JSON insight key: demand_volume | compensation | skills | employers"
    )
    text: str = Field(description="1-2 sentence factual insight, using ONLY numbers present in the facts JSON given")


class BriefWording(BaseModel):
    """The wording half of the brief. All numbers quoted in these strings
    must come from the facts JSON the prompt was given; nodes.py validates
    this post-hoc and rejects/retries on any number that doesn't match.
    Recommendations and outlook reason are stamped deterministically in code."""
    summary: str = Field(description="2-3 sentence factual market summary with no unsupported hype adjectives")
    insights: list[InsightWording]
    recommended_job_title: str = Field(default="", description="Optional; code stamps the clarified role title")
    recommended_salary_band: str = Field(default="", description="Optional; code stamps the formatted IQR band")
    recommended_top_skills: list[str] = Field(default_factory=list, description="Optional; code stamps top 5 skills")
    hiring_outlook_reason: str = Field(default="", description="Optional; code stamps deterministic outlook_reason")


class ValidatedInsight(BaseModel):
    key: Literal["demand_volume", "compensation", "skills", "employers"]
    text: str
    confidence: Literal["High", "Medium", "Low"]
    n_postings: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)
    evidence_urls: list[str] = Field(default_factory=list)


class ValidatedRecommendation(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str] = Field(default_factory=list)


class ValidatedHiringOutlook(BaseModel):
    value: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class ValidatedBrief(BaseModel):
    """Full assembled brief validated through Pydantic v2 before exiting write_brief."""
    summary: str
    insights: list[ValidatedInsight]
    recommendations: ValidatedRecommendation
    hiring_outlook: ValidatedHiringOutlook
    run_notes: dict
    ad_recommendations: dict = Field(default_factory=dict)
