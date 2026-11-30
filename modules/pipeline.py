"""
The analysis pipeline: one function that runs the whole workflow.

app.py (the UI) only collects inputs and displays results; all the "thinking"
happens here, which keeps the UI simple and lets us test the workflow without
Streamlit.

Workflow:
  1. Embeddings + cosine similarity          (semantic_matcher)
  2. Structured extraction of resume & job    (ai_analyzer — LLM or rule-based)
  3. Skill gap analysis                       (skill_analyzer)
  4. Overall score                            (semantic_matcher.combine_scores)
  5. Recommendations                          (recommendations — LLM or rule-based)

If an LLM step fails (bad key, quota...), we fall back to rule-based results
and record a warning, so the user still gets an honest, clearly-labelled analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from modules.ai_analyzer import (
    AIAnalysisError,
    analyze_job_description,
    analyze_resume,
    build_offline_job_profile,
    build_offline_resume_profile,
    create_client,
)
from modules.recommendations import generate_ai_recommendations, generate_rule_based_recommendations
from modules.semantic_matcher import MatchResult, combine_scores, compute_semantic_match
from modules.skill_analyzer import SkillComparison, analyze_skills


@dataclass
class AnalysisResult:
    resume_profile: dict
    job_profile: dict
    semantic: MatchResult
    skills: SkillComparison
    overall_score: float
    recommendations: dict
    model: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def used_llm(self) -> bool:
        """True only if every AI-generated section really came from the LLM."""
        return all(
            part.get("source") == "llm" for part in (self.resume_profile, self.job_profile, self.recommendations)
        )


def run_analysis(
    resume_text: str,
    job_text: str,
    api_key: str | None = None,
    model: str | None = None,
    progress: Callable[[str], None] = lambda message: None,
) -> AnalysisResult:
    """Run the full analysis. Pass api_key=None for demo (rule-based) mode."""
    warnings: list[str] = []

    # 1. Semantic similarity (always local, no API needed)
    progress("Generating embeddings and computing cosine similarity…")
    semantic = compute_semantic_match(resume_text, job_text)

    # 2. Structured extraction
    client = create_client(api_key) if api_key else None
    resume_profile = job_profile = None
    if client:
        try:
            progress("Extracting resume information with AI…")
            resume_profile = analyze_resume(client, resume_text, model)
            progress("Analysing job requirements with AI…")
            job_profile = analyze_job_description(client, job_text, model)
        except AIAnalysisError as exc:
            warnings.append(f"AI extraction failed ({exc}) — showing rule-based results instead.")
            client = None  # don't try the LLM again for recommendations
    if resume_profile is None or job_profile is None:
        progress("Extracting resume information with keyword NLP…")
        resume_profile = resume_profile or build_offline_resume_profile(resume_text)
        job_profile = job_profile or build_offline_job_profile(job_text)

    # 3. Skill gap (keyword NLP + any LLM-extracted skills)
    progress("Comparing skills…")
    skills = analyze_skills(
        resume_text,
        job_text,
        llm_resume_skills=resume_profile["technical_skills"] + resume_profile["soft_skills"],
        llm_job_skills=job_profile["required_skills"] + job_profile["preferred_skills"] + job_profile["soft_skills"],
    )

    # 4. Overall score
    overall = combine_scores(semantic.percentage, skills.coverage_pct)

    # 5. Recommendations
    recommendations = None
    if client:
        try:
            progress("Writing personalised recommendations with AI…")
            recommendations = generate_ai_recommendations(client, resume_text, job_text, skills, semantic.percentage, model)
        except AIAnalysisError as exc:
            warnings.append(f"AI recommendations failed ({exc}) — showing rule-based suggestions instead.")
    if recommendations is None:
        recommendations = generate_rule_based_recommendations(skills, semantic.percentage, resume_profile, job_text)

    return AnalysisResult(
        resume_profile=resume_profile,
        job_profile=job_profile,
        semantic=semantic,
        skills=skills,
        overall_score=overall,
        recommendations=recommendations,
        model=model if api_key else None,
        warnings=warnings,
    )


def build_markdown_report(result: AnalysisResult) -> str:
    """A downloadable plain-text summary of the analysis."""
    r, s, rec = result, result.skills, result.recommendations
    source = "AI (OpenAI)" if r.used_llm else "Rule-based demo mode (no LLM)"
    lines = [
        "# ResumeIQ Analysis Report",
        "",
        f"- **Candidate:** {r.resume_profile.get('candidate_name') or 'Not detected'}",
        f"- **Job:** {r.job_profile.get('job_title') or 'Not detected'}",
        f"- **Analysis source:** {source}",
        "",
        "## Scores (estimates, not hiring probabilities)",
        f"- Overall match: **{r.overall_score:.1f}%** (50% semantic similarity + 50% skill coverage)",
        f"- Semantic similarity: {r.semantic.percentage:.1f}% (cosine = {r.semantic.cosine_similarity:.3f}) — {r.semantic.label}",
        f"- Skill coverage: {s.coverage_pct:.1f}% ({len(s.matching)} of {len(s.job_skills)} job skills)",
        "",
        "## Skills",
        f"- **Matching:** {', '.join(s.matching) or '—'}",
        f"- **Missing:** {', '.join(s.missing) or '—'}",
        f"- **Additional:** {', '.join(s.additional) or '—'}",
        "",
        "## Assessment",
        rec.get("overall_assessment") or "—",
    ]

    def section(title: str, items: list[str]) -> None:
        if items:
            lines.extend(["", f"## {title}", *[f"- {item}" for item in items]])

    section("Strengths", rec["strengths"])
    section("Resume improvements", rec["resume_improvements"])
    section("Skills to learn", [f"**{x['skill']}** — {x['why']} *How:* {x['how']}" for x in rec["skills_to_learn"]])
    section("Project description tips", [f"**{x['project']}** — {x['suggestion']}" for x in rec["project_improvements"]])
    section("Keywords (only where truthful)", [f"**{x['keyword']}** — {x['guidance']}" for x in rec["keywords_to_include"]])
    section("Building experience", rec["experience_improvements"])
    return "\n".join(lines) + "\n"
