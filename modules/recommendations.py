"""
Personalised recommendations: how can the candidate become a better fit?

Two implementations with the same output shape:
* generate_ai_recommendations  — the LLM writes tailored advice (needs API key)
* generate_rule_based_recommendations — templated advice from the skill gap
  (demo mode). Always labelled as rule-based in the UI.

Ethics rule baked into both: we NEVER suggest adding experience, skills,
qualifications or certifications the candidate doesn't actually have.
"""

from __future__ import annotations

import json

from openai import OpenAI

from modules.ai_analyzer import (
    MAX_JOB_CHARS,
    MAX_RESUME_CHARS,
    SECURITY_RULES,
    as_dict_list,
    as_str,
    as_str_list,
    call_llm_json,
    wrap_untrusted,
)
from modules.skill_analyzer import SkillComparison, rank_by_importance, skill_category

HONESTY_RULES = (
    "HONESTY RULES:\n"
    "- NEVER suggest adding fake or exaggerated experience, skills, qualifications, metrics or certifications.\n"
    "- Keywords may only be suggested where the resume already supports them, or with an explicit "
    "'only if true' condition.\n"
    "- Missing skills are things to LEARN or BUILD, not to claim."
)

RECOMMENDATIONS_SYSTEM_PROMPT = f"""You are a supportive, honest career coach for software and AI roles.
Given a resume, a job description and a computed skill-gap analysis, give specific, actionable advice.

{SECURITY_RULES}

{HONESTY_RULES}

Return JSON with exactly these keys:
{{
  "overall_assessment": "3-4 sentences: how well the candidate fits and the biggest opportunity",
  "strengths": [string],                         // 3-5 genuine strengths relevant to this job
  "resume_improvements": [string],               // 4-6 concrete edits to wording, structure, or emphasis
  "skills_to_learn": [{{"skill": string, "why": string, "how": string}}],   // up to 5, highest impact first; "how" = a concrete mini-project or resource type
  "project_improvements": [{{"project": string, "suggestion": string}}],    // rewrite tips for EXISTING projects (impact, metrics they can measure, tech used)
  "keywords_to_include": [{{"keyword": string, "guidance": string}}],      // job keywords; guidance says where the resume already supports it, or "only if true"
  "experience_improvements": [string]            // 2-4 ways to build relevant experience (open source, projects, hackathons...)
}}
Be specific to THIS resume and THIS job. Refer to real projects/roles by name."""


def _empty_recommendations(source: str) -> dict:
    return {
        "overall_assessment": "",
        "strengths": [],
        "resume_improvements": [],
        "skills_to_learn": [],
        "project_improvements": [],
        "keywords_to_include": [],
        "experience_improvements": [],
        "source": source,
    }


def normalize_recommendations(raw: dict) -> dict:
    """Coerce raw LLM output into the exact shape the UI expects."""
    rec = _empty_recommendations("llm")
    rec.update(
        {
            "overall_assessment": as_str(raw.get("overall_assessment")),
            "strengths": as_str_list(raw.get("strengths"), limit=6),
            "resume_improvements": as_str_list(raw.get("resume_improvements"), limit=8),
            "skills_to_learn": as_dict_list(raw.get("skills_to_learn"), {"skill": "str", "why": "str", "how": "str"}, limit=6),
            "project_improvements": as_dict_list(raw.get("project_improvements"), {"project": "str", "suggestion": "str"}, limit=6),
            "keywords_to_include": as_dict_list(raw.get("keywords_to_include"), {"keyword": "str", "guidance": "str"}, limit=12),
            "experience_improvements": as_str_list(raw.get("experience_improvements"), limit=6),
        }
    )
    return rec


def generate_ai_recommendations(
    client: OpenAI,
    resume_text: str,
    job_text: str,
    skills: SkillComparison,
    semantic_pct: float,
    model: str | None = None,
) -> dict:
    """Ask the LLM for tailored, honest recommendations."""
    # Our own computed analysis is passed as context so the advice is grounded
    # in the same numbers the dashboard shows.
    context = json.dumps(
        {
            "semantic_similarity_percent": semantic_pct,
            "skill_coverage_percent": skills.coverage_pct,
            "matching_skills": skills.matching,
            "missing_skills": skills.missing,
            "additional_skills": skills.additional,
        }
    )
    user_prompt = "\n\n".join(
        [
            "Write recommendations as JSON.",
            wrap_untrusted("resume", resume_text, MAX_RESUME_CHARS),
            wrap_untrusted("job_description", job_text, MAX_JOB_CHARS),
            wrap_untrusted("analysis_context", context, 4000),
        ]
    )
    return normalize_recommendations(call_llm_json(client, RECOMMENDATIONS_SYSTEM_PROMPT, user_prompt, model))


# ---------------------------------------------------------------------------
# Demo mode: rule-based recommendations
# ---------------------------------------------------------------------------
_LEARNING_IDEAS = {
    "AI & Machine Learning": "Build a small end-to-end project with it (e.g. a notebook + a simple demo app) and publish it on GitHub.",
    "Web Development": "Build and deploy a small app using it, then link the live demo from your resume.",
    "Cloud & DevOps": "Containerise or deploy one of your existing projects using it, and document the steps in the README.",
    "Databases": "Add it as the storage layer of one of your existing projects.",
    "Data": "Analyse a public dataset with it and share the notebook and key charts.",
    "Languages": "Solve a few practice problems, then rebuild a small existing project in it.",
    "Tools & Practices": "Apply it to one of your existing repositories (e.g. add tests, a CI workflow, or a review process).",
    "Soft Skills": "Look for a team project, club role or hackathon where you can practise and evidence it.",
}


def generate_rule_based_recommendations(
    skills: SkillComparison, semantic_pct: float, resume_profile: dict, job_text: str = ""
) -> dict:
    """Template-based advice from the skill gap. Used when no API key is set."""
    rec = _empty_recommendations("rule-based")
    # Skills the job mentions most often are probably the most important.
    missing = rank_by_importance(skills.missing, job_text) if job_text else skills.missing

    rec["overall_assessment"] = (
        f"Your resume has an estimated semantic similarity of {semantic_pct:.0f}% with this job and covers "
        f"{skills.coverage_pct:.0f}% of the skills it mentions ({len(skills.matching)} of {len(skills.job_skills)}). "
        "Focus on the missing skills below that you can genuinely learn, and make the matching ones more visible."
    )
    if skills.matching:
        rec["strengths"] = [f"You already show these skills the job asks for: {', '.join(skills.matching[:8])}."]

    rec["resume_improvements"] = [
        "Mirror the job's wording for skills you genuinely have (e.g. use the same tool names the posting uses).",
        "Start each bullet with a strong action verb and end it with a measurable result where you have one.",
        "Put your most job-relevant project or experience near the top of its section.",
        "Keep a dedicated 'Technical Skills' section grouped by category so recruiters can scan it quickly.",
    ]
    rec["skills_to_learn"] = [
        {
            "skill": skill,
            "why": "Mentioned in the job description but not found in your resume.",
            "how": _LEARNING_IDEAS.get(skill_category(skill), "Build a small project that uses it and add it to GitHub."),
        }
        for skill in [s for s in missing if skill_category(s) != "Soft Skills"][:5]
    ]
    rec["project_improvements"] = [
        {
            "project": project.get("name", "Project")[:80],
            "suggestion": "State the problem, your specific contribution, the tech stack, and a measurable outcome "
            "(accuracy, users, time saved) — only numbers you can back up.",
        }
        for project in resume_profile.get("projects", [])[:3]
    ]
    rec["keywords_to_include"] = [
        {"keyword": skill, "guidance": "Already supported by your resume — make sure it appears in your skills section and in a bullet that shows how you used it."}
        for skill in skills.matching[:6]
    ] + [
        {"keyword": skill, "guidance": "Only add this if you genuinely have experience with it."}
        for skill in missing[:4]
    ]
    rec["experience_improvements"] = [
        "Contribute to an open-source project that uses the job's core technologies.",
        "Join a hackathon or team project to build evidence of collaboration on a real codebase.",
        "Turn one missing skill into a portfolio project with a live demo and a clear README.",
    ]
    return rec
