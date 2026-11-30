"""
Skill gap analysis: which skills does the job want, and which does the resume show?

Two complementary extraction methods feed one comparison:

1. Keyword NLP (always runs, no API needed): a curated skill vocabulary with
   aliases ("k8s" -> Kubernetes, "sklearn" -> scikit-learn) matched with
   word-boundary regular expressions.
2. LLM extraction (when an API key is available): skills the LLM pulled out of
   the resume / job description, normalised onto the same vocabulary.

Skills are compared by a lowercase canonical key, so "Postgres" and
"PostgreSQL" count as the same skill.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable

import pandas as pd

# ---------------------------------------------------------------------------
# Skill vocabulary:  category -> {Canonical Name: [aliases]}
#
# Aliases are matched case-insensitively, EXCEPT ones starting with "=" which
# are case-sensitive. That's how we match "REST" (the API style) without
# matching "the rest of", or "Excel" without matching "excel at".
# ---------------------------------------------------------------------------
SKILL_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "Languages": {
        "Python": ["python", "python3"],
        "Java": ["java"],
        "JavaScript": ["javascript", "js", "es6", "es6+"],
        "TypeScript": ["typescript"],
        "C++": ["c++", "cpp"],
        "C#": ["c#", "csharp"],
        "Go": ["golang"],
        "Rust": ["rust"],
        "Kotlin": ["kotlin"],
        "Swift": ["=Swift"],
        "Ruby": ["ruby"],
        "PHP": ["php"],
        "R": ["=R", "r programming", "rstudio"],
        "MATLAB": ["matlab"],
        "SQL": ["sql"],
        "Bash": ["bash", "shell scripting"],
        "HTML": ["html", "html5"],
        "CSS": ["css", "css3"],
    },
    "AI & Machine Learning": {
        "Machine Learning": ["machine learning", "=ML"],
        "Deep Learning": ["deep learning"],
        "NLP": ["nlp", "natural language processing"],
        "Computer Vision": ["computer vision", "opencv"],
        "LLMs": ["llm", "llms", "large language model", "large language models"],
        "Transformers": ["transformers", "transformer models", "transformer model"],
        "Embeddings": ["embeddings", "sentence embeddings", "vector embeddings"],
        "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
        "PyTorch": ["pytorch", "torch"],
        "TensorFlow": ["tensorflow"],
        "Keras": ["keras"],
        "Hugging Face": ["hugging face", "huggingface"],
        "OpenAI API": ["openai", "openai api"],
        "XGBoost": ["xgboost"],
        "Prompt Engineering": ["prompt engineering"],
        "Generative AI": ["generative ai", "genai"],
        "MLOps": ["mlops"],
        "Statistics": ["statistics", "statistical analysis"],
    },
    "Data": {
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "Matplotlib": ["matplotlib"],
        "Seaborn": ["seaborn"],
        "Plotly": ["plotly"],
        "Tableau": ["tableau"],
        "Power BI": ["power bi", "powerbi"],
        "Excel": ["=Excel", "microsoft excel"],
        "Data Analysis": ["data analysis", "data analytics", "analysed data", "analyzed data"],
        "Data Visualization": ["data visualization", "data visualisation"],
        "ETL": ["etl", "data pipelines", "data pipeline"],
        "Apache Spark": ["pyspark", "apache spark", "=Spark"],
        "Jupyter": ["jupyter", "jupyter notebook"],
    },
    "Web Development": {
        "React": ["react", "react.js", "reactjs"],
        "Next.js": ["next.js", "nextjs"],
        "Vue.js": ["vue", "vue.js", "vuejs"],
        "Angular": ["angular"],
        "Node.js": ["node.js", "nodejs"],
        "Express.js": ["express.js", "expressjs"],
        "Django": ["django"],
        "Flask": ["flask"],
        "FastAPI": ["fastapi"],
        "Streamlit": ["streamlit"],
        "REST APIs": ["=REST", "rest api", "rest apis", "restful"],
        "GraphQL": ["graphql"],
        "Tailwind CSS": ["tailwind", "tailwind css"],
        "Redux": ["redux"],
        "Webpack": ["webpack"],
        "Vite": ["vite"],
        "Figma": ["figma"],
        "Web Accessibility": ["web accessibility", "wcag", "accessible"],
        "Web Performance": ["core web vitals", "web performance", "page performance"],
    },
    "Databases": {
        "PostgreSQL": ["postgresql", "postgres"],
        "MySQL": ["mysql"],
        "SQLite": ["sqlite"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "NoSQL": ["nosql"],
        "Firebase": ["firebase"],
    },
    "Cloud & DevOps": {
        "AWS": ["aws", "amazon web services"],
        "GCP": ["gcp", "google cloud"],
        "Azure": ["azure"],
        "Docker": ["docker", "containerise", "containerize"],
        "Kubernetes": ["kubernetes", "k8s"],
        "CI/CD": ["ci/cd", "continuous integration", "github actions"],
        "Linux": ["linux"],
        "Terraform": ["terraform"],
    },
    "Tools & Practices": {
        "Git": ["git"],
        "GitHub": ["github"],
        "Agile": ["agile", "scrum"],
        "Unit Testing": ["unit testing", "unit tests", "component tests"],
        "pytest": ["pytest"],
        "Jest": ["jest"],
        "React Testing Library": ["react testing library"],
        "Code Review": ["code review", "code reviews"],
        "OOP": ["oop", "object-oriented programming", "object oriented programming"],
        "Data Structures": ["data structures"],
        "Algorithms": ["algorithms"],
    },
    "Soft Skills": {
        "Communication": ["communication", "communicating"],
        "Teamwork": ["teamwork", "team player", "collaboration", "collaborate", "team of"],
        "Leadership": ["leadership", "led a team", "mentoring"],
        "Problem Solving": ["problem solving", "problem-solving"],
        "Time Management": ["time management"],
        "Critical Thinking": ["critical thinking"],
        "Presentation": ["presented", "presentation", "present findings"],
        "Attention to Detail": ["attention to detail", "eye for detail", "eye for design detail"],
    },
}

OTHER_CATEGORY = "Other"

# Characters that may NOT appear directly before/after a skill for it to count.
# This is our "word boundary" — stricter than \b because skills contain + # . /
_BOUNDARY_BEFORE = r"(?<![A-Za-z0-9_+#/])"
_BOUNDARY_AFTER = r"(?![A-Za-z0-9_+#&])"


@dataclass(frozen=True)
class _SkillPattern:
    canonical: str
    category: str
    regex: re.Pattern


@lru_cache(maxsize=1)
def _compiled_patterns() -> tuple[_SkillPattern, ...]:
    """Compile one regex per skill (all its aliases OR-ed together). Cached."""
    patterns = []
    for category, skills in SKILL_TAXONOMY.items():
        for canonical, aliases in skills.items():
            insensitive = [re.escape(a) for a in aliases if not a.startswith("=")]
            sensitive = [re.escape(a[1:]) for a in aliases if a.startswith("=")]
            parts = []
            if insensitive:
                parts.append("(?i:" + "|".join(insensitive) + ")")
            if sensitive:
                parts.append("(?:" + "|".join(sensitive) + ")")
            regex = re.compile(_BOUNDARY_BEFORE + "(?:" + "|".join(parts) + ")" + _BOUNDARY_AFTER)
            patterns.append(_SkillPattern(canonical, category, regex))
    return tuple(patterns)


@lru_cache(maxsize=1)
def _alias_lookup() -> dict[str, str]:
    """Map every lowercase alias and canonical name -> canonical name."""
    lookup = {}
    for skills in SKILL_TAXONOMY.values():
        for canonical, aliases in skills.items():
            lookup[canonical.lower()] = canonical
            for alias in aliases:
                lookup[alias.lstrip("=").lower()] = canonical
    return lookup


@lru_cache(maxsize=1)
def _category_lookup() -> dict[str, str]:
    return {canonical: cat for cat, skills in SKILL_TAXONOMY.items() for canonical in skills}


# ---------------------------------------------------------------------------
# Extraction & normalisation
# ---------------------------------------------------------------------------
def extract_skills(text: str) -> set[str]:
    """Find every known skill mentioned in text. Returns canonical names."""
    if not text:
        return set()
    return {p.canonical for p in _compiled_patterns() if p.regex.search(text)}


def normalize_skill(name: str) -> str:
    """
    Map a free-text skill (e.g. from the LLM) onto our vocabulary when possible.

    "postgres" -> "PostgreSQL";  "Python 3" -> "Python";
    "machine learning fundamentals" -> "Machine Learning";
    unknown skills are returned cleaned up but otherwise unchanged.
    """
    cleaned = re.sub(r"\s*\(.*?\)\s*", " ", str(name)).strip(" .,;:-")
    if not cleaned:
        return ""
    lookup = _alias_lookup()
    key = cleaned.lower()
    if key in lookup:
        return lookup[key]
    without_version = re.sub(r"\s*v?\d+(\.\d+)*\+?$", "", key)   # "python 3.10" -> "python"
    if without_version in lookup:
        return lookup[without_version]
    found = extract_skills(cleaned)
    if len(found) == 1:                                            # exactly one known skill inside
        return found.pop()
    return cleaned


def skill_category(skill: str) -> str:
    return _category_lookup().get(skill, OTHER_CATEGORY)


def _mentioned_in(skill: str, text: str) -> bool:
    """Is this (possibly unknown) skill literally mentioned in text?"""
    pattern = _BOUNDARY_BEFORE + re.escape(skill) + _BOUNDARY_AFTER
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
@dataclass
class SkillComparison:
    resume_skills: list[str]
    job_skills: list[str]
    matching: list[str]       # in the job AND the resume
    missing: list[str]        # in the job but NOT the resume
    additional: list[str]     # in the resume but not asked for by the job
    coverage_pct: float       # % of job skills the resume covers
    notes: list[str] = field(default_factory=list)

    def category_breakdown(self) -> pd.DataFrame:
        """Long-format table (category, status, count) for charts."""
        rows = [
            {"category": skill_category(s), "status": status, "skill": s}
            for status, skills in (("Matching", self.matching), ("Missing", self.missing), ("Additional", self.additional))
            for s in skills
        ]
        if not rows:
            return pd.DataFrame(columns=["category", "status", "count"])
        df = pd.DataFrame(rows)
        return df.groupby(["category", "status"], as_index=False).size().rename(columns={"size": "count"})


def _dedupe(skills: Iterable[str]) -> dict[str, str]:
    """Normalise a list of skills into {lowercase key: display name}."""
    result: dict[str, str] = {}
    for raw in skills:
        if not raw or not str(raw).strip():
            continue
        name = normalize_skill(str(raw))
        if name and len(name) <= 60:          # very long "skills" are sentences, not skills
            result.setdefault(name.lower(), name)
    return result


def compare_skills(resume_skills: Iterable[str], job_skills: Iterable[str], resume_text: str = "") -> SkillComparison:
    """
    Compare two skill lists. If resume_text is given, a job skill also counts as
    matching when it's literally mentioned anywhere in the resume — this catches
    niche skills that aren't in our vocabulary.
    """
    resume = _dedupe(resume_skills)
    job = _dedupe(job_skills)

    matching_keys = {k for k in job if k in resume}
    if resume_text:
        matching_keys |= {k for k in job if k not in matching_keys and _mentioned_in(job[k], resume_text)}

    sort = lambda names: sorted(names, key=str.lower)  # noqa: E731
    matching = sort(job[k] for k in matching_keys)
    missing = sort(job[k] for k in job if k not in matching_keys)
    additional = sort(resume[k] for k in resume if k not in job)
    coverage = round(100 * len(matching) / len(job), 1) if job else 0.0

    notes = []
    if not job:
        notes.append("No recognisable skills were found in the job description.")

    return SkillComparison(
        resume_skills=sort(resume.values()),
        job_skills=sort(job.values()),
        matching=matching,
        missing=missing,
        additional=additional,
        coverage_pct=coverage,
        notes=notes,
    )


def analyze_skills(
    resume_text: str,
    job_text: str,
    llm_resume_skills: Iterable[str] = (),
    llm_job_skills: Iterable[str] = (),
) -> SkillComparison:
    """Combine keyword-extracted and LLM-extracted skills, then compare."""
    resume_skills = extract_skills(resume_text) | set(llm_resume_skills)
    job_skills = extract_skills(job_text) | set(llm_job_skills)
    return compare_skills(resume_skills, job_skills, resume_text=resume_text)


def count_mentions(skill: str, text: str) -> int:
    """How many times a skill (any of its aliases) is mentioned in text."""
    for p in _compiled_patterns():
        if p.canonical == skill:
            return len(p.regex.findall(text))
    pattern = _BOUNDARY_BEFORE + re.escape(skill) + _BOUNDARY_AFTER
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def rank_by_importance(skills: Iterable[str], job_text: str) -> list[str]:
    """Order skills by how often the job description mentions them (most first)."""
    return sorted(skills, key=lambda s: (-count_mentions(s, job_text), s.lower()))
