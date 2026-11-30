import pytest

from modules.skill_analyzer import (
    analyze_skills,
    compare_skills,
    extract_skills,
    normalize_skill,
    rank_by_importance,
)


def test_extracts_skills_and_aliases():
    skills = extract_skills("Built models with sklearn and deployed on k8s using Postgres and Node.js")
    assert {"scikit-learn", "Kubernetes", "PostgreSQL", "Node.js"} <= skills


def test_word_boundaries_prevent_false_positives():
    assert "Java" not in extract_skills("I write JavaScript daily")
    assert "REST APIs" not in extract_skills("I will do the rest of the work")
    assert "Excel" not in extract_skills("I excel at teamwork")
    assert "Go" not in extract_skills("Let's go build something")


def test_special_character_skills():
    skills = extract_skills("Languages: C++, C#, Python")
    assert {"C++", "C#", "Python"} <= skills


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("postgres", "PostgreSQL"),
        ("Python 3.10", "Python"),
        ("Machine learning fundamentals", "Machine Learning"),
        ("Docker (containers)", "Docker"),
        ("Quantum Basket Weaving", "Quantum Basket Weaving"),
    ],
)
def test_normalize_skill(raw, expected):
    assert normalize_skill(raw) == expected


def test_compare_skills_sets():
    result = compare_skills(["Python", "SQL", "Flask"], ["python", "Docker", "SQL"])
    assert result.matching == ["Python", "SQL"]
    assert result.missing == ["Docker"]
    assert result.additional == ["Flask"]
    assert result.coverage_pct == pytest.approx(66.7)


def test_aliases_count_as_the_same_skill():
    result = compare_skills(["postgres", "sklearn"], ["PostgreSQL", "scikit-learn"])
    assert result.missing == []
    assert result.coverage_pct == 100.0


def test_unknown_skill_matches_if_mentioned_in_resume_text():
    result = compare_skills([], ["Document Understanding"], resume_text="Worked on document understanding pipelines.")
    assert result.matching == ["Document Understanding"]


def test_empty_job_skills_gives_zero_coverage_and_note():
    result = compare_skills(["Python"], [])
    assert result.coverage_pct == 0.0
    assert result.notes


def test_analyze_skills_on_samples(sample_resume_bytes, sample_jobs):
    from modules.resume_parser import parse_resume

    resume = parse_resume("r.pdf", sample_resume_bytes)
    ml_job, frontend_job = sample_jobs.values()
    ml = analyze_skills(resume, ml_job)
    fe = analyze_skills(resume, frontend_job)
    assert {"Python", "Pandas", "scikit-learn"} <= set(ml.matching)
    assert "Docker" in ml.missing
    assert {"React", "TypeScript"} <= set(fe.missing)
    assert ml.coverage_pct > fe.coverage_pct


def test_category_breakdown_dataframe():
    df = compare_skills(["Python"], ["Python", "Docker"]).category_breakdown()
    assert set(df.columns) == {"category", "status", "count"}
    assert df["count"].sum() == 2


def test_rank_by_importance():
    job = "Docker Docker Docker. Kubernetes. AWS AWS."
    assert rank_by_importance(["AWS", "Kubernetes", "Docker"], job) == ["Docker", "AWS", "Kubernetes"]
