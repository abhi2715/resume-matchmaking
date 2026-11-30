"""End-to-end pipeline tests (real embeddings, fake LLM)."""

import json

import modules.pipeline as pipeline
from modules.resume_parser import parse_resume
from tests.test_ai_analyzer import FakeClient, _http_error

import openai


class RoutingFakeClient(FakeClient):
    """Returns a different canned JSON depending on which prompt is being run."""

    def _create(self, **kwargs):
        system = kwargs["messages"][0]["content"]
        if "extracts structured data from resumes" in system:
            self.content = json.dumps({"candidate_name": "Jordan Lee", "technical_skills": ["Python", "PyTorch"]})
        elif "analyses job descriptions" in system:
            self.content = json.dumps({"job_title": "ML Intern", "required_skills": ["Python", "Docker"]})
        else:
            self.content = json.dumps({"overall_assessment": "Solid fit.", "strengths": ["Python"]})
        return super()._create(**kwargs)


def _resume(sample_resume_bytes):
    return parse_resume("r.pdf", sample_resume_bytes)


def test_demo_mode_pipeline(sample_resume_bytes, sample_jobs):
    result = pipeline.run_analysis(_resume(sample_resume_bytes), list(sample_jobs.values())[0], api_key=None)
    assert not result.used_llm
    assert result.recommendations["source"] == "rule-based"
    assert 0 <= result.overall_score <= 100
    assert result.resume_profile["candidate_name"] == "Jordan Lee"
    assert "# ResumeIQ Analysis Report" in pipeline.build_markdown_report(result)


def test_ai_mode_pipeline(monkeypatch, sample_resume_bytes, sample_jobs):
    monkeypatch.setattr(pipeline, "create_client", lambda key: RoutingFakeClient())
    result = pipeline.run_analysis(_resume(sample_resume_bytes), list(sample_jobs.values())[0], api_key="sk-test", model="gpt-4o-mini")
    assert result.used_llm
    assert result.job_profile["job_title"] == "ML Intern"
    assert result.recommendations["overall_assessment"] == "Solid fit."
    assert "PyTorch" in result.skills.resume_skills   # LLM skills merged with keyword skills


def test_ai_failure_falls_back_to_rule_based(monkeypatch, sample_resume_bytes, sample_jobs):
    failing = FakeClient(error=_http_error(openai.AuthenticationError, 401))
    monkeypatch.setattr(pipeline, "create_client", lambda key: failing)
    result = pipeline.run_analysis(_resume(sample_resume_bytes), list(sample_jobs.values())[0], api_key="sk-bad")
    assert not result.used_llm
    assert result.warnings and "rejected" in result.warnings[0]
    assert result.recommendations["skills_to_learn"]
