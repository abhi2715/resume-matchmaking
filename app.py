"""
ResumeIQ — AI-Powered Resume Analyzer & Job Matcher (Streamlit UI).

This file is ONLY the user interface: it collects inputs, calls
modules.pipeline.run_analysis, and renders the results. All analysis logic
lives in modules/.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from modules.pipeline import AnalysisResult, build_markdown_report, run_analysis
from modules.resume_parser import ResumeParsingError, parse_resume
from modules.semantic_matcher import MODEL_NAME, load_model
from utils.charts import category_comparison, score_breakdown, skill_distribution_donut
from utils.helpers import (
    PROJECT_ROOT,
    SAMPLE_DATA_DIR,
    get_api_key,
    get_config_value,
    get_model_name,
    is_valid_api_key_format,
    validate_job_description,
    word_count,
)

APP_NAME = "ResumeIQ"
TAGLINE = "Understand your resume. Discover your potential."
SAMPLE_RESUME_PATH = SAMPLE_DATA_DIR / "sample_resume.pdf"
# When the app runs on the OWNER's API key (e.g. a public deployment), cap how
# many AI analyses one browser session can run, to protect the owner's credits.
MAX_SERVER_KEY_ANALYSES = int(get_config_value("MAX_ANALYSES_PER_SESSION", "10") or 10)
CHART_CONFIG = {"displayModeBar": False}

# The brand mark: a document with a check, drawn as inline SVG.
MARK_SVG = (
    "<svg viewBox='0 0 16 16' fill='none' aria-hidden='true'>"
    "<path d='M4 1.5h5.5L12.5 4.5V14a.5.5 0 0 1-.5.5H4a.5.5 0 0 1-.5-.5V2a.5.5 0 0 1 .5-.5Z' stroke='white' stroke-width='1.3'/>"
    "<path d='M5.8 9.2 7.4 10.8 10.4 7.4' stroke='white' stroke-width='1.4' stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)

st.set_page_config(page_title=f"{APP_NAME}: resume analyzer and job matcher", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Small rendering helpers
# ---------------------------------------------------------------------------
def esc(value) -> str:
    """HTML-escape any untrusted text (resume, job description, LLM output)."""
    return html.escape(str(value or ""))


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def load_css() -> None:
    css = (PROJECT_ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def chips(skills: list[str], kind: str) -> str:
    if not skills:
        return "<div class='empty'>None found</div>"
    return "".join(f"<span class='chip {kind}'>{esc(s)}</span>" for s in skills)


def metric_card(label: str, value: str, sub: str = "", progress: float | None = None, primary: bool = False) -> str:
    bar = f"<div class='progress'><div style='width:{max(0, min(100, progress)):.0f}%'></div></div>" if progress is not None else ""
    return (
        f"<div class='metric-card{' primary' if primary else ''}'>"
        f"<div class='metric-label'>{esc(label)}</div>"
        f"<div class='metric-value'>{esc(value)}</div>"
        f"<div class='metric-sub'>{esc(sub)}</div>{bar}</div>"
    )


def bullet_card(title: str, items: list[str]) -> None:
    if items:
        lis = "".join(f"<li>{esc(i)}</li>" for i in items)
        html_block(f"<div class='card'><h4>{esc(title)}</h4><ul>{lis}</ul></div>")


@st.cache_resource(show_spinner=f"Loading the {MODEL_NAME} embedding model (first run only)…")
def get_embedding_model():
    """Load the Sentence Transformer once per server process."""
    return load_model()


# ---------------------------------------------------------------------------
# Sidebar: brand, navigation, AI settings
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[str, str | None, bool]:
    """Returns (page, api_key_to_use_or_None, using_server_key)."""
    with st.sidebar:
        html_block(f"<div class='brand'><span class='mark'>{MARK_SVG}</span>{APP_NAME}</div><div class='brand-line'>{TAGLINE}</div>")
        page = st.radio("Pages", ["Analyzer", "How it works", "About and privacy"], label_visibility="collapsed")

        st.divider()
        html_block("<div class='side-label'>AI engine</div>")

        server_key = get_api_key()
        active_key, using_server_key = None, False
        if server_key and is_valid_api_key_format(server_key):
            active_key, using_server_key = server_key, True
            st.caption(f"OpenAI connected, model `{get_model_name()}`")
        else:
            if server_key:
                st.warning("The configured OPENAI_API_KEY doesn't look valid. Keys start with `sk-`.")
            user_key = st.text_input(
                "OpenAI API key (optional)",
                type="password",
                help="Used only for this session to call OpenAI. It is never stored or logged.",
                placeholder="sk-...",
            )
            if user_key and not is_valid_api_key_format(user_key):
                st.error("That doesn't look like an OpenAI key. Keys start with `sk-`.")
            elif user_key:
                active_key = user_key.strip()
                st.caption(f"Using your key, model `{get_model_name()}`")
            else:
                st.caption("Without a key the app runs in demo mode: real semantic matching, rule-based advice.")

        demo = st.toggle(
            "Demo mode (no AI calls)",
            value=active_key is None,
            disabled=active_key is None,
            help="Uses keyword NLP and rule-based suggestions instead of OpenAI. Semantic matching still runs.",
        )
        if demo:
            active_key = None

        st.divider()
        st.caption("Resumes are read in memory and never saved.")
    return page, active_key, using_server_key


# ---------------------------------------------------------------------------
# Analyzer page
# ---------------------------------------------------------------------------
def render_hero() -> None:
    """Landing hero: what it is, for whom, one hard fact, and the product itself."""
    html_block(
        f"""
<div class='hero'>
  <div>
    <h1>Resume analyzer for early-career job seekers</h1>
    <p class='sub'>Upload a PDF resume and paste a job description. {APP_NAME} scores how closely they match,
    lists the skills you have and the ones you're missing, and suggests truthful edits.</p>
    <div class='fact'><span>PDFs up to 5 MB, read in memory and never saved</span><span>Embeddings by {MODEL_NAME}</span></div>
  </div>
  <div class='app-frame' role='img' aria-label='Example match report: sample resume against a machine learning intern job, overall match 55 percent'>
    <div class='app-frame__bar'><span><b>sample_resume.pdf</b> → ML Engineer Intern</span><span>demo</span></div>
    <div class='app-frame__body'>
      <div class='frame-score'><span class='big'>55%</span><span class='what'>overall match</span></div>
      <div class='meters'>
        <div class='meter'><span>Semantic similarity</span><div class='track'><div style='width:68%'></div></div><span class='val'>68%</span></div>
        <div class='meter'><span>Skill coverage</span><div class='track'><div style='width:43%'></div></div><span class='val'>43%</span></div>
      </div>
      <div class='frame-row'><span class='k'>Matching</span><div>{chips(["Python", "Pandas", "scikit-learn", "SQL", "Flask"], "match")}</div></div>
      <div class='frame-row'><span class='k'>Missing</span><div>{chips(["Docker", "PyTorch", "NLP", "Transformers"], "missing")}</div></div>
    </div>
  </div>
</div>
"""
    )


def panel_head(num: str, title: str) -> None:
    html_block(f"<div class='panel-head'><span class='num'>{num}</span><h3>{title}</h3></div>")


def render_inputs() -> tuple[str | None, str | None, str]:
    """Render upload + job description inputs. Returns (resume_text, resume_name, job_text)."""
    left, right = st.columns(2, gap="large")

    with left:
        panel_head("01", "Your resume")
        uploaded = st.file_uploader("Upload a PDF, up to 5 MB", type=["pdf"])
        use_sample = st.toggle("Use the sample resume instead", help="A fictional student resume for trying the app.")

        file_name, file_bytes = None, None
        if use_sample:
            file_name, file_bytes = SAMPLE_RESUME_PATH.name, SAMPLE_RESUME_PATH.read_bytes()
        elif uploaded is not None:
            file_name, file_bytes = uploaded.name, uploaded.getvalue()

        resume_text = None
        if file_bytes is not None:
            try:
                resume_text = parse_resume(file_name, file_bytes)
                st.success(f"Read {word_count(resume_text)} words from `{file_name}`.")
                with st.expander("View the extracted text"):
                    st.text(resume_text)
            except ResumeParsingError as exc:
                st.error(str(exc))

    with right:
        panel_head("02", "Job description")
        job_text = st.text_area(
            "Paste the full job description",
            key="jd_text",
            height=232,
            placeholder="Responsibilities, requirements and nice-to-haves…",
        )
        if job_text:
            st.caption(f"{word_count(job_text)} words")

    return resume_text, file_name, job_text or ""


def handle_analysis(resume_text: str | None, resume_name: str | None, job_text: str, api_key: str | None, using_server_key: bool) -> None:
    """Validate inputs, run the pipeline with a live status box, store results."""
    if not resume_text:
        st.error("Upload a readable PDF resume, or turn on the sample resume, first.")
        return
    jd_error = validate_job_description(job_text)
    if jd_error:
        st.error(jd_error)
        return

    if api_key and using_server_key:
        used = st.session_state.get("server_key_uses", 0)
        if used >= MAX_SERVER_KEY_ANALYSES:
            st.warning(
                f"You've used all {MAX_SERVER_KEY_ANALYSES} AI analyses for this session. "
                "This one runs in demo mode; add your own key in the sidebar for more."
            )
            api_key = None
        else:
            st.session_state.server_key_uses = used + 1

    get_embedding_model()  # warm the cached model (shows a spinner on first run)
    with st.status("Analysing your resume…", expanded=True) as status:
        try:
            result = run_analysis(resume_text, job_text, api_key=api_key, model=get_model_name(), progress=st.write)
        except Exception as exc:  # last-resort guard so the UI never shows a raw traceback
            status.update(label="The analysis stopped", state="error")
            st.error(f"Something went wrong during the analysis: {exc}")
            return
        status.update(label="Analysis complete", state="complete", expanded=False)

    st.session_state.result = result
    st.session_state.result_resume_name = resume_name
    st.session_state.result_resume_text = resume_text
    st.rerun()  # redraw without the landing hero, so the report sits under the inputs


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def render_results(result: AnalysisResult) -> None:
    sk, sem, rec = result.skills, result.semantic, result.recommendations
    st.divider()

    name = result.resume_profile.get("candidate_name") or st.session_state.get("result_resume_name") or "Your resume"
    job = result.job_profile.get("job_title") or "this job"
    tag = (
        f"<span class='tag ai'>AI analysis <span class='mono'>{esc(result.model)}</span></span>"
        if result.used_llm
        else "<span class='tag'>Demo mode: rule-based, not written by an LLM</span>"
    )
    html_block(
        f"<div class='report-head'><div class='k'>Match report</div>"
        f"<h2>{esc(name)} <span class='muted'>for</span> {esc(job)}</h2>{tag}</div>"
    )

    for warning in result.warnings:
        st.warning(warning)
    if not result.used_llm and not result.warnings:
        st.info(
            "Semantic similarity is computed for real with Sentence Transformers. In demo mode, skills come from "
            "keyword matching and the summary and advice are rule-based templates. Add an OpenAI key for AI analysis."
        )

    html_block(
        "<div class='metric-grid'>"
        + metric_card("Overall match", f"{result.overall_score:.0f}%", "Half semantic, half skills", result.overall_score, primary=True)
        + metric_card("Semantic similarity", f"{sem.percentage:.0f}%", sem.label, sem.percentage)
        + metric_card("Skill coverage", f"{sk.coverage_pct:.0f}%", f"{len(sk.matching)} of {len(sk.job_skills)} job skills", sk.coverage_pct)
        + metric_card("Missing skills", str(len(sk.missing)), "To learn, or to show more clearly")
        + "</div>"
        "<p class='note'>Scores estimate overlap in meaning and skills. They don't predict whether you'll be hired.</p>"
    )

    c1, c2 = st.columns([1.35, 1], gap="large")
    c1.plotly_chart(score_breakdown(sem.percentage, sk.coverage_pct, result.overall_score), width="stretch", config=CHART_CONFIG)
    c2.plotly_chart(skill_distribution_donut(len(sk.matching), len(sk.missing), len(sk.additional)), width="stretch", config=CHART_CONFIG)

    tabs = st.tabs(["Skill gap", "Recommendations", "Resume summary", "Match details", "Resume text"])
    with tabs[0]:
        render_skill_gap(result)
    with tabs[1]:
        render_recommendations(rec)
    with tabs[2]:
        render_profile(result.resume_profile)
    with tabs[3]:
        render_match_details(result)
    with tabs[4]:
        st.text(st.session_state.get("result_resume_text", ""))

    st.download_button(
        "Download the report",
        data=build_markdown_report(result),
        file_name="resumeiq_report.md",
        mime="text/markdown",
        help="A Markdown file with every score, skill list and recommendation.",
    )


def render_skill_gap(result: AnalysisResult) -> None:
    sk = result.skills
    cols = st.columns(3, gap="medium")
    sections = [
        ("Matching skills", "In the job description and your resume.", sk.matching, "match"),
        ("Missing skills", "In the job description, not found in your resume.", sk.missing, "missing"),
        ("Additional skills", "On your resume, not asked for by this job.", sk.additional, "extra"),
    ]
    for col, (title, hint, skills, kind) in zip(cols, sections):
        col.markdown(
            f"<div class='skill-col'><div class='skill-head'><h4>{title}</h4><span class='count'>{len(skills)}</span></div>"
            f"<div class='hint'>{hint}</div>{chips(skills, kind)}</div>",
            unsafe_allow_html=True,
        )
    for note in sk.notes:
        st.info(note)
    st.plotly_chart(category_comparison(sk.category_breakdown()), width="stretch", config=CHART_CONFIG)


def render_recommendations(rec: dict) -> None:
    if rec.get("source") != "llm":
        st.caption("Rule-based suggestions (demo mode), not written by an LLM.")
    if rec.get("overall_assessment"):
        html_block(f"<div class='card'><h4>Assessment</h4><p>{esc(rec['overall_assessment'])}</p></div>")

    left, right = st.columns(2, gap="large")
    with left:
        bullet_card("Strengths for this role", rec["strengths"])
        bullet_card("Resume edits", rec["resume_improvements"])
        bullet_card("Ways to build experience", rec["experience_improvements"])
    with right:
        if rec["skills_to_learn"]:
            html_block("<div class='section-title'>Skills to learn</div>")
            for item in rec["skills_to_learn"]:
                html_block(
                    f"<div class='card'><h4>{esc(item['skill'])}</h4><p>{esc(item['why'])}</p>"
                    f"<p class='how'><b>How:</b> {esc(item['how'])}</p></div>"
                )
        if rec["project_improvements"]:
            html_block("<div class='section-title'>Project descriptions</div>")
            for item in rec["project_improvements"]:
                html_block(f"<div class='card'><h4>{esc(item['project'])}</h4><p>{esc(item['suggestion'])}</p></div>")

    if rec["keywords_to_include"]:
        html_block("<div class='section-title'>Keywords to include, only where they're true</div>")
        st.dataframe(
            pd.DataFrame(rec["keywords_to_include"]).rename(columns={"keyword": "Keyword", "guidance": "Guidance"}),
            hide_index=True,
            width="stretch",
        )


def render_profile(profile: dict) -> None:
    if profile.get("source") != "llm":
        st.caption("Read with rule-based section parsing (demo mode), so it may miss details an AI read would catch.")
    if profile.get("summary"):
        html_block(f"<div class='card'><h4>Summary</h4><p>{esc(profile['summary'])}</p></div>")

    left, right = st.columns(2, gap="large")
    with left:
        html_block(
            "<div class='section-title'>Technical skills</div>" + chips(profile["technical_skills"], "match")
            + "<div class='section-title' style='margin-top:16px'>Soft skills</div>" + chips(profile["soft_skills"], "extra")
        )
        if profile["education"]:
            html_block("<div class='section-title' style='margin-top:16px'>Education</div>")
        for edu in profile["education"]:
            meta = " · ".join(x for x in (edu.get("institution"), edu.get("year")) if x)
            meta_html = f"<p class='meta'>{esc(meta)}</p>" if meta else ""
            details = f"<p>{esc(edu.get('details'))}</p>" if edu.get("details") else ""
            html_block(f"<div class='card'><h4>{esc(edu.get('degree'))}</h4>{meta_html}{details}</div>")
        bullet_card("Certifications", profile["certifications"])
    with right:
        if profile["experience"]:
            html_block("<div class='section-title'>Experience</div>")
        for exp in profile["experience"]:
            meta = " · ".join(x for x in (exp.get("organization"), exp.get("duration")) if x)
            meta_html = f"<p class='meta'>{esc(meta)}</p>" if meta else ""
            lis = "".join(f"<li>{esc(h)}</li>" for h in exp.get("highlights", []))
            html_block(f"<div class='card'><h4>{esc(exp.get('title'))}</h4>{meta_html}<ul>{lis}</ul></div>")
        if profile["projects"]:
            html_block("<div class='section-title'>Projects</div>")
        for proj in profile["projects"]:
            tech = ", ".join(proj.get("technologies", []))
            tech_html = f"<p class='how'>{esc(tech)}</p>" if tech else ""
            html_block(f"<div class='card'><h4>{esc(proj.get('name'))}</h4><p>{esc(proj.get('description'))}</p>{tech_html}</div>")


def render_match_details(result: AnalysisResult) -> None:
    sem = result.semantic
    st.markdown(
        f"""
**How the semantic score was calculated**

1. Both documents were split into chunks of about 150 words and embedded with `{MODEL_NAME}` (384-number vectors).
2. The chunk vectors were averaged into one vector per document.
3. Cosine similarity between the two vectors is `{sem.cosine_similarity:.3f}`, shown as **{sem.percentage:.1f}%** ({sem.label.lower()}).
4. Overall match = 0.5 × semantic ({sem.percentage:.1f}%) + 0.5 × skill coverage ({result.skills.coverage_pct:.1f}%) = **{result.overall_score:.1f}%**.

Cosine similarity measures how close two texts are in meaning, not whether you're qualified, so read it next to the skill gap.
"""
    )
    if sem.top_passages:
        html_block("<div class='section-title'>Resume passages closest to the job</div>")
        for passage, score in sem.top_passages:
            html_block(f"<div class='card'><div class='score'>{score:.0f}% similar</div><p>{esc(passage)}</p></div>")


# ---------------------------------------------------------------------------
# Other pages
# ---------------------------------------------------------------------------
def render_how_it_works() -> None:
    st.markdown("## How ResumeIQ scores a resume")
    steps = [
        ("01", "Read the PDF", "PyMuPDF reads the text layer from memory. Nothing is written to disk."),
        ("02", "Embed both texts", f"{MODEL_NAME} turns the resume and the job into 384-number vectors."),
        ("03", "Compare them", "Cosine similarity measures how close the two vectors are in meaning."),
        ("04", "Find the skill gap", "Keyword NLP and the LLM list matching, missing and additional skills."),
    ]
    cards = "".join(
        f"<div class='step'><div class='num'>{n}</div><div class='title'>{t}</div><div class='desc'>{d}</div></div>" for n, t, d in steps
    )
    html_block(f"<div class='steps'>{cards}</div>")
    st.markdown(
        f"""
### PDF text extraction
**PyMuPDF** reads your PDF's text layer directly from memory. Scanned, image-only PDFs have no text layer, so the app asks for a text-based export.

### Semantic similarity
A **Sentence Transformer** (`{MODEL_NAME}`) converts text into a 384-number vector that captures meaning.
"Built ML models" and "machine learning experience" end up close together even though the words differ.
The resume and job vectors are compared with **cosine similarity**:

$$\\cos(\\theta) = \\frac{{A \\cdot B}}{{\\lVert A \\rVert \\, \\lVert B \\rVert}}$$

A value of 1 means the vectors point the same way (very similar meaning); 0 means unrelated.

### Structured extraction
The **OpenAI API** in JSON mode turns free-form text into structured data: skills, education, experience, projects and certifications.
Every field is validated, and the resume and job text are treated strictly as data, so instructions hidden inside a document can't change the analysis.

### Skill gap
Skills found by **keyword matching** (a vocabulary of 100+ skills with aliases such as *k8s → Kubernetes*) and by the LLM are normalised and compared.
That gives **matching**, **missing** and **additional** skills, plus a coverage percentage.

### Recommendations
The LLM writes suggestions grounded in the computed skill gap, and is instructed never to suggest claiming experience you don't have.

### Overall score
`Overall = 50% semantic similarity + 50% skill coverage`. It's an estimate, not a hiring probability.
"""
    )


def render_about() -> None:
    st.markdown(
        """
## About ResumeIQ and your privacy

ResumeIQ is a portfolio project in Python. It covers PDF parsing, sentence embeddings, cosine similarity,
keyword extraction, structured LLM output and a Streamlit dashboard.

### What happens to your resume
- Your resume is read **in memory** and is never written to disk or a database.
- Closing the tab clears your session's results.
- In AI mode, the resume and job text are sent to the OpenAI API for analysis.
- An API key entered in the sidebar is used only for your session and is never stored.

### Limits of the scores
- Scores estimate text similarity and skill overlap. They don't predict hiring decisions.
- Keyword matching only knows the skills in its vocabulary; AI mode finds many more.
- Scanned image PDFs can't be read, because the app has no OCR.
"""
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    load_css()
    page, api_key, using_server_key = render_sidebar()

    if page == "How it works":
        render_how_it_works()
        return
    if page == "About and privacy":
        render_about()
        return

    if "result" not in st.session_state:
        render_hero()

    resume_text, resume_name, job_text = render_inputs()
    if st.button("Analyze resume", type="primary", width="stretch"):
        handle_analysis(resume_text, resume_name, job_text, api_key, using_server_key)

    if "result" in st.session_state:
        render_results(st.session_state.result)


main()
