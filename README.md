# ResumeIQ — AI-Powered Resume Analyzer & Job Matcher

> **Understand your resume. Discover your potential.**

ResumeIQ compares a PDF resume against a job description. It gives you:
- a **semantic match score** from sentence embeddings and cosine similarity
- a **skill-gap analysis** (matching, missing and additional skills)
- **personalised, honest recommendations** from an LLM

It's built with Python, Streamlit, Sentence Transformers and the OpenAI API. It doesn't use LangChain or agent frameworks, so every step of the pipeline is visible in plain Python.

![Landing page](docs/screenshots/landing.png)

---

## Problem statement

Applicants often can't tell how well their resume fits a specific role. They don't know which required skills they're missing, or how to tailor their resume without exaggerating. Recruiters and applicant-tracking systems scan for relevance and keywords. A plain keyword checker misses meaning ("built ML models" ≈ "machine learning experience"), and a pure-LLM tool is a black box.

ResumeIQ combines three signals:
- **transparent semantic similarity** (embeddings + cosine similarity)
- **explicit skill matching** (keyword NLP + LLM extraction)
- **LLM-written advice** grounded in those computed results and told never to suggest fabricating anything

## Key features

| Feature | How it works |
|---|---|
| **PDF resume upload** | PyMuPDF extracts text in memory. It validates file type, size, page count and magic bytes, and handles password-protected, corrupted and scanned (image-only) PDFs. Files are never saved. |
| **Job description input** | Paste-only text area with validation (30+ words). Two sample job descriptions in `sample_data/` are available for testing. |
| **Structured resume extraction** | OpenAI (JSON mode) extracts name, technical and soft skills, education, experience, projects and certifications. Every field is validated and normalised. |
| **Semantic job matching** | `all-MiniLM-L6-v2` embeddings with chunking for long documents, then cosine similarity, shown as a percentage. Shows the resume passages most similar to the job. |
| **Skill gap analysis** | A curated vocabulary of 100+ skills with aliases (e.g. `k8s → Kubernetes`) is merged with LLM-extracted skills, giving **Matching**, **Missing** and **Additional** skills plus a coverage %. |
| **AI recommendations** | Resume edits, skills to learn (with how), project-description tips, truthful keywords and ways to build experience. The prompt forbids suggesting fake experience. |
| **Interactive dashboard** | Dark navy Streamlit UI (Host Grotesk + JetBrains Mono, one blue accent): metric cards, a Plotly score breakdown, skill donut, per-category chart and a downloadable Markdown report. |
| **Demo mode** | No API key? Semantic matching and keyword skills still run for real. The profile and recommendations come from clearly labelled **rule-based** templates and are never passed off as LLM output. |

![Results dashboard](docs/screenshots/results.png)
![Skill gap analysis](docs/screenshots/skill-gap.png)

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| UI | Streamlit |
| LLM | OpenAI API (Chat Completions, JSON mode; default `gpt-4o-mini`) |
| Embeddings | Sentence Transformers — `all-MiniLM-L6-v2` (384-dim) |
| Similarity | Cosine similarity (NumPy) |
| PDF parsing | PyMuPDF |
| Data | Pandas |
| Charts | Plotly |
| Config | python-dotenv / Streamlit secrets |
| Tests | pytest |

## System architecture

```mermaid
flowchart LR
    U[User] -->|PDF + job text| UI[Streamlit UI<br/>app.py]
    UI --> P[pipeline.py<br/>run_analysis]
    P --> RP[resume_parser.py<br/>PyMuPDF]
    P --> SM[semantic_matcher.py<br/>MiniLM embeddings + cosine]
    P --> AI[ai_analyzer.py<br/>OpenAI JSON extraction]
    P --> SK[skill_analyzer.py<br/>keyword NLP + comparison]
    P --> RC[recommendations.py<br/>OpenAI / rule-based]
    AI -.->|HTTPS| OAI[(OpenAI API)]
    RC -.-> OAI
    SM --> HF[(all-MiniLM-L6-v2<br/>runs locally)]
    P -->|AnalysisResult| UI
    UI --> CH[charts.py<br/>Plotly]
```

### Project structure

```
resume-analyzer-job-matcher/
├── app.py                      # Streamlit UI only (inputs, layout, rendering)
├── requirements.txt
├── Dockerfile                  # optional: container hosting
├── .env.example                # copy to .env and add your key
├── .streamlit/
│   ├── config.toml             # dark navy theme, 5 MB upload limit
│   └── secrets.toml.example    # format for Streamlit Cloud secrets
├── modules/
│   ├── resume_parser.py        # PDF validation + text extraction + section splitting
│   ├── semantic_matcher.py     # embeddings, chunking, cosine similarity, scoring
│   ├── ai_analyzer.py          # OpenAI calls, JSON parsing, validation, injection defence
│   ├── skill_analyzer.py       # skill vocabulary, extraction, normalisation, comparison
│   ├── recommendations.py      # AI + rule-based recommendations
│   └── pipeline.py             # orchestrates the full workflow
├── utils/
│   ├── helpers.py              # config, text cleaning, validation
│   └── charts.py               # Plotly figures
├── assets/style.css            # custom component styling
├── sample_data/                # 2 sample job descriptions + fictional sample resume
├── docs/screenshots/
└── tests/                      # 66 pytest tests
```

## Application workflow

1. The user uploads a resume. PyMuPDF validates it and extracts the text in memory.
2. The user pastes a job description, which is validated (30+ words).
3. **Sentence Transformers** embed both texts. Long texts are chunked and the chunk embeddings averaged.
4. **Cosine similarity** gives the semantic similarity score.
5. **OpenAI** extracts structured resume and job data (JSON mode), which is validated and normalised.
6. Skills from keyword NLP and the LLM are merged and compared, giving matching, missing and additional skills.
7. **Overall match** = 50% semantic similarity + 50% skill coverage.
8. **OpenAI** writes personalised, honest recommendations grounded in the computed skill gap.
9. The Streamlit dashboard shows everything, with a downloadable report.

If an OpenAI call fails (bad key, quota, network), the pipeline **falls back to rule-based results with a visible warning**, so you still get a clearly labelled analysis instead of a crash.

## How semantic similarity works

**Embeddings.** A Sentence Transformer maps text to a vector of 384 numbers, trained so that texts with similar *meaning* get vectors pointing in similar *directions*. "Trained a logistic regression classifier" and "experience with supervised machine learning" share few words but land close together.

**Cosine similarity** measures the angle between two vectors:

$$\text{cosine}(A, B) = \frac{A \cdot B}{\lVert A \rVert \, \lVert B \rVert} = \frac{\sum_i A_i B_i}{\sqrt{\sum_i A_i^2}\,\sqrt{\sum_i B_i^2}}$$

- **1.0** means the same direction (very similar meaning)
- **0** means unrelated (perpendicular)
- **−1** means opposite

It ignores vector *length*, so a long resume isn't favoured just for having more words. ResumeIQ shows `max(0, cosine) × 100` as a percentage. The implementation is a few lines of NumPy in `semantic_matcher.cosine_similarity`.

**Chunking.** MiniLM only reads the first **256 tokens** of its input and silently ignores the rest. A full resume is longer than that, so ResumeIQ splits each document into overlapping ~150-word chunks, embeds every chunk, and averages them into one document vector. The per-chunk scores also show *which parts* of your resume best match the job.

**Results on the bundled samples:**

| Fictional ML-student resume vs… | Semantic similarity | Skill coverage |
|---|---|---|
| ML Engineer Intern job | **68%** (Good match) | 43% |
| Frontend Developer Intern job | **43%** (Partial match) | 27% |
| Unrelated pastry-chef posting | **4%** | — |

> ⚠️ **This is an estimated semantic similarity, not a hiring probability.** Two documents about the same field can score high even when the candidate lacks key requirements. That's why it's paired with explicit skill-gap analysis.

## Security and privacy

- **No permanent storage.** PDFs are parsed from memory (`fitz.open(stream=...)`) and results live only in the browser session.
- **No hardcoded keys.** Keys come from `.env` locally, Streamlit secrets in production, or a per-session sidebar field that is never stored. `.env` is git-ignored.
- **Prompt-injection defence.** Resume and job text are untrusted. They're wrapped in `<resume>` and `<job_description>` tags, the system prompt says to treat them as data only, copies of those tags inside the content are stripped so the text can't "break out", and only expected JSON fields are read back.
- **HTML escaping.** Every piece of resume, job and LLM text rendered in custom HTML goes through `html.escape`.
- **Cost guard.** When the app runs on the owner's key, each session is limited to `MAX_ANALYSES_PER_SESSION` AI analyses (default 10).

---

## Installation (local)

Requirements: **Python 3.10–3.12** and Git.

```bash
git clone https://github.com/<your-username>/resume-analyzer-job-matcher.git
cd resume-analyzer-job-matcher

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # installs CPU-only PyTorch (~200 MB)
```

## Environment setup

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=sk-...your key...
OPENAI_MODEL=gpt-4o-mini
```

Get a key at <https://platform.openai.com/api-keys>. No key? The app runs in **demo mode** automatically, or you can paste a key into the sidebar for one session.

## Run the application

```bash
streamlit run app.py
```

Open <http://localhost:8501>. The first analysis downloads the embedding model (~90 MB, one time only).

To try it quickly, turn on **Use the sample resume instead**, paste the text of `sample_data/sample_job_description.txt` into the job box, and click **Analyze resume**.

## Run the tests

```bash
pytest -q
```

The 66 tests cover:
- PDF extraction (valid, empty, fake, corrupted, password-protected, blank and oversized files)
- cosine similarity maths
- chunking
- real-model ranking of the two sample jobs
- skill extraction edge cases ("JavaScript" isn't "Java", "the rest of" isn't "REST")
- skill comparison
- JSON parsing and malformed-output handling
- mapping of each OpenAI error type to a friendly message
- the full pipeline in demo, AI and AI-failure-fallback modes

LLM tests use a fake client, so they need no key and make no network calls.

---

## Deploy to production (free): Streamlit Community Cloud

1. Push this repo to GitHub (see below).
2. Go to <https://share.streamlit.io>, sign in with GitHub, and click **Create app**, then **Deploy a public app from GitHub**.
3. Choose your repo, branch `main`, main file `app.py`. Under **Advanced settings**, pick Python **3.12**.
4. In **Secrets**, paste:
   ```toml
   OPENAI_API_KEY = "sk-...your key..."
   OPENAI_MODEL = "gpt-4o-mini"
   MAX_ANALYSES_PER_SESSION = "10"
   ```
   Or leave the secrets empty to deploy a free **demo-mode** app where visitors can paste their own key.
5. Click **Deploy**. The first build takes a few minutes (PyTorch). You get a URL like `https://resumeiq.streamlit.app`.

Every `git push` to `main` redeploys automatically.

> 💡 **Cost safety:** if you put your own key in secrets for a public app, set a monthly **usage limit** at platform.openai.com → Settings → Limits. `gpt-4o-mini` costs well under $0.01 per analysis.

### Alternative: any Docker host (Hugging Face Spaces, Railway, Fly.io)

```bash
docker build -t resumeiq .
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-... resumeiq
```

The container honours `$PORT`. Allow at least 1 GB of RAM (PyTorch + model), so 512 MB free tiers are too small.

---

## Future enhancements

- OCR (e.g. Tesseract) for scanned PDFs
- Section-level matching (each job requirement scored against the best resume passage)
- Required-vs-preferred weighting in skill coverage
- Compare one resume against several jobs at once
- Export recommendations as an edited DOCX
- Cache LLM results by content hash to cut API costs
- Swap in a larger embedding model (e.g. `all-mpnet-base-v2`) and compare accuracy on a labelled set
- Support DOCX uploads

## License

MIT — free to use and adapt.
