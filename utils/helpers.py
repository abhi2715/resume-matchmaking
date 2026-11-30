"""
Small, reusable helper functions shared across the app.

Nothing in here knows about resumes or AI — these are generic utilities
(text cleaning, config loading, file loading) so the main modules stay focused.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a local .env file (if present) into os.environ.
# On a hosting platform the variables are set in its dashboard instead.
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"

DEFAULT_MODEL = "gpt-4o-mini"
PLACEHOLDER_KEY = "your_openai_api_key_here"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def get_config_value(name: str, default: str | None = None) -> str | None:
    """
    Read a config value from (1) environment variables / .env, then
    (2) Streamlit secrets (used by Streamlit Community Cloud).

    Streamlit is imported lazily so this module also works in plain tests.
    """
    value = os.getenv(name)
    if value:
        return value.strip()
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        # No secrets.toml file, or not running inside Streamlit — that's fine.
        pass
    return default


def get_api_key() -> str | None:
    """Return the configured OpenAI API key, or None if it's missing/placeholder."""
    key = get_config_value("OPENAI_API_KEY")
    if not key or key == PLACEHOLDER_KEY:
        return None
    return key


def get_model_name() -> str:
    """Return the OpenAI model to use (configurable via OPENAI_MODEL)."""
    return get_config_value("OPENAI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL


def is_valid_api_key_format(key: str | None) -> bool:
    """
    Cheap offline sanity check of an OpenAI key's *shape*.

    This does NOT prove the key works — only an API call can do that — but it
    catches obvious mistakes (empty, placeholder, pasted with spaces) early.
    """
    if not key or key == PLACEHOLDER_KEY:
        return False
    key = key.strip()
    return key.startswith("sk-") and len(key) >= 20 and " " not in key


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Normalise whitespace in extracted text.

    PDFs often produce odd spacing, non-breaking spaces and many blank lines.
    We keep single newlines (useful structure) but collapse everything else.
    """
    if not text:
        return ""
    text = text.replace(" ", " ").replace("\t", " ")
    text = re.sub(r"[ ]{2,}", " ", text)           # many spaces -> one
    text = re.sub(r" *\n *", "\n", text)            # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)          # many blank lines -> one
    return text.strip()


def word_count(text: str) -> int:
    """Number of whitespace-separated words in text."""
    return len(text.split()) if text else 0


def truncate_text(text: str, max_chars: int) -> str:
    """Cut text to max_chars (used to keep LLM prompts within a sane size)."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


# ---------------------------------------------------------------------------
# File utilities
# ---------------------------------------------------------------------------
def load_text_file(path: str | Path) -> str:
    """Read a UTF-8 text file and return its contents ('' if it doesn't exist)."""
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def load_sample_job_descriptions() -> dict[str, str]:
    """Return {display name: text} for the bundled sample job descriptions."""
    samples = {
        "ML Engineer Intern (NovaMind)": SAMPLE_DATA_DIR / "sample_job_description.txt",
        "Frontend Developer Intern (Brightline)": SAMPLE_DATA_DIR / "sample_job_description_2.txt",
    }
    return {name: load_text_file(path) for name, path in samples.items()}


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
MIN_JOB_WORDS = 30
MAX_JOB_CHARS = 15_000


def validate_job_description(text: str | None) -> str | None:
    """Return an error message if the job description is unusable, else None."""
    if not text or not text.strip():
        return "Please paste a job description."
    words = word_count(text)
    if words < MIN_JOB_WORDS:
        return f"The job description is too short ({words} words). Paste the full posting — at least {MIN_JOB_WORDS} words."
    if len(text) > MAX_JOB_CHARS:
        return f"The job description is too long ({len(text):,} characters). Please keep it under {MAX_JOB_CHARS:,}."
    return None
