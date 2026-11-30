"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pymupdf as fitz
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `import modules...` works when running pytest


@pytest.fixture
def sample_resume_bytes() -> bytes:
    return (ROOT / "sample_data" / "sample_resume.pdf").read_bytes()


@pytest.fixture
def sample_jobs() -> dict:
    from utils.helpers import load_sample_job_descriptions

    return load_sample_job_descriptions()


@pytest.fixture
def make_pdf():
    """Factory: build an in-memory PDF with the given text (or blank pages)."""

    def _make(text: str = "", pages: int = 1, password: str | None = None) -> bytes:
        doc = fitz.open()
        for _ in range(pages):
            page = doc.new_page()
            if text:
                page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=10)
        kwargs = {}
        if password:
            kwargs = {"encryption": fitz.PDF_ENCRYPT_AES_256, "owner_pw": password, "user_pw": password}
        data = doc.tobytes(**kwargs)
        doc.close()
        return data

    return _make
