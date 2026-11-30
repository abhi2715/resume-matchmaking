"""
Resume parsing: validate an uploaded PDF and extract its text with PyMuPDF.

Privacy: everything happens in memory. The uploaded bytes are opened with
`fitz.open(stream=...)`, so the resume is never written to disk.
"""

from __future__ import annotations

import pymupdf as fitz  # PyMuPDF (imported under its classic name "fitz")

from utils.helpers import clean_text, word_count

MAX_FILE_SIZE_MB = 5
MAX_PAGES = 10            # resumes are short; this guards against huge documents
MIN_WORDS = 30            # fewer words than this is almost certainly not a resume
PDF_MAGIC_BYTES = b"%PDF"


class ResumeParsingError(Exception):
    """Raised when a resume can't be read. The message is safe to show users."""


def validate_pdf_upload(file_name: str | None, file_bytes: bytes | None) -> None:
    """
    Check the upload *before* parsing it. Raises ResumeParsingError if invalid.

    We check the extension AND the file's first bytes ("magic number"),
    because a file can be renamed to .pdf without actually being a PDF.
    """
    if not file_bytes:
        raise ResumeParsingError("No file was uploaded, or the file is empty.")

    if not file_name or not file_name.lower().endswith(".pdf"):
        raise ResumeParsingError("Please upload a PDF file (.pdf).")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ResumeParsingError(
            f"File is {size_mb:.1f} MB. The maximum size is {MAX_FILE_SIZE_MB} MB."
        )

    if not file_bytes.lstrip()[:4] == PDF_MAGIC_BYTES:
        raise ResumeParsingError(
            "This file has a .pdf name but isn't a valid PDF. Try re-exporting it as PDF."
        )


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract and clean text from PDF bytes.

    Returns the cleaned text, or raises ResumeParsingError with a helpful message
    for corrupted, password-protected, image-only (scanned) or empty PDFs.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several error types for bad files
        raise ResumeParsingError(
            "We couldn't open this PDF. It may be corrupted — try re-exporting it."
        ) from exc

    try:
        if doc.needs_pass:
            raise ResumeParsingError(
                "This PDF is password-protected. Please upload an unlocked copy."
            )
        if doc.page_count == 0:
            raise ResumeParsingError("This PDF has no pages.")
        if doc.page_count > MAX_PAGES:
            raise ResumeParsingError(
                f"This PDF has {doc.page_count} pages. Resumes should be at most {MAX_PAGES}."
            )

        # get_text("text") returns plain text in natural reading order.
        pages = [page.get_text("text") for page in doc]
    finally:
        doc.close()

    text = clean_text("\n".join(pages))

    if word_count(text) < MIN_WORDS:
        raise ResumeParsingError(
            "We found little or no text in this PDF. If it's a scanned image, "
            "export your resume from Word/Google Docs as a text-based PDF instead."
        )
    return text


def parse_resume(file_name: str | None, file_bytes: bytes | None) -> str:
    """Convenience wrapper: validate the upload, then extract its text."""
    validate_pdf_upload(file_name, file_bytes)
    return extract_text_from_pdf(file_bytes)


# ---------------------------------------------------------------------------
# Heuristic section splitting (used in demo mode, when no LLM is available)
# ---------------------------------------------------------------------------
SECTION_HEADINGS = {
    "summary": {"summary", "profile", "objective", "about me", "professional summary"},
    "education": {"education", "academic background", "education and training"},
    "experience": {"experience", "work experience", "professional experience", "employment", "employment history", "internships"},
    "projects": {"projects", "personal projects", "academic projects", "selected projects"},
    "skills": {"skills", "technical skills", "core skills", "skills and tools"},
    "soft_skills": {"soft skills"},
    "certifications": {"certifications", "certificates", "licenses and certifications", "courses"},
}
_HEADING_LOOKUP = {alias: section for section, aliases in SECTION_HEADINGS.items() for alias in aliases}


def split_into_sections(text: str) -> dict[str, list[str]]:
    """
    Split resume text into sections by spotting heading lines like "EDUCATION".

    Returns {section_name: [lines]}. Lines before the first heading go to
    "header" (usually name + contact details). Simple, but works for most
    conventionally formatted resumes.
    """
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        key = line.lower().rstrip(":").strip()
        if len(line) <= 40 and key in _HEADING_LOOKUP:
            current = _HEADING_LOOKUP[key]
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return sections
