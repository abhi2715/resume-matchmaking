import pytest

from modules.resume_parser import (
    ResumeParsingError,
    extract_text_from_pdf,
    parse_resume,
    split_into_sections,
    validate_pdf_upload,
)

LONG_TEXT = "Experienced Python developer skilled in machine learning and data analysis. " * 10


def test_extracts_text_from_sample_resume(sample_resume_bytes):
    text = parse_resume("resume.pdf", sample_resume_bytes)
    assert "JORDAN LEE" in text
    assert "scikit-learn" in text
    assert len(text.split()) > 100


def test_extracts_text_from_generated_pdf(make_pdf):
    text = extract_text_from_pdf(make_pdf(LONG_TEXT))
    assert "machine learning" in text


def test_empty_upload_rejected():
    with pytest.raises(ResumeParsingError, match="empty"):
        validate_pdf_upload("resume.pdf", b"")


def test_non_pdf_extension_rejected(sample_resume_bytes):
    with pytest.raises(ResumeParsingError, match="PDF"):
        validate_pdf_upload("resume.docx", sample_resume_bytes)


def test_fake_pdf_rejected():
    with pytest.raises(ResumeParsingError, match="isn't a valid PDF"):
        parse_resume("resume.pdf", b"This is just text pretending to be a PDF")


def test_oversized_file_rejected():
    big = b"%PDF" + b"0" * (6 * 1024 * 1024)
    with pytest.raises(ResumeParsingError, match="maximum size"):
        validate_pdf_upload("resume.pdf", big)


def test_corrupted_pdf_rejected():
    with pytest.raises(ResumeParsingError, match="couldn't open"):
        extract_text_from_pdf(b"%PDF-1.7 garbage that is not a real pdf structure")


def test_blank_pdf_rejected(make_pdf):
    """A PDF with no text (e.g. a scanned image) should give a helpful error."""
    with pytest.raises(ResumeParsingError, match="little or no text"):
        extract_text_from_pdf(make_pdf(""))


def test_password_protected_pdf_rejected(make_pdf):
    with pytest.raises(ResumeParsingError, match="password"):
        extract_text_from_pdf(make_pdf(LONG_TEXT, password="secret"))


def test_too_many_pages_rejected(make_pdf):
    with pytest.raises(ResumeParsingError, match="pages"):
        extract_text_from_pdf(make_pdf(LONG_TEXT, pages=12))


def test_split_into_sections():
    text = "Jane Doe\njane@example.com\nEDUCATION\nBSc CS\nProjects:\n- Chatbot\nSKILLS\nPython"
    sections = split_into_sections(text)
    assert sections["header"] == ["Jane Doe", "jane@example.com"]
    assert sections["education"] == ["BSc CS"]
    assert sections["projects"] == ["- Chatbot"]
    assert sections["skills"] == ["Python"]
