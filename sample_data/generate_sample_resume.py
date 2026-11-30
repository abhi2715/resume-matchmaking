"""
Generate sample_data/sample_resume.pdf — a FICTIONAL resume used for demos and tests.

Run:  python sample_data/generate_sample_resume.py
"""

from pathlib import Path

import pymupdf as fitz  # PyMuPDF (imported under its classic name "fitz")

RESUME_TEXT = """JORDAN LEE
Computer Science Student | jordan.lee@example.com | github.com/example-jordan

SUMMARY
Third-year Computer Science student interested in machine learning and backend
development. Enjoys turning messy data into useful products.

EDUCATION
B.Sc. Computer Science, Riverside State University (Expected 2027) - GPA 3.7/4.0
Relevant coursework: Data Structures, Algorithms, Machine Learning, Databases, Statistics

TECHNICAL SKILLS
Languages: Python, Java, SQL, JavaScript
Libraries: Pandas, NumPy, scikit-learn, Matplotlib, Flask
Tools: Git, GitHub, Jupyter, Linux, VS Code

EXPERIENCE
Data Analyst Intern - GreenLeaf Retail (Jun 2025 - Aug 2025)
- Cleaned and analysed 2M+ sales records with Pandas and SQL to find seasonal trends.
- Built a scikit-learn regression model to forecast weekly demand (12% lower error than baseline).
- Presented weekly findings to the operations team and automated a reporting dashboard.

Teaching Assistant - Riverside State University (Jan 2025 - May 2025)
- Ran weekly lab sessions for 40 students in Introduction to Python.

PROJECTS
Movie Review Sentiment Classifier
- Trained a logistic regression and TF-IDF pipeline on 50k movie reviews (88% accuracy).
- Served predictions through a Flask REST API.

Campus Event Finder
- Web app built with Flask, SQLite and JavaScript that lets students search campus events.
- Worked in a team of 4 using Git feature branches and code reviews.

CERTIFICATIONS
Machine Learning Specialization (online course certificate)

SOFT SKILLS
Communication, teamwork, problem solving, time management
"""


def build_pdf(output_path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 in points
    rect = fitz.Rect(50, 50, 545, 800)
    page.insert_textbox(rect, RESUME_TEXT, fontsize=9.5, fontname="helv")
    doc.save(output_path)
    doc.close()


if __name__ == "__main__":
    out = Path(__file__).parent / "sample_resume.pdf"
    build_pdf(out)
    print(f"Wrote {out}")
