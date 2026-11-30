"""
Semantic matching: how similar in *meaning* is the resume to the job description?

How it works (the whole algorithm, kept deliberately transparent):

1. A Sentence Transformer (all-MiniLM-L6-v2) turns text into a 384-number vector
   (an "embedding"). Texts with similar meaning get vectors pointing in similar
   directions — even when they use different words ("ML" vs "machine learning").
2. MiniLM only reads the first 256 tokens of its input, so long documents are
   split into overlapping chunks of ~150 words. Each chunk is embedded, and the
   chunk vectors are averaged into one document vector.
3. Cosine similarity compares the two document vectors:
       cos(A, B) = (A · B) / (|A| × |B|)
   It's the cosine of the angle between them: 1 = same direction, 0 = unrelated.
4. We report max(0, cos) × 100 as a percentage.

IMPORTANT: this is an *estimated semantic similarity*, not a hiring probability.
Two documents about the same field score high even if the candidate lacks key
requirements — that's why we pair it with explicit skill-gap analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_WORDS = 150      # ~200 tokens: safely under MiniLM's 256-token limit
CHUNK_OVERLAP = 30     # overlap so sentences cut at a boundary aren't lost


@lru_cache(maxsize=1)
def load_model():
    """
    Load the Sentence Transformer once and reuse it (it's ~90 MB).

    lru_cache means later calls return the same object instantly. The import is
    inside the function so the rest of the app starts fast.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------
def cosine_similarity(vec_a, vec_b) -> float:
    """
    Cosine similarity between two vectors, written out explicitly with NumPy.

    Returns a float in [-1, 1]. Returns 0.0 if either vector is all zeros
    (the angle is undefined, so we treat it as "no similarity").
    """
    a = np.asarray(vec_a, dtype=float)
    b = np.asarray(vec_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Vectors must have the same shape, got {a.shape} and {b.shape}")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def similarity_to_percentage(similarity: float) -> float:
    """Map cosine similarity to a 0–100 score (negative similarity -> 0)."""
    return round(float(np.clip(similarity, 0.0, 1.0)) * 100, 1)


def interpret_score(percentage: float) -> tuple[str, str]:
    """
    Turn a percentage into a human-readable label.

    The bands are heuristics calibrated on MiniLM's typical range for
    resume/job pairs (unrelated documents usually land around 10–30%).
    """
    if percentage >= 70:
        return "Strong match", "Your resume's content closely aligns with this role."
    if percentage >= 55:
        return "Good match", "Your resume covers much of what this role is about."
    if percentage >= 40:
        return "Partial match", "Some overlap — tailoring your resume could help a lot."
    return "Low match", "Your resume focuses on different areas than this role."


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def chunk_text(text: str, max_words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping word windows so no part exceeds the model limit."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    chunks = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def embed_chunks(chunks: list[str], model=None) -> np.ndarray:
    """Embed a list of chunks. Returns an array of shape (n_chunks, 384)."""
    model = model or load_model()
    return np.asarray(model.encode(chunks, normalize_embeddings=True))


def document_embedding(chunk_embeddings: np.ndarray) -> np.ndarray:
    """Average chunk embeddings into one unit-length document vector."""
    mean = chunk_embeddings.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@dataclass
class MatchResult:
    cosine_similarity: float              # raw value in [-1, 1]
    percentage: float                     # 0–100, for display
    label: str                            # e.g. "Good match"
    explanation: str
    # Resume passages most similar to the job description — shows *why* it matched.
    top_passages: list[tuple[str, float]] = field(default_factory=list)


def compute_semantic_match(resume_text: str, job_text: str, model=None, top_k: int = 3) -> MatchResult:
    """Embed both documents and compare them with cosine similarity."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty.")
    if not job_text or not job_text.strip():
        raise ValueError("Job description is empty.")

    model = model or load_model()

    resume_chunks = chunk_text(resume_text)
    resume_chunk_vecs = embed_chunks(resume_chunks, model)
    job_vec = document_embedding(embed_chunks(chunk_text(job_text), model))
    resume_vec = document_embedding(resume_chunk_vecs)

    similarity = cosine_similarity(resume_vec, job_vec)
    percentage = similarity_to_percentage(similarity)
    label, explanation = interpret_score(percentage)

    # Explainability: score every resume chunk against the job description.
    passage_scores = [
        (chunk, similarity_to_percentage(cosine_similarity(vec, job_vec)))
        for chunk, vec in zip(resume_chunks, resume_chunk_vecs)
    ]
    passage_scores.sort(key=lambda item: item[1], reverse=True)

    return MatchResult(
        cosine_similarity=round(similarity, 4),
        percentage=percentage,
        label=label,
        explanation=explanation,
        top_passages=passage_scores[:top_k],
    )


def combine_scores(semantic_pct: float, skill_coverage_pct: float, semantic_weight: float = 0.5) -> float:
    """
    Overall match = weighted average of semantic similarity and skill coverage.

    A simple, explainable blend: semantics captures overall topical fit; skill
    coverage captures concrete requirements. Default weight is 50/50.
    """
    if not 0 <= semantic_weight <= 1:
        raise ValueError("semantic_weight must be between 0 and 1")
    score = semantic_weight * semantic_pct + (1 - semantic_weight) * skill_coverage_pct
    return round(score, 1)
