import numpy as np
import pytest

from modules.semantic_matcher import (
    chunk_text,
    combine_scores,
    compute_semantic_match,
    cosine_similarity,
    interpret_score,
    similarity_to_percentage,
)


# --- Pure maths -------------------------------------------------------------
def test_identical_vectors_have_similarity_one():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_scaled_vectors_have_similarity_one():
    """Cosine ignores length — only direction matters."""
    assert cosine_similarity([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)


def test_orthogonal_vectors_have_similarity_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors_have_similarity_minus_one():
    assert cosine_similarity([1, 1], [-1, -1]) == pytest.approx(-1.0)


def test_zero_vector_returns_zero():
    assert cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])


def test_matches_known_value():
    # (1*2 + 2*1) / (sqrt(5) * sqrt(5)) = 4/5
    assert cosine_similarity([1, 2], [2, 1]) == pytest.approx(0.8)


@pytest.mark.parametrize("sim, expected", [(0.678, 67.8), (1.2, 100.0), (-0.3, 0.0), (0.0, 0.0)])
def test_similarity_to_percentage(sim, expected):
    assert similarity_to_percentage(sim) == expected


def test_interpret_score_bands():
    assert interpret_score(80)[0] == "Strong match"
    assert interpret_score(60)[0] == "Good match"
    assert interpret_score(45)[0] == "Partial match"
    assert interpret_score(10)[0] == "Low match"


def test_combine_scores():
    assert combine_scores(80, 40) == 60.0
    assert combine_scores(80, 40, semantic_weight=1.0) == 80.0
    with pytest.raises(ValueError):
        combine_scores(50, 50, semantic_weight=1.5)


# --- Chunking ---------------------------------------------------------------
def test_short_text_is_one_chunk():
    assert chunk_text("a b c", max_words=10, overlap=2) == ["a b c"]


def test_long_text_is_chunked_with_overlap():
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_text(" ".join(words), max_words=10, overlap=2)
    assert all(len(c.split()) <= 10 for c in chunks)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]   # overlap preserved
    assert chunks[-1].split()[-1] == "w24"                   # nothing lost at the end


def test_empty_text_has_no_chunks():
    assert chunk_text("   ") == []


# --- End-to-end with a fake model (fast, deterministic) ----------------------
class FakeModel:
    """Bag-of-words 'embedding' over a tiny vocabulary — enough to test the plumbing."""

    VOCAB = ["python", "machine", "learning", "react", "css", "bread"]

    def encode(self, chunks, normalize_embeddings=True):
        vecs = np.array([[c.lower().count(w) for w in self.VOCAB] for c in chunks], dtype=float) + 1e-9
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def test_compute_semantic_match_with_fake_model():
    result = compute_semantic_match("python machine learning", "machine learning with python", model=FakeModel())
    assert result.percentage == pytest.approx(100.0, abs=0.1)
    assert result.label == "Strong match"
    assert result.top_passages


def test_compute_semantic_match_rejects_empty_input():
    with pytest.raises(ValueError):
        compute_semantic_match("", "job", model=FakeModel())
    with pytest.raises(ValueError):
        compute_semantic_match("resume", "  ", model=FakeModel())


# --- Real model (downloads ~90 MB the first time) -----------------------------
def test_real_model_ranks_related_job_higher(sample_resume_bytes, sample_jobs):
    from modules.resume_parser import parse_resume

    resume = parse_resume("r.pdf", sample_resume_bytes)
    ml_job, frontend_job = sample_jobs.values()
    ml = compute_semantic_match(resume, ml_job)
    fe = compute_semantic_match(resume, frontend_job)
    unrelated = compute_semantic_match(resume, "Pastry chef wanted to bake croissants and bread in a French bakery. " * 3)

    assert ml.percentage > fe.percentage > unrelated.percentage
    assert -1.0 <= ml.cosine_similarity <= 1.0
