import pytest

from app import skills
from app.matcher import match
from app.tfidf import TfidfModel, cosine_similarity, tokenize


def test_tokenize_keeps_compound_tokens():
    toks = tokenize("Node.js and C++ with the team")
    assert "node.js" in toks
    assert "c++" in toks
    assert "the" not in toks  # stopword removed


def test_cosine_identical_documents():
    model = TfidfModel(["python developer", "python developer"])
    a = model.transform("python developer")
    b = model.transform("python developer")
    assert cosine_similarity(a, b) == pytest.approx(1.0)


def test_cosine_disjoint_documents():
    model = TfidfModel(["python backend", "graphic design painting"])
    a = model.transform("python backend")
    b = model.transform("graphic design painting")
    assert cosine_similarity(a, b) == 0.0


def test_skill_extraction_word_boundaries():
    found = skills.extract_skills("Built services in Java and JavaScript on AWS")
    assert "java" in found
    assert "javascript" in found
    assert "aws" in found


def test_skill_extraction_avoids_substring_false_positive():
    # "go" must not be detected inside "google"
    assert "go" not in skills.extract_skills("I use google products daily")


def test_match_reports_gaps():
    resume = "Senior engineer with Python, FastAPI and PostgreSQL experience."
    jd = "Looking for Python, Go and Kubernetes skills building microservices."
    result = match(resume, jd)

    assert "python" in result.matched_skills
    assert "go" in result.missing_skills
    assert "kubernetes" in result.missing_skills
    assert "fastapi" in result.extra_skills
    assert 0 <= result.score <= 100
    assert result.suggestions


def test_match_requires_both_inputs():
    with pytest.raises(ValueError):
        match("", "some job")
