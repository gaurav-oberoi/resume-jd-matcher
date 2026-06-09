"""A small TF-IDF vectoriser and cosine similarity, implemented from scratch.

Keeping this dependency-free means the whole service installs and runs without
downloading any model, which is the main promise of the project.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.]*")

# Words common enough that they carry no signal when matching a resume to a job
# description. Kept deliberately short rather than pulling in a full NLP package.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "our", "that", "the", "to", "we",
    "with", "will", "you", "your", "this", "their", "they", "them", "but", "not",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-word characters, and drop stopwords.

    Keeps characters like ``+``, ``#`` and ``.`` mid-token so "c++", "c#" and
    "node.js" survive as single tokens.
    """
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class TfidfModel:
    """Fits IDF weights over a corpus and turns documents into sparse vectors."""

    def __init__(self, documents: list[str]):
        tokenised = [tokenize(d) for d in documents]
        self.vocabulary = sorted({tok for doc in tokenised for tok in doc})
        self._idf = self._compute_idf(tokenised)

    def _compute_idf(self, tokenised: list[list[str]]) -> dict[str, float]:
        n_docs = len(tokenised)
        doc_freq: Counter[str] = Counter()
        for doc in tokenised:
            for tok in set(doc):
                doc_freq[tok] += 1
        # Smoothed idf, the same shape scikit-learn uses, so values stay sane
        # for a two-document corpus.
        return {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }

    def transform(self, text: str) -> dict[str, float]:
        """Return an L2-normalised {term: weight} vector for one document."""
        counts = Counter(tokenize(text))
        if not counts:
            return {}
        vec = {
            term: freq * self._idf.get(term, 0.0)
            for term, freq in counts.items()
            if self._idf.get(term, 0.0) > 0.0
        }
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm == 0:
            return {}
        return {term: w / norm for term, w in vec.items()}


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """Dot product of two already-normalised sparse vectors."""
    if not a or not b:
        return 0.0
    # Iterate the smaller vector for a touch less work.
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(term, 0.0) for term, weight in a.items())
