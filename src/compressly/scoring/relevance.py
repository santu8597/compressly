"""
Stage 9 — Relevance Scoring (BM25-style).

Scores each segment's relevance to an optional user query using a
BM25-inspired term-frequency / inverse-document-frequency scheme.

When no query is provided every segment receives ``relevance_score = 0.0``
and the composite scorer redistributes the relevance weight.

BM25 parameters
---------------
- ``k1`` (default 1.5): controls term-frequency saturation.
- ``b``  (default 0.75): controls length normalisation.

Output
------
``relevance_score ∈ [0.0, 1.0]``  (normalised across the segment set)
"""

from __future__ import annotations

import math
import re
from collections import Counter

from compressly.core.models import TextSegment

# Common English stop words to exclude from query term matching
_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall", "can",
    "not", "no", "nor", "so", "yet", "both", "either", "neither",
    "this", "that", "these", "those", "it", "its", "as", "up", "if",
})


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    return [
        w.lower().strip(".,!?;:\"'()-")
        for w in re.findall(r"[a-zA-Z0-9']+", text)
        if w.lower().strip(".,!?;:\"'()-") not in _STOP_WORDS
    ]


class BM25Scorer:
    """
    Corpus-aware BM25 scorer.

    Parameters
    ----------
    k1:
        Term-frequency saturation parameter (default 1.5).
    b:
        Length normalisation parameter (default 0.75).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def fit(self, corpus: list[list[str]]) -> None:
        """
        Pre-compute IDF values over *corpus*.

        Parameters
        ----------
        corpus:
            List of tokenised documents (each document is a ``list[str]``).
        """
        N = len(corpus)
        if N == 0:
            self._idf: dict[str, float] = {}
            self._avg_dl = 0.0
            return

        # Document frequency per term
        df: Counter[str] = Counter()
        for doc in corpus:
            df.update(set(doc))

        self._avg_dl = sum(len(d) for d in corpus) / N
        self._idf = {}
        for term, freq in df.items():
            # BM25 IDF with smoothing to avoid log(0)
            self._idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)

    def score(self, query_terms: list[str], doc: list[str]) -> float:
        """
        Compute the raw BM25 score for a single (query, document) pair.

        Parameters
        ----------
        query_terms:
            Tokenised query terms.
        doc:
            Tokenised document tokens.

        Returns
        -------
        float
            Non-negative BM25 score (un-normalised).
        """
        avg_dl = getattr(self, "_avg_dl", 1.0)
        dl = len(doc)
        tf_map: Counter[str] = Counter(doc)

        raw = 0.0
        for term in set(query_terms):
            tf = tf_map.get(term, 0)
            idf = getattr(self, "_idf", {}).get(term, 0.0)
            if tf == 0 or idf == 0:
                continue
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * dl / max(avg_dl, 1))
            raw += idf * (numerator / denominator)

        return max(raw, 0.0)


def score_relevance(
    segments: list[TextSegment],
    query: str | None,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    """
    Compute BM25 relevance scores for all *segments* against *query*.

    Parameters
    ----------
    segments:
        All ``TextSegment`` objects in source order.
    query:
        User query string. When ``None`` or empty all scores are ``0.0``.
    k1, b:
        BM25 parameters.

    Returns
    -------
    dict[str, float]
        Maps ``segment_id → relevance_score ∈ [0.0, 1.0]``.
        All zeros when no query is provided.
    """
    if not segments:
        return {}

    if not query or not query.strip():
        return {seg.id: 0.0 for seg in segments}

    query_terms = _tokenize(query)
    if not query_terms:
        return {seg.id: 0.0 for seg in segments}

    # Build tokenised corpus
    corpus = [_tokenize(seg.text) for seg in segments]

    # Fit BM25
    bm25 = BM25Scorer(k1=k1, b=b)
    bm25.fit(corpus)

    # Compute raw scores
    raw_scores: list[float] = [
        bm25.score(query_terms, doc) for doc in corpus
    ]

    # Normalise to [0, 1]
    max_score = max(raw_scores) if raw_scores else 0.0
    if max_score == 0.0:
        return {seg.id: 0.0 for seg in segments}

    return {
        seg.id: raw / max_score
        for seg, raw in zip(segments, raw_scores)
    }
