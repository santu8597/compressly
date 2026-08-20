"""Tests for BM25 relevance scoring (Stage 9)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment
from compressly.scoring.relevance import score_relevance, BM25Scorer, _tokenize


def _seg(idx: int, text: str) -> TextSegment:
    return TextSegment(
        id=f"seg-{idx:04d}",
        text=text,
        paragraph_index=0,
        sentence_index=idx,
        global_index=idx,
        start_char=0,
        end_char=len(text),
        token_count=len(text.split()),
    )


class TestTokenize:
    def test_basic(self):
        tokens = _tokenize("Hello world")
        assert "hello" in tokens or "world" in tokens

    def test_stop_words_filtered(self):
        tokens = _tokenize("the cat sat on the mat")
        assert "the" not in tokens
        assert "on" not in tokens

    def test_punctuation_stripped(self):
        tokens = _tokenize("hello, world!")
        assert any("hello" == t for t in tokens)

    def test_empty_string(self):
        assert _tokenize("") == []


class TestBM25Scorer:
    def test_perfect_match(self):
        bm25 = BM25Scorer()
        doc = ["machine", "learning", "classification"]
        bm25.fit([doc])
        score = bm25.score(["machine", "learning"], doc)
        assert score >= 0.0

    def test_no_match_returns_zero(self):
        bm25 = BM25Scorer()
        doc = ["apple", "banana", "cherry"]
        bm25.fit([doc])
        score = bm25.score(["quantum", "physics"], doc)
        assert score == pytest.approx(0.0)

    def test_empty_corpus(self):
        bm25 = BM25Scorer()
        bm25.fit([])
        score = bm25.score(["hello"], ["hello"])
        assert score == pytest.approx(0.0)


class TestScoreRelevance:
    def test_no_query_all_zeros(self):
        segs = [_seg(i, f"Sentence {i}") for i in range(3)]
        scores = score_relevance(segs, query=None)
        assert all(v == 0.0 for v in scores.values())

    def test_empty_query_all_zeros(self):
        segs = [_seg(0, "Hello world")]
        scores = score_relevance(segs, query="")
        assert scores["seg-0000"] == pytest.approx(0.0)

    def test_empty_segments_returns_empty(self):
        scores = score_relevance([], query="test")
        assert scores == {}

    def test_query_relevant_segment_scores_higher(self):
        segs = [
            _seg(0, "Machine learning algorithms classify images accurately."),
            _seg(1, "The weather was nice yesterday afternoon."),
            _seg(2, "Deep learning models achieve state-of-the-art performance."),
        ]
        scores = score_relevance(segs, query="machine learning classification")
        # Segments 0 and 2 are relevant; segment 1 is not
        assert scores["seg-0000"] > scores["seg-0001"]
        assert scores["seg-0002"] > scores["seg-0001"]

    def test_scores_normalised_to_zero_one(self):
        segs = [_seg(i, f"Sentence about machine learning topic {i}.") for i in range(5)]
        scores = score_relevance(segs, query="machine learning")
        for v in scores.values():
            assert 0.0 <= v <= 1.0

    def test_highest_relevance_is_one(self):
        segs = [
            _seg(0, "Machine learning classification neural network deep."),
            _seg(1, "The sky is blue and clouds float."),
        ]
        scores = score_relevance(segs, query="machine learning neural network")
        max_score = max(scores.values())
        assert max_score == pytest.approx(1.0)

    def test_all_segments_have_entries(self):
        segs = [_seg(i, f"Text {i}") for i in range(5)]
        scores = score_relevance(segs, query="some query")
        assert set(scores.keys()) == {s.id for s in segs}

    def test_custom_bm25_parameters(self):
        segs = [_seg(0, "test document content here")]
        # Should not raise with custom k1/b
        scores = score_relevance(segs, query="test", k1=1.2, b=0.5)
        assert "seg-0000" in scores
