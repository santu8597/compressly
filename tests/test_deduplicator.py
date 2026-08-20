"""Tests for the redundancy deduplicator (Stage 7)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment
from compressly.redundancy.deduplicator import Deduplicator, _jaccard, _word_ngrams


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


class TestJaccard:
    def test_identical_sets(self):
        a = frozenset(["a", "b", "c"])
        assert _jaccard(a, a) == pytest.approx(1.0)

    def test_disjoint_sets(self):
        a = frozenset(["a", "b"])
        b = frozenset(["c", "d"])
        assert _jaccard(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        a = frozenset(["a", "b", "c"])
        b = frozenset(["b", "c", "d"])
        # Intersection: {b, c} = 2; Union: {a, b, c, d} = 4
        assert _jaccard(a, b) == pytest.approx(0.5)

    def test_both_empty(self):
        assert _jaccard(frozenset(), frozenset()) == pytest.approx(1.0)

    def test_one_empty(self):
        assert _jaccard(frozenset(["a"]), frozenset()) == pytest.approx(0.0)


class TestWordNgrams:
    def test_single_word_returns_itself(self):
        result = _word_ngrams("hello", 3)
        assert "hello" in result

    def test_bigrams(self):
        result = _word_ngrams("the quick brown fox", 2)
        assert "the quick" in result
        assert "quick brown" in result

    def test_empty_string(self):
        result = _word_ngrams("", 3)
        assert result == frozenset()


class TestDeduplicator:
    def test_first_segment_has_zero_penalty(self):
        d = Deduplicator()
        segs = [_seg(0, "The quick brown fox jumps over the lazy dog")]
        penalties = d.compute_penalties(segs)
        assert penalties["seg-0000"] == pytest.approx(0.0)

    def test_identical_segment_has_max_penalty(self):
        d = Deduplicator()
        text = "The quick brown fox jumps over the lazy dog repeatedly"
        segs = [_seg(0, text), _seg(1, text)]
        penalties = d.compute_penalties(segs)
        # Second segment is identical — penalty should be 1.0
        assert penalties["seg-0001"] == pytest.approx(1.0)

    def test_unique_segments_have_low_penalty(self):
        d = Deduplicator()
        segs = [
            _seg(0, "The cat sat on the mat."),
            _seg(1, "Machine learning algorithms process data efficiently."),
            _seg(2, "Quantum physics explores subatomic particles deeply."),
        ]
        penalties = d.compute_penalties(segs)
        # Each segment is semantically very different — penalties should be low
        assert penalties["seg-0001"] < 0.5
        assert penalties["seg-0002"] < 0.5

    def test_near_duplicate_has_high_penalty(self):
        d = Deduplicator()
        s1 = "The results show a significant improvement in performance."
        s2 = "The results demonstrate a significant improvement in performance."
        segs = [_seg(0, s1), _seg(1, s2)]
        penalties = d.compute_penalties(segs)
        # Very similar — penalty should be notably above 0
        assert penalties["seg-0001"] > 0.3

    def test_penalty_bounded_zero_to_one(self):
        d = Deduplicator()
        segs = [_seg(i, f"Sentence number {i} is here.") for i in range(10)]
        penalties = d.compute_penalties(segs)
        for v in penalties.values():
            assert 0.0 <= v <= 1.0

    def test_all_segments_have_penalty_entry(self):
        d = Deduplicator()
        segs = [_seg(i, f"Unique content {i} about topic.") for i in range(5)]
        penalties = d.compute_penalties(segs)
        assert set(penalties.keys()) == {s.id for s in segs}

    def test_reset_clears_seen_shingles(self):
        d = Deduplicator()
        text = "The cat sat on the mat repeatedly."
        segs = [_seg(0, text), _seg(1, text)]
        d.compute_penalties(segs)
        # Reset and try first segment of fresh run — should be 0
        segs2 = [_seg(0, text)]
        penalties2 = d.compute_penalties(segs2)
        assert penalties2["seg-0000"] == pytest.approx(0.0)
