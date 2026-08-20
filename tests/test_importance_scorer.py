"""Tests for importance scoring (Stage 8)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment
from compressly.scoring.importance import score_importance, _positional_score, _salience_score


def _seg(idx: int, text: str, total: int = 10, para_idx: int = 0) -> TextSegment:
    return TextSegment(
        id=f"seg-{idx:04d}",
        text=text,
        paragraph_index=para_idx,
        sentence_index=idx,
        global_index=idx,
        start_char=0,
        end_char=len(text),
        token_count=len(text.split()),
    )


class TestPositionalScore:
    def test_first_segment_high(self):
        score = _positional_score(0, 10)
        assert score > 0.7

    def test_last_segment_high(self):
        score = _positional_score(9, 10)
        assert score > 0.7

    def test_middle_segment_lower(self):
        mid = _positional_score(5, 10)
        first = _positional_score(0, 10)
        assert mid < first

    def test_single_segment(self):
        assert _positional_score(0, 1) == pytest.approx(1.0)

    def test_score_has_floor(self):
        # Middle of a large document should not drop to zero
        score = _positional_score(50, 100)
        assert score >= 0.10


class TestSalienceScore:
    def test_numeric_data_boosts_score(self):
        score_with_num = _salience_score("Revenue grew by 42% this quarter.")
        score_no_num = _salience_score("The company did well this period.")
        assert score_with_num > score_no_num

    def test_capitalized_words_boost_score(self):
        score_caps = _salience_score("The CEO of Google announced new features.")
        score_no_caps = _salience_score("The person made an announcement today.")
        assert score_caps > score_no_caps

    def test_score_bounded_zero_to_one(self):
        texts = [
            "Revenue grew 500% year-over-year at Apple Inc.",
            "The cat sat on the mat.",
            "42 million units were shipped to North America.",
            "",
        ]
        for text in texts:
            s = _salience_score(text)
            assert 0.0 <= s <= 1.0, f"Score out of bounds for: {text!r}"

    def test_empty_text(self):
        assert _salience_score("") == pytest.approx(0.0)


class TestScoreImportance:
    def test_empty_segments_returns_empty(self):
        assert score_importance([]) == {}

    def test_all_segments_have_scores(self):
        segs = [_seg(i, f"Sentence number {i}.") for i in range(5)]
        scores = score_importance(segs)
        assert set(scores.keys()) == {s.id for s in segs}

    def test_scores_bounded(self):
        segs = [_seg(i, f"Sentence {i} with some words.") for i in range(10)]
        scores = score_importance(segs)
        for v in scores.values():
            assert 0.0 <= v <= 1.0

    def test_first_segment_score_higher_than_middle(self):
        # Create enough segments that middle is clearly lower
        n = 11
        segs = [_seg(i, "The company reported strong quarterly results.") for i in range(n)]
        scores = score_importance(segs)
        first_score = scores["seg-0000"]
        mid_score = scores[f"seg-{n // 2:04d}"]
        assert first_score > mid_score

    def test_last_segment_score_higher_than_middle(self):
        n = 11
        segs = [_seg(i, "The company reported strong quarterly results.") for i in range(n)]
        scores = score_importance(segs)
        last_score = scores[f"seg-{n - 1:04d}"]
        mid_score = scores[f"seg-{n // 2:04d}"]
        assert last_score > mid_score

    def test_numeric_content_increases_score(self):
        segs_num = [
            TextSegment(
                id="seg-0005",
                text="Revenue increased by 37% to $4.2 billion.",
                paragraph_index=0,
                sentence_index=5,
                global_index=5,
                start_char=0,
                end_char=40,
                token_count=8,
            )
        ]
        segs_plain = [
            TextSegment(
                id="seg-0005",
                text="Revenue increased significantly this period.",
                paragraph_index=0,
                sentence_index=5,
                global_index=5,
                start_char=0,
                end_char=44,
                token_count=6,
            )
        ]
        # For a fair comparison use single-segment lists (position is same)
        s_num = score_importance(segs_num)["seg-0005"]
        s_plain = score_importance(segs_plain)["seg-0005"]
        assert s_num > s_plain
