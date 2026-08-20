"""Tests for structural scoring (Stage 9b)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment
from compressly.scoring.structural import score_structural


def _seg(idx: int, text: str, para_idx: int, sent_idx: int) -> TextSegment:
    return TextSegment(
        id=f"seg-{idx:04d}",
        text=text,
        paragraph_index=para_idx,
        sentence_index=sent_idx,
        global_index=idx,
        start_char=0,
        end_char=len(text),
        token_count=len(text.split()),
    )


class TestScoreStructural:
    def test_empty_returns_empty(self):
        assert score_structural([]) == {}

    def test_all_segments_have_scores(self):
        segs = [
            _seg(0, "First sentence.", 0, 0),
            _seg(1, "Second sentence.", 0, 1),
            _seg(2, "Third sentence.", 0, 2),
        ]
        scores = score_structural(segs)
        assert set(scores.keys()) == {s.id for s in segs}

    def test_scores_bounded(self):
        segs = [
            _seg(i, f"Sentence {i}.", i // 3, i % 3) for i in range(9)
        ]
        scores = score_structural(segs)
        for v in scores.values():
            assert 0.0 <= v <= 1.0

    def test_first_sentence_of_first_para_highest(self):
        segs = [
            _seg(0, "First sentence of first para.", 0, 0),
            _seg(1, "Second sentence of first para.", 0, 1),
            _seg(2, "Third sentence of first para.", 0, 2),
        ]
        scores = score_structural(segs)
        assert scores["seg-0000"] >= scores["seg-0001"]
        assert scores["seg-0000"] >= scores["seg-0002"]

    def test_first_sentence_of_later_para_higher_than_middle(self):
        segs = [
            _seg(0, "Para 0 sentence 0.", 0, 0),
            _seg(1, "Para 0 sentence 1.", 0, 1),
            _seg(2, "Para 1 sentence 0.", 1, 0),  # first of para 1
            _seg(3, "Para 1 sentence 1.", 1, 1),  # middle of para 1
            _seg(4, "Para 1 sentence 2.", 1, 2),  # last of para 1
        ]
        scores = score_structural(segs)
        # First sentence of para 1 should score >= middle sentence
        assert scores["seg-0002"] >= scores["seg-0003"]

    def test_single_sentence_paragraph_high_score(self):
        segs = [
            _seg(0, "Para 0 sentence 0.", 0, 0),
            _seg(1, "Para 0 sentence 1.", 0, 1),
            _seg(2, "This is a single-sentence paragraph.", 1, 0),
        ]
        scores = score_structural(segs)
        # Single-sentence para should score higher than middle sentence
        assert scores["seg-0002"] >= scores["seg-0001"]

    def test_last_sentence_higher_than_middle(self):
        segs = [
            _seg(0, "First.", 0, 0),
            _seg(1, "Middle.", 0, 1),
            _seg(2, "Middle2.", 0, 2),
            _seg(3, "Last.", 0, 3),
        ]
        scores = score_structural(segs)
        assert scores["seg-0003"] >= scores["seg-0001"]

    def test_first_sentence_of_first_para_scores_one(self):
        segs = [_seg(0, "The opening sentence.", 0, 0)]
        scores = score_structural(segs)
        assert scores["seg-0000"] == pytest.approx(1.0)
