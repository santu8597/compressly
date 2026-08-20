"""Tests for token budget allocation (Stage 11)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment, SegmentScore, TokenBudget, CompressionConfig
from compressly.budgeting.allocator import allocate


def _seg(idx: int, tokens: int, para_idx: int = 0, sent_idx: int = 0) -> TextSegment:
    return TextSegment(
        id=f"seg-{idx:04d}",
        text=" ".join(["word"] * tokens),
        paragraph_index=para_idx,
        sentence_index=sent_idx,
        global_index=idx,
        start_char=0,
        end_char=tokens * 5,
        token_count=tokens,
    )


def _score(seg: TextSegment, score: float) -> SegmentScore:
    return SegmentScore(
        segment_id=seg.id,
        importance_score=score,
        relevance_score=0.0,
        structural_score=0.0,
        redundancy_penalty=0.0,
        final_score=score,
    )


def _budget(available: int) -> TokenBudget:
    return TokenBudget(target_tokens=available, hard_limit=available, reserved_tokens=0)


def _cfg(**kwargs) -> CompressionConfig:
    return CompressionConfig(token_budget=100, **kwargs)


class TestAllocate:
    def test_empty_segments_returns_empty(self):
        result = allocate([], [], _budget(100), _cfg())
        assert result == []

    def test_zero_budget_returns_empty(self):
        segs = [_seg(0, 10)]
        scores = [_score(segs[0], 0.9)]
        result = allocate(segs, scores, _budget(0), _cfg())
        assert result == []

    def test_budget_invariant_holds(self):
        segs = [_seg(i, 20) for i in range(10)]
        scores = [_score(s, 0.9 - i * 0.05) for i, s in enumerate(segs)]
        budget = _budget(50)
        selected = allocate(segs, scores, budget, _cfg())
        total_tokens = sum(segs[int(sid[-4:])].token_count for sid in selected)
        assert total_tokens <= budget.available_tokens

    def test_all_fit_within_budget(self):
        segs = [_seg(i, 5) for i in range(4)]
        scores = [_score(s, 0.8) for s in segs]
        # Budget is 100, total tokens = 20, all should be selected
        selected = allocate(segs, scores, _budget(100), _cfg())
        assert set(selected) == {s.id for s in segs}

    def test_high_score_segment_preferred(self):
        segs = [_seg(0, 10), _seg(1, 10), _seg(2, 10)]
        scores = [
            _score(segs[0], 0.9),
            _score(segs[1], 0.1),
            _score(segs[2], 0.8),
        ]
        budget = _budget(15)  # Only room for ~1-2 segments
        selected = allocate(segs, scores, budget, _cfg())
        # High-score segments (0 and/or 2) should be preferred over 1
        assert "seg-0001" not in selected or "seg-0000" in selected or "seg-0002" in selected

    def test_preserve_order_true(self):
        segs = [_seg(i, 10) for i in range(5)]
        scores = [_score(s, 0.5) for s in segs]
        cfg = _cfg(preserve_order=True)
        selected = allocate(segs, scores, _budget(50), cfg)
        # IDs should be in ascending global_index order
        indices = [int(sid[-4:]) for sid in selected]
        assert indices == sorted(indices)

    def test_anchor_reservation_includes_first_sentences(self):
        # Two paragraphs; with preserve_paragraph_breaks=True,
        # the first sentence of each paragraph should be pre-selected.
        segs = [
            _seg(0, 5, para_idx=0, sent_idx=0),   # anchor para 0
            _seg(1, 5, para_idx=0, sent_idx=1),
            _seg(2, 5, para_idx=1, sent_idx=0),   # anchor para 1
            _seg(3, 5, para_idx=1, sent_idx=1),
        ]
        # Give anchors a LOWER final score so without anchor logic they'd be skipped
        scores = [
            _score(segs[0], 0.1),
            _score(segs[1], 0.9),
            _score(segs[2], 0.1),
            _score(segs[3], 0.9),
        ]
        cfg = CompressionConfig(token_budget=100, preserve_paragraph_breaks=True)
        budget = _budget(30)  # Room for 6 segments; all should fit
        selected = allocate(segs, scores, budget, cfg)
        # Both anchor segments should be in the selection
        assert "seg-0000" in selected
        assert "seg-0002" in selected

    def test_no_anchor_when_preserve_breaks_false(self):
        # Without preserve_paragraph_breaks, no anchors are reserved
        segs = [
            _seg(0, 5, para_idx=0, sent_idx=0),
            _seg(1, 5, para_idx=1, sent_idx=0),
        ]
        scores = [_score(segs[0], 0.0), _score(segs[1], 0.9)]
        cfg = CompressionConfig(token_budget=100, preserve_paragraph_breaks=False)
        selected = allocate(segs, scores, _budget(5), cfg)
        # Only high-score segment should be picked (no anchor forces seg-0000)
        assert "seg-0001" in selected

    def test_selected_ids_are_strings(self):
        segs = [_seg(0, 5)]
        scores = [_score(segs[0], 0.5)]
        selected = allocate(segs, scores, _budget(10), _cfg())
        for sid in selected:
            assert isinstance(sid, str)
