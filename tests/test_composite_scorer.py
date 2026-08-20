"""Tests for composite scoring (Stage 10)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment, CompressionConfig
from compressly.scoring.scorer import compute_composite_scores


def _seg(idx: int, text: str = "Sample sentence text here.") -> TextSegment:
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


def _scores(
    segs,
    imp=None,
    rel=None,
    struct=None,
    dup=None,
    has_query=True,
    cfg=None,
):
    cfg = cfg or CompressionConfig(token_budget=100)
    n = len(segs)
    imp = imp or {s.id: 0.5 for s in segs}
    rel = rel or {s.id: 0.5 for s in segs}
    struct = struct or {s.id: 0.5 for s in segs}
    dup = dup or {s.id: 0.0 for s in segs}
    return compute_composite_scores(
        segs,
        importance_scores=imp,
        relevance_scores=rel,
        structural_scores=struct,
        redundancy_penalties=dup,
        config=cfg,
        has_query=has_query,
    )


class TestCompositeScorer:
    def test_returns_one_score_per_segment(self):
        segs = [_seg(i) for i in range(5)]
        result = _scores(segs)
        assert len(result) == 5

    def test_segment_ids_match(self):
        segs = [_seg(i) for i in range(3)]
        result = _scores(segs)
        returned_ids = {sc.segment_id for sc in result}
        expected_ids = {s.id for s in segs}
        assert returned_ids == expected_ids

    def test_final_scores_bounded(self):
        segs = [_seg(i) for i in range(5)]
        result = _scores(segs)
        for sc in result:
            assert 0.0 <= sc.final_score <= 1.0

    def test_high_redundancy_lowers_score(self):
        segs = [_seg(0), _seg(1)]
        # Seg 0: no redundancy. Seg 1: full redundancy.
        dup = {"seg-0000": 0.0, "seg-0001": 1.0}
        result = _scores(segs, dup=dup)
        score_map = {sc.segment_id: sc.final_score for sc in result}
        assert score_map["seg-0000"] > score_map["seg-0001"]

    def test_no_query_redistributes_relevance_weight(self):
        segs = [_seg(0)]
        # With no query, relevance_score=0 but the weight should shift
        cfg = CompressionConfig(token_budget=100)
        result = compute_composite_scores(
            segs,
            importance_scores={"seg-0000": 1.0},
            relevance_scores={"seg-0000": 0.0},
            structural_scores={"seg-0000": 1.0},
            redundancy_penalties={"seg-0000": 0.0},
            config=cfg,
            has_query=False,
        )
        # Even without query, a segment with importance=1 and structural=1
        # should score high
        assert result[0].final_score > 0.5

    def test_with_query_relevance_counts(self):
        segs = [_seg(0), _seg(1)]
        cfg = CompressionConfig(token_budget=100)
        # Seg 0: high relevance. Seg 1: low relevance.
        result = compute_composite_scores(
            segs,
            importance_scores={"seg-0000": 0.5, "seg-0001": 0.5},
            relevance_scores={"seg-0000": 1.0, "seg-0001": 0.0},
            structural_scores={"seg-0000": 0.5, "seg-0001": 0.5},
            redundancy_penalties={"seg-0000": 0.0, "seg-0001": 0.0},
            config=cfg,
            has_query=True,
        )
        score_map = {sc.segment_id: sc.final_score for sc in result}
        assert score_map["seg-0000"] > score_map["seg-0001"]

    def test_sub_scores_stored_correctly(self):
        segs = [_seg(0)]
        result = compute_composite_scores(
            segs,
            importance_scores={"seg-0000": 0.3},
            relevance_scores={"seg-0000": 0.7},
            structural_scores={"seg-0000": 0.4},
            redundancy_penalties={"seg-0000": 0.1},
            config=CompressionConfig(token_budget=100),
            has_query=True,
        )
        sc = result[0]
        assert sc.importance_score == pytest.approx(0.3)
        assert sc.relevance_score == pytest.approx(0.7)
        assert sc.structural_score == pytest.approx(0.4)
        assert sc.redundancy_penalty == pytest.approx(0.1)

    def test_custom_weights(self):
        segs = [_seg(0), _seg(1)]
        cfg = CompressionConfig(
            token_budget=100,
            weights={
                "importance": 1.0,
                "relevance": 0.0,
                "structural": 0.0,
                "redundancy": 0.0,
            },
        )
        result = compute_composite_scores(
            segs,
            importance_scores={"seg-0000": 0.9, "seg-0001": 0.1},
            relevance_scores={"seg-0000": 0.0, "seg-0001": 0.0},
            structural_scores={"seg-0000": 0.0, "seg-0001": 0.0},
            redundancy_penalties={"seg-0000": 0.0, "seg-0001": 0.0},
            config=cfg,
            has_query=False,
        )
        score_map = {sc.segment_id: sc.final_score for sc in result}
        assert score_map["seg-0000"] > score_map["seg-0001"]

    def test_empty_segments_returns_empty(self):
        result = compute_composite_scores(
            [],
            importance_scores={},
            relevance_scores={},
            structural_scores={},
            redundancy_penalties={},
            config=CompressionConfig(token_budget=100),
            has_query=False,
        )
        assert result == []
