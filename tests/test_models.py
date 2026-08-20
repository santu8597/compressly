"""Tests for all core data models."""

from __future__ import annotations

import pytest
from compressly.core.models import (
    TextDocument,
    TextSegment,
    TextChunk,
    SegmentScore,
    TokenBudget,
    CompressionConfig,
    CompressionResult,
)


class TestTextDocument:
    def test_basic_construction(self):
        doc = TextDocument(
            id="doc-001",
            original_text="Hello world.",
            normalized_text="Hello world.",
            query=None,
        )
        assert doc.id == "doc-001"
        assert doc.query is None
        assert doc.metadata == {}

    def test_with_query(self):
        doc = TextDocument(
            id="doc-002",
            original_text="A",
            normalized_text="A",
            query="what is A?",
        )
        assert doc.query == "what is A?"

    def test_to_dict(self):
        doc = TextDocument(
            id="d",
            original_text="x",
            normalized_text="x",
            query=None,
            metadata={"source": "test"},
        )
        d = doc.to_dict()
        assert d["id"] == "d"
        assert d["metadata"] == {"source": "test"}
        assert isinstance(d, dict)

    def test_metadata_default_is_empty_dict(self):
        doc = TextDocument(id="x", original_text="", normalized_text="", query=None)
        assert doc.metadata == {}


class TestTextSegment:
    def test_basic_construction(self):
        seg = TextSegment(
            id="seg-0001",
            text="Hello world.",
            paragraph_index=0,
            sentence_index=0,
            global_index=0,
            start_char=0,
            end_char=12,
            token_count=2,
        )
        assert seg.id == "seg-0001"
        assert seg.token_count == 2
        assert seg.metadata == {}

    def test_to_dict_contains_all_fields(self):
        seg = TextSegment(
            id="s",
            text="t",
            paragraph_index=1,
            sentence_index=2,
            global_index=3,
            start_char=10,
            end_char=11,
            token_count=1,
        )
        d = seg.to_dict()
        expected_keys = {
            "id", "text", "paragraph_index", "sentence_index",
            "global_index", "start_char", "end_char", "token_count", "metadata",
        }
        assert expected_keys == set(d.keys())


class TestTextChunk:
    def test_basic_construction(self):
        chunk = TextChunk(
            id="chunk-0000",
            segment_ids=["seg-0000", "seg-0001"],
            text="Hello world. Goodbye.",
            token_count=4,
            start_index=0,
            end_index=1,
        )
        assert chunk.id == "chunk-0000"
        assert len(chunk.segment_ids) == 2

    def test_to_dict(self):
        chunk = TextChunk(
            id="c",
            segment_ids=["a"],
            text="test",
            token_count=1,
            start_index=0,
            end_index=0,
        )
        d = chunk.to_dict()
        assert d["segment_ids"] == ["a"]


class TestSegmentScore:
    def test_defaults_are_zero(self):
        sc = SegmentScore(segment_id="seg-0000")
        assert sc.importance_score == 0.0
        assert sc.relevance_score == 0.0
        assert sc.structural_score == 0.0
        assert sc.redundancy_penalty == 0.0
        assert sc.final_score == 0.0

    def test_to_dict(self):
        sc = SegmentScore(
            segment_id="s",
            importance_score=0.5,
            relevance_score=0.3,
            structural_score=0.8,
            redundancy_penalty=0.1,
            final_score=0.7,
        )
        d = sc.to_dict()
        assert d["final_score"] == pytest.approx(0.7)


class TestTokenBudget:
    def test_available_tokens(self):
        b = TokenBudget(target_tokens=100, hard_limit=100, reserved_tokens=20)
        assert b.available_tokens == 80

    def test_no_reserved(self):
        b = TokenBudget(target_tokens=200, hard_limit=200)
        assert b.available_tokens == 200

    def test_to_dict(self):
        b = TokenBudget(target_tokens=50, hard_limit=50, reserved_tokens=5)
        d = b.to_dict()
        assert d["available_tokens"] == 45
        assert "reserved_tokens" in d


class TestCompressionConfig:
    def test_defaults(self):
        cfg = CompressionConfig(token_budget=100)
        assert cfg.min_segment_tokens == 5
        assert cfg.max_segment_tokens == 256
        assert cfg.preserve_order is True
        assert "importance" in cfg.weights

    def test_default_weights_sum_to_one(self):
        cfg = CompressionConfig(token_budget=100)
        total = sum(cfg.weights.values())
        assert total == pytest.approx(1.0)

    def test_invalid_budget_raises(self):
        with pytest.raises(ValueError):
            CompressionConfig(token_budget=0)

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            CompressionConfig(token_budget=100, dedup_similarity_threshold=0.0)

    def test_to_dict(self):
        cfg = CompressionConfig(token_budget=512)
        d = cfg.to_dict()
        assert d["token_budget"] == 512


class TestCompressionResult:
    def test_construction(self):
        r = CompressionResult(
            original_text="Hello world. This is a test.",
            compressed_text="Hello world.",
            original_tokens=6,
            compressed_tokens=2,
            tokens_saved=4,
            compression_ratio=0.33,
            segments_total=2,
            segments_selected=1,
            selected_segment_ids=["seg-0000"],
        )
        assert r.compression_ratio == pytest.approx(0.33)
        assert r.debug == {}

    def test_to_dict(self):
        r = CompressionResult(
            original_text="a",
            compressed_text="a",
            original_tokens=1,
            compressed_tokens=1,
            tokens_saved=0,
            compression_ratio=1.0,
            segments_total=1,
            segments_selected=1,
            selected_segment_ids=["seg-0000"],
        )
        d = r.to_dict()
        assert isinstance(d, dict)
        assert d["compression_ratio"] == pytest.approx(1.0)
