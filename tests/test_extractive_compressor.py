"""Tests for extractive reconstruction (Stage 12)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment, CompressionConfig
from compressly.compression.extractive import reconstruct


def _seg(idx: int, text: str, para_idx: int = 0, sent_idx: int = 0) -> TextSegment:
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


def _cfg(**kwargs) -> CompressionConfig:
    return CompressionConfig(token_budget=512, **kwargs)


class TestReconstruct:
    def test_empty_selected_ids_returns_empty_string(self):
        segs = [_seg(0, "Hello world.")]
        assert reconstruct(segs, [], _cfg()) == ""

    def test_single_segment_returned_as_is(self):
        segs = [_seg(0, "Hello world.")]
        result = reconstruct(segs, ["seg-0000"], _cfg())
        assert result == "Hello world."

    def test_two_same_para_joined_with_space(self):
        segs = [
            _seg(0, "First sentence.", 0, 0),
            _seg(1, "Second sentence.", 0, 1),
        ]
        result = reconstruct(segs, ["seg-0000", "seg-0001"], _cfg())
        assert result == "First sentence. Second sentence."

    def test_different_paras_joined_with_double_newline(self):
        segs = [
            _seg(0, "Para one.", 0, 0),
            _seg(1, "Para two.", 1, 0),
        ]
        result = reconstruct(segs, ["seg-0000", "seg-0001"], _cfg())
        assert "\n\n" in result

    def test_preserve_order_true(self):
        segs = [
            _seg(0, "First.", 0, 0),
            _seg(1, "Second.", 0, 1),
            _seg(2, "Third.", 0, 2),
        ]
        # Select in reverse — should still come out in source order
        result = reconstruct(segs, ["seg-0002", "seg-0000", "seg-0001"], _cfg())
        assert result.index("First") < result.index("Second") < result.index("Third")

    def test_source_text_not_rewritten(self):
        original = "The quick brown fox jumps over the lazy dog."
        segs = [_seg(0, original)]
        result = reconstruct(segs, ["seg-0000"], _cfg())
        assert result == original

    def test_no_paragraph_breaks_joins_with_space(self):
        segs = [
            _seg(0, "Para one.", 0, 0),
            _seg(1, "Para two.", 1, 0),
        ]
        cfg = _cfg(preserve_paragraph_breaks=False)
        result = reconstruct(segs, ["seg-0000", "seg-0001"], cfg)
        assert "\n\n" not in result
        assert "Para one." in result
        assert "Para two." in result

    def test_selected_subset_only(self):
        segs = [
            _seg(0, "Sentence A.", 0, 0),
            _seg(1, "Sentence B.", 0, 1),
            _seg(2, "Sentence C.", 0, 2),
        ]
        result = reconstruct(segs, ["seg-0000", "seg-0002"], _cfg())
        assert "Sentence A." in result
        assert "Sentence B." not in result
        assert "Sentence C." in result

    def test_three_paras_two_newline_separators(self):
        segs = [
            _seg(0, "A.", 0, 0),
            _seg(1, "B.", 1, 0),
            _seg(2, "C.", 2, 0),
        ]
        result = reconstruct(segs, ["seg-0000", "seg-0001", "seg-0002"], _cfg())
        assert result.count("\n\n") == 2

    def test_unknown_ids_are_skipped_gracefully(self):
        segs = [_seg(0, "Hello.")]
        result = reconstruct(segs, ["seg-0000", "seg-9999"], _cfg())
        assert result == "Hello."
