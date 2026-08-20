"""Tests for chunk generation (Stage 4)."""

from __future__ import annotations

import pytest
from compressly.core.models import TextSegment
from compressly.segmentation.chunker import build_chunks


def _make_segment(
    idx: int,
    tokens: int,
    para_idx: int = 0,
    sent_idx: int = 0,
) -> TextSegment:
    return TextSegment(
        id=f"seg-{idx:04d}",
        text=" ".join(["word"] * tokens),
        paragraph_index=para_idx,
        sentence_index=sent_idx,
        global_index=idx,
        start_char=idx * 10,
        end_char=idx * 10 + tokens,
        token_count=tokens,
    )


class TestBuildChunks:
    def test_empty_segments_returns_empty(self):
        assert build_chunks([]) == []

    def test_single_segment_single_chunk(self):
        seg = _make_segment(0, 10)
        chunks = build_chunks([seg], chunk_target_tokens=100)
        assert len(chunks) == 1
        assert chunks[0].segment_ids == ["seg-0000"]

    def test_two_segments_under_target_in_one_chunk(self):
        segs = [_make_segment(0, 5), _make_segment(1, 5)]
        chunks = build_chunks(segs, chunk_target_tokens=20)
        assert len(chunks) == 1
        assert chunks[0].token_count == 10

    def test_exceeds_target_splits_into_two_chunks(self):
        segs = [_make_segment(0, 10), _make_segment(1, 10)]
        chunks = build_chunks(segs, chunk_target_tokens=10)
        # First segment fills the budget; second goes to new chunk
        assert len(chunks) == 2

    def test_paragraph_boundary_forces_new_chunk(self):
        segs = [
            _make_segment(0, 5, para_idx=0),
            _make_segment(1, 5, para_idx=1),
        ]
        chunks = build_chunks(segs, chunk_target_tokens=100, respect_paragraphs=True)
        assert len(chunks) == 2

    def test_no_paragraph_respect_merges_across_para(self):
        segs = [
            _make_segment(0, 5, para_idx=0),
            _make_segment(1, 5, para_idx=1),
        ]
        chunks = build_chunks(segs, chunk_target_tokens=100, respect_paragraphs=False)
        assert len(chunks) == 1

    def test_chunk_ids_unique(self):
        segs = [_make_segment(i, 5) for i in range(6)]
        chunks = build_chunks(segs, chunk_target_tokens=10)
        ids = [c.id for c in chunks]
        assert len(set(ids)) == len(ids)

    def test_chunk_text_concatenated(self):
        segs = [
            TextSegment(
                id="seg-0000",
                text="Hello",
                paragraph_index=0,
                sentence_index=0,
                global_index=0,
                start_char=0,
                end_char=5,
                token_count=1,
            ),
            TextSegment(
                id="seg-0001",
                text="World",
                paragraph_index=0,
                sentence_index=1,
                global_index=1,
                start_char=6,
                end_char=11,
                token_count=1,
            ),
        ]
        chunks = build_chunks(segs, chunk_target_tokens=10)
        assert "Hello" in chunks[0].text
        assert "World" in chunks[0].text

    def test_oversized_single_segment_is_its_own_chunk(self):
        # A segment larger than chunk_target should still be included
        seg = _make_segment(0, 500)
        chunks = build_chunks([seg], chunk_target_tokens=10)
        assert len(chunks) == 1
        assert chunks[0].token_count == 500

    def test_start_end_index_correct(self):
        segs = [_make_segment(i, 5) for i in range(4)]
        chunks = build_chunks(segs, chunk_target_tokens=15)
        for chunk in chunks:
            assert chunk.start_index <= chunk.end_index

    def test_all_segments_covered(self):
        segs = [_make_segment(i, 5) for i in range(10)]
        chunks = build_chunks(segs, chunk_target_tokens=15)
        covered_ids = {sid for c in chunks for sid in c.segment_ids}
        all_ids = {s.id for s in segs}
        assert covered_ids == all_ids
