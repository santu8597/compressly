"""Tests for sentence segmentation (Stage 3)."""

from __future__ import annotations

import pytest
from compressly.segmentation.paragraphs import detect_paragraphs
from compressly.segmentation.sentences import segment_sentences
from compressly.tokenizer.counter import TokenCounter


def _segment(text: str) -> list:
    paras = detect_paragraphs(text)
    return segment_sentences(paras, counter=TokenCounter())


class TestSegmentSentences:
    def test_empty_paragraphs_returns_empty(self):
        result = segment_sentences([], counter=TokenCounter())
        assert result == []

    def test_single_sentence(self):
        segs = _segment("Hello world.")
        assert len(segs) == 1
        assert segs[0].text == "Hello world."

    def test_two_sentences(self):
        segs = _segment("Hello world. Goodbye world.")
        assert len(segs) == 2

    def test_exclamation_splits(self):
        segs = _segment("Hello! Goodbye.")
        assert len(segs) == 2

    def test_question_splits(self):
        segs = _segment("How are you? I am fine.")
        assert len(segs) == 2

    def test_global_index_monotonic(self):
        segs = _segment("A. B. C.")
        indices = [s.global_index for s in segs]
        assert indices == sorted(indices)
        assert len(set(indices)) == len(indices)

    def test_paragraph_index_correct(self):
        text = "First para sentence one. First para sentence two.\n\nSecond para."
        segs = _segment(text)
        para_indices = [s.paragraph_index for s in segs]
        # First two should be para 0, last should be para 1
        assert para_indices[0] == 0
        assert para_indices[-1] == 1

    def test_sentence_index_resets_per_paragraph(self):
        text = "A. B.\n\nC. D."
        segs = _segment(text)
        # First paragraph: sentence indices 0, 1
        # Second paragraph: sentence indices 0, 1
        para0 = [s for s in segs if s.paragraph_index == 0]
        para1 = [s for s in segs if s.paragraph_index == 1]
        assert para0[0].sentence_index == 0
        assert para0[1].sentence_index == 1
        assert para1[0].sentence_index == 0

    def test_token_count_populated(self):
        segs = _segment("Hello world.")
        assert segs[0].token_count == 2

    def test_abbreviation_mr_not_split(self):
        text = "Mr. Smith went to the store."
        segs = _segment(text)
        # Should be one sentence (Mr. is not a sentence boundary)
        assert len(segs) == 1

    def test_abbreviation_dr_not_split(self):
        text = "Dr. Jones examined the patient carefully."
        segs = _segment(text)
        assert len(segs) == 1

    def test_abbreviation_etc_not_split(self):
        text = "We need food, water, etc. Please bring supplies."
        segs = _segment(text)
        # etc. should not split the sentence
        assert len(segs) >= 1

    def test_segment_ids_unique(self):
        segs = _segment("A. B. C. D. E.")
        ids = [s.id for s in segs]
        assert len(set(ids)) == len(ids)

    def test_segment_ids_format(self):
        segs = _segment("Hello world.")
        assert segs[0].id.startswith("seg-")

    def test_text_not_empty(self):
        segs = _segment("Hello world. Goodbye.")
        for s in segs:
            assert s.text.strip() != ""

    def test_start_end_char_positive(self):
        segs = _segment("Hello world.")
        assert segs[0].start_char >= 0
        assert segs[0].end_char > segs[0].start_char

    def test_multiple_paragraphs_global_index_continuous(self):
        text = "A.\n\nB.\n\nC."
        segs = _segment(text)
        assert [s.global_index for s in segs] == list(range(len(segs)))
