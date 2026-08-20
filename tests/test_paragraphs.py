"""Tests for paragraph boundary detection (Stage 2)."""

from __future__ import annotations

import pytest
from compressly.segmentation.paragraphs import detect_paragraphs, Paragraph


class TestDetectParagraphs:
    def test_empty_string_returns_empty(self):
        assert detect_paragraphs("") == []

    def test_single_paragraph(self):
        result = detect_paragraphs("Hello world.")
        assert len(result) == 1
        assert result[0].text == "Hello world."
        assert result[0].index == 0

    def test_two_paragraphs(self):
        result = detect_paragraphs("First paragraph.\n\nSecond paragraph.")
        assert len(result) == 2
        assert result[0].text == "First paragraph."
        assert result[1].text == "Second paragraph."

    def test_three_paragraphs(self):
        text = "Para A.\n\nPara B.\n\nPara C."
        result = detect_paragraphs(text)
        assert len(result) == 3
        assert result[2].text == "Para C."

    def test_indices_are_sequential(self):
        text = "A.\n\nB.\n\nC."
        result = detect_paragraphs(text)
        for i, para in enumerate(result):
            assert para.index == i

    def test_start_char_of_first_paragraph(self):
        text = "Hello world."
        result = detect_paragraphs(text)
        assert result[0].start_char == 0

    def test_end_char_of_first_paragraph(self):
        text = "Hello world."
        result = detect_paragraphs(text)
        assert result[0].end_char == len("Hello world.")

    def test_second_paragraph_offsets(self):
        text = "First.\n\nSecond."
        result = detect_paragraphs(text)
        # "Second." starts after "First.\n\n" = 8 characters
        assert result[1].start_char == text.index("Second.")
        assert result[1].end_char == result[1].start_char + len("Second.")

    def test_multiple_blank_lines_treated_as_separator(self):
        # After normalisation, >2 blanks collapse to 2; but detect_paragraphs
        # should handle any multi-newline separator too
        text = "A.\n\n\n\nB."
        result = detect_paragraphs(text)
        assert len(result) == 2

    def test_blank_only_input(self):
        result = detect_paragraphs("   \n\n   ")
        assert result == []

    def test_returns_paragraph_named_tuples(self):
        result = detect_paragraphs("Hello.")
        assert isinstance(result[0], Paragraph)

    def test_paragraph_text_no_leading_trailing_whitespace(self):
        text = "  Hello world.  \n\n  Goodbye.  "
        result = detect_paragraphs(text)
        for para in result:
            assert para.text == para.text.strip()

    def test_single_word(self):
        result = detect_paragraphs("Word")
        assert len(result) == 1
        assert result[0].text == "Word"
