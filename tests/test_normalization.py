"""Tests for text normalisation (Stage 1)."""

from __future__ import annotations

import pytest
from compressly.preprocessing.normalization import normalize


class TestNormalize:
    def test_empty_string_returns_empty(self):
        assert normalize("") == ""

    def test_strips_bom(self):
        assert normalize("\ufeffHello") == "Hello"

    def test_bom_at_start_only(self):
        # BOM in the middle should not be stripped (it's valid Unicode there)
        text = "A\ufeffB"
        result = normalize(text)
        assert result.startswith("A")

    def test_nfc_normalisation(self):
        # Decomposed 'é' (e + combining acute accent) → precomposed 'é'
        decomposed = "e\u0301"  # e + combining acute
        composed = "\xe9"       # é precomposed
        assert normalize(decomposed) == composed

    def test_crlf_to_lf(self):
        assert normalize("Hello\r\nWorld") == "Hello\nWorld"

    def test_cr_to_lf(self):
        assert normalize("Hello\rWorld") == "Hello\nWorld"

    def test_trailing_whitespace_stripped_per_line(self):
        text = "Hello   \nWorld   "
        result = normalize(text)
        for line in result.split("\n"):
            assert not line.endswith(" "), f"Line has trailing space: {repr(line)}"

    def test_leading_trailing_doc_whitespace_stripped(self):
        assert normalize("  Hello  ") == "Hello"

    def test_collapse_three_blank_lines(self):
        text = "A\n\n\n\nB"
        result = normalize(text)
        assert "\n\n\n" not in result
        assert "A" in result and "B" in result

    def test_two_blank_lines_preserved(self):
        text = "A\n\nB"
        result = normalize(text)
        assert result == "A\n\nB"

    def test_one_blank_line_preserved(self):
        # A single blank line (one \n\n) should be preserved
        text = "A\n\nB"
        assert normalize(text) == "A\n\nB"

    def test_idempotent_simple(self):
        text = "Hello world.\n\nGoodbye!"
        assert normalize(normalize(text)) == normalize(text)

    def test_idempotent_with_bom(self):
        text = "\ufeffHello\r\n\r\nWorld\r\n"
        assert normalize(normalize(text)) == normalize(text)

    def test_idempotent_excess_blank_lines(self):
        text = "A\n\n\n\n\n\nB"
        assert normalize(normalize(text)) == normalize(text)

    def test_mixed_crlf_and_lf(self):
        text = "A\r\nB\nC\rD"
        result = normalize(text)
        assert "\r" not in result
        assert result == "A\nB\nC\nD"

    def test_returns_string(self):
        result = normalize("hello")
        assert isinstance(result, str)
