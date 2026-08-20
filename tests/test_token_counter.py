"""Tests for token counting (Stage 5)."""

from __future__ import annotations

import pytest
from compressly.tokenizer.counter import TokenCounter, _whitespace_count


class TestTokenCounter:
    def test_empty_string_returns_zero(self):
        counter = TokenCounter()
        assert counter("") == 0

    def test_whitespace_only_returns_zero(self):
        counter = TokenCounter()
        assert counter("   ") == 0

    def test_single_word(self):
        counter = TokenCounter()
        assert counter("hello") == 1

    def test_two_words(self):
        counter = TokenCounter()
        assert counter("hello world") == 2

    def test_multiple_spaces_between_words(self):
        counter = TokenCounter()
        # str.split() handles multiple spaces
        assert counter("hello   world") == 2

    def test_punctuation_counts_as_part_of_word(self):
        counter = TokenCounter()
        # "Hello," and "world." are each one token by whitespace splitting
        assert counter("Hello, world.") == 2

    def test_count_alias(self):
        counter = TokenCounter()
        assert counter.count("a b c") == counter("a b c")

    def test_custom_fn(self):
        # Using character count as custom tokenizer
        counter = TokenCounter(fn=len)
        assert counter("hello") == 5

    def test_custom_fn_lambda(self):
        # Always returns 42
        counter = TokenCounter(fn=lambda t: 42)
        assert counter("anything") == 42

    def test_callable_protocol(self):
        # TokenCounter should be usable as a Callable[[str], int]
        counter = TokenCounter()
        result = counter("one two three")
        assert isinstance(result, int)
        assert result == 3


class TestWhitespaceCount:
    def test_basic(self):
        assert _whitespace_count("a b c") == 3

    def test_empty(self):
        assert _whitespace_count("") == 0


class TestAdapterImportErrors:
    def test_tiktoken_import_error(self, monkeypatch):
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "tiktoken":
                raise ImportError("no module")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        from compressly.tokenizer.counter import get_tiktoken_counter
        with pytest.raises(ImportError, match="tiktoken"):
            get_tiktoken_counter()

    def test_transformers_import_error(self, monkeypatch):
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "transformers":
                raise ImportError("no module")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        from compressly.tokenizer.counter import get_transformers_counter
        with pytest.raises(ImportError, match="transformers"):
            get_transformers_counter("bert-base-uncased")
