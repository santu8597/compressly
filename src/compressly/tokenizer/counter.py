"""
Stage 6 — Token Counting.

Provides a lightweight, pluggable token counter.

Default behaviour
-----------------
Splits on whitespace (``str.split()``) and returns the word count. This is
dependency-free, fast, and sufficient for budget-ordering decisions.

Optional adapters
-----------------
Thin wrappers for ``tiktoken`` and ``transformers`` tokenizers are provided
as helper functions. They are only imported lazily — the library does not
require either package.

Usage
-----
::

    # Default (whitespace)
    counter = TokenCounter()
    counter("Hello world")  # → 2

    # Custom callable
    counter = TokenCounter(fn=len)     # character count

    # tiktoken adapter
    enc = get_tiktoken_counter("cl100k_base")
    counter = TokenCounter(fn=enc)
"""

from __future__ import annotations

from typing import Callable


class TokenCounter:
    """
    Counts tokens in a string.

    Parameters
    ----------
    fn:
        Optional callable ``(text: str) -> int``. When omitted the default
        whitespace splitter is used.
    """

    def __init__(self, fn: Callable[[str], int] | None = None) -> None:
        self._fn: Callable[[str], int] = fn if fn is not None else _whitespace_count

    def __call__(self, text: str) -> int:
        """Return the token count of *text*."""
        if not text or not text.strip():
            return 0
        return self._fn(text)

    def count(self, text: str) -> int:
        """Alias for ``__call__`` — more explicit in pipeline code."""
        return self(text)


# ---------------------------------------------------------------------------
# Default implementation
# ---------------------------------------------------------------------------

def _whitespace_count(text: str) -> int:
    """Split on whitespace and count words."""
    return len(text.split())


# ---------------------------------------------------------------------------
# Optional adapters (lazy imports)
# ---------------------------------------------------------------------------

def get_tiktoken_counter(encoding_name: str = "cl100k_base") -> Callable[[str], int]:
    """
    Return a token-counting callable backed by *tiktoken*.

    Parameters
    ----------
    encoding_name:
        The tiktoken encoding to use (e.g. ``"cl100k_base"`` for GPT-4,
        ``"o200k_base"`` for newer models).

    Raises
    ------
    ImportError
        If ``tiktoken`` is not installed (``pip install compressly[tiktoken]``).
    """
    try:
        import tiktoken  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "tiktoken is not installed. "
            "Install it with: pip install compressly[tiktoken]"
        ) from exc

    enc = tiktoken.get_encoding(encoding_name)

    def _count(text: str) -> int:
        return len(enc.encode(text))

    return _count


def get_transformers_counter(model_name: str) -> Callable[[str], int]:
    """
    Return a token-counting callable backed by a HuggingFace tokenizer.

    Parameters
    ----------
    model_name:
        Any model identifier accepted by ``AutoTokenizer.from_pretrained``.

    Raises
    ------
    ImportError
        If ``transformers`` is not installed.
    """
    try:
        from transformers import AutoTokenizer  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "transformers is not installed. "
            "Install it with: pip install transformers"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return _count
