"""
Text statistics helpers used across the pipeline.
"""

from __future__ import annotations

import re
from collections import Counter


def word_freq(text: str) -> Counter[str]:
    """
    Return a ``Counter`` mapping lowercase word → frequency.

    Punctuation is stripped; short stop-words are included (the caller
    decides whether to filter them).

    Parameters
    ----------
    text:
        Input string.

    Returns
    -------
    Counter[str]
        Word frequency map.
    """
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return Counter(words)


def type_token_ratio(text: str) -> float:
    """
    Return the type-token ratio (unique words / total words).

    A higher ratio indicates more lexical diversity. Returns 0.0 for
    empty or single-character inputs.

    Parameters
    ----------
    text:
        Input string.

    Returns
    -------
    float
        TTR in ``[0.0, 1.0]``. Returns ``1.0`` for a single unique word.
    """
    freq = word_freq(text)
    total = sum(freq.values())
    if total == 0:
        return 0.0
    return len(freq) / total


def avg_word_length(text: str) -> float:
    """Return the mean word length in characters (0.0 for empty input)."""
    words = re.findall(r"[a-zA-Z]+", text)
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def contains_numeric(text: str) -> bool:
    """Return True if *text* contains at least one digit sequence."""
    return bool(re.search(r"\d+", text))


def capitalized_word_count(text: str) -> int:
    """
    Count words that start with an uppercase letter (excluding
    the very first word of the string to avoid sentence-start bias).
    """
    words = text.split()
    if len(words) <= 1:
        return 0
    return sum(1 for w in words[1:] if w and w[0].isupper() and w.isalpha())
