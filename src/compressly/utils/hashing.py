"""
Simhash fingerprinting for near-duplicate detection.

``simhash`` produces a 64-bit (configurable) integer fingerprint that is
perceptually similar for near-duplicate texts. It is used by the deduplicator
as a fast pre-filter before the more expensive Jaccard check.

Algorithm
---------
1. Tokenise the text into character n-grams (default n=4).
2. For each n-gram compute a hash (FNV-1a).
3. Build a *bit-vote* vector of length *bits*: for each hash bit, vote +1 or -1.
4. The final fingerprint sets bit *i* to 1 if vote[i] > 0, else 0.

Hamming distance between two simhash values estimates text similarity.
"""

from __future__ import annotations

import struct


def _fnv1a_32(data: bytes) -> int:
    """FNV-1a 32-bit hash — fast, well-distributed, dependency-free."""
    FNV_PRIME = 0x01000193
    OFFSET_BASIS = 0x811C9DC5
    h = OFFSET_BASIS
    for byte in data:
        h ^= byte
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h


def simhash(text: str, bits: int = 64, ngram_size: int = 4) -> int:
    """
    Compute a simhash fingerprint for *text*.

    Parameters
    ----------
    text:
        Input string (should already be normalised/lowercased for best results).
    bits:
        Fingerprint width in bits. Must be a multiple of 32 and ≤ 64.
        Default is 64.
    ngram_size:
        Character n-gram size used for feature extraction. Default is 4.

    Returns
    -------
    int
        Non-negative integer representing the *bits*-wide simhash fingerprint.

    Examples
    --------
    >>> a = simhash("the quick brown fox")
    >>> b = simhash("the quick brown fox")
    >>> a == b
    True
    >>> c = simhash("completely different")
    >>> hamming_distance(a, c) > 10
    True
    """
    if not text:
        return 0

    text_lower = text.lower()
    tokens = _char_ngrams(text_lower, ngram_size)

    if not tokens:
        return 0

    # Bit-vote vector
    votes: list[int] = [0] * bits

    for token in tokens:
        h = _fnv1a_32(token.encode("utf-8"))
        # Extend 32-bit hash to bits by repeating/XOR-shifting
        if bits > 32:
            h2 = _fnv1a_32(struct.pack(">I", h))
            h = h | (h2 << 32)

        for i in range(bits):
            votes[i] += 1 if (h >> i) & 1 else -1

    # Condense votes to fingerprint
    fingerprint = 0
    for i, v in enumerate(votes):
        if v > 0:
            fingerprint |= 1 << i

    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    """
    Return the Hamming distance between two simhash integers.

    Parameters
    ----------
    a, b:
        Simhash fingerprints (same bit-width).

    Returns
    -------
    int
        Number of differing bits (0 = identical fingerprints).
    """
    return bin(a ^ b).count("1")


def _char_ngrams(text: str, n: int) -> list[str]:
    """Extract all character n-grams from *text*."""
    if len(text) < n:
        return [text] if text else []
    return [text[i:i + n] for i in range(len(text) - n + 1)]
