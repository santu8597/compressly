"""
Plugin interface protocols for Compressly.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from compressly.core.models import CompressionResult


@runtime_checkable
class BaseCompressor(Protocol):
    """
    Structural protocol for Compressly compressor implementations.

    Any class that implements this protocol can be used as a drop-in
    replacement for the default ``DefaultCompressor``. No inheritance
    required — duck typing is sufficient.

    Methods
    -------
    compress(text, query, token_budget)
        Compress *text* to at most *token_budget* tokens.
    """

    def compress(
        self,
        text: str,
        query: str | None = None,
        token_budget: int | None = None,
    ) -> CompressionResult:
        """
        Parameters
        ----------
        text:
            Raw input text to compress.
        query:
            Optional query to guide relevance scoring.
        token_budget:
            If provided, overrides the budget from the compressor's default
            config for this call only.

        Returns
        -------
        CompressionResult
            Fully-populated result with ``compressed_text`` and debug info.
        """
        ...
