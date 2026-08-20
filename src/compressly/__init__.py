"""
Compressly — Deterministic, extractive text compression for LLM context windows.

Public API
----------
::

    from compressly import compress, CompressionConfig, CompressionResult

    result = compress(
        text="... very long text ...",
        query="what is the main conclusion?",   # optional
        config=CompressionConfig(token_budget=512),
    )

    print(result.compressed_text)
    print(f"Compressed {result.tokens_saved} tokens ({result.compression_ratio:.1%} ratio)")
"""

from __future__ import annotations

from compressly.core.models import (
    CompressionConfig,
    CompressionResult,
    TextDocument,
    TextSegment,
    TextChunk,
    SegmentScore,
    TokenBudget,
)
from compressly.core.errors import CompresslyError, BudgetError, SegmentationError
from compressly.pipeline.text_pipeline import TextPipeline

__version__ = "1.0.0"
__all__ = [
    "compress",
    "CompressionConfig",
    "CompressionResult",
    "TextPipeline",
    "TextDocument",
    "TextSegment",
    "TextChunk",
    "SegmentScore",
    "TokenBudget",
    "CompresslyError",
    "BudgetError",
    "SegmentationError",
]

# Module-level singleton pipeline (lazy-initialised on first compress() call)
_default_pipeline: TextPipeline | None = None


def compress(
    text: str,
    query: str | None = None,
    config: CompressionConfig | None = None,
    *,
    pipeline: TextPipeline | None = None,
) -> CompressionResult:
    """
    Compress *text* to a target token budget using the default pipeline.

    This is the primary public entry point for Compressly.

    Parameters
    ----------
    text:
        The raw text to compress.  May be any length.
    query:
        An optional natural-language query that biases compression toward
        query-relevant sentences.  When omitted, importance and structural
        scoring drive selection.
    config:
        Compression configuration.  If omitted, a default configuration
        with ``token_budget=512`` is used.
    pipeline:
        An optional custom ``TextPipeline`` instance.  When provided, the
        module-level singleton is bypassed — useful for testing or when using
        a custom token counter.

    Returns
    -------
    CompressionResult
        Fully populated result containing:
        - ``compressed_text``: the extractive output
        - ``compression_ratio``: ``compressed_tokens / original_tokens``
        - ``tokens_saved``: ``original_tokens - compressed_tokens``
        - ``debug``: full pipeline trace

    Invariant
    ---------
    ``result.compressed_tokens <= config.token_budget`` is always true.

    Examples
    --------
    >>> from compressly import compress, CompressionConfig
    >>> result = compress("Hello world. This is a test.", config=CompressionConfig(token_budget=10))
    >>> result.compressed_tokens <= 10
    True
    """
    global _default_pipeline

    if config is None:
        config = CompressionConfig(token_budget=512)

    active_pipeline = pipeline
    if active_pipeline is None:
        if _default_pipeline is None:
            _default_pipeline = TextPipeline()
        active_pipeline = _default_pipeline

    return active_pipeline.run(text=text, query=query, config=config)
