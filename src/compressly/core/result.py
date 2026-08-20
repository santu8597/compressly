"""
Helpers for constructing ``CompressionResult`` objects.
"""

from __future__ import annotations

from compressly.core.models import CompressionResult, TextSegment, SegmentScore, CompressionConfig
from typing import Any


def build_result(
    *,
    original_text: str,
    compressed_text: str,
    original_tokens: int,
    compressed_tokens: int,
    segments: list[TextSegment],
    selected_ids: list[str],
    scores: list[SegmentScore],
    config: CompressionConfig,
    extra_debug: dict[str, Any] | None = None,
) -> CompressionResult:
    """
    Construct a fully-populated ``CompressionResult`` from pipeline outputs.

    Parameters
    ----------
    original_text:
        Raw text submitted by the caller.
    compressed_text:
        Reconstructed extractive output.
    original_tokens:
        Token count of *original_text*.
    compressed_tokens:
        Token count of *compressed_text*.
    segments:
        All ``TextSegment`` objects produced by the segmenter.
    selected_ids:
        ``TextSegment.id`` values chosen by the allocator (source order).
    scores:
        Full list of ``SegmentScore`` objects for the debug payload.
    config:
        The ``CompressionConfig`` used for this run.
    extra_debug:
        Any additional key/value pairs to embed in ``debug``.
    """
    tokens_saved = max(0, original_tokens - compressed_tokens)
    ratio = (
        compressed_tokens / original_tokens
        if original_tokens > 0
        else 1.0
    )

    debug: dict[str, Any] = {
        "config": config.to_dict(),
        "scores": [s.to_dict() for s in scores],
        "budget": {
            "target": config.token_budget,
            "used": compressed_tokens,
            "saved": tokens_saved,
        },
    }
    if extra_debug:
        debug.update(extra_debug)

    return CompressionResult(
        original_text=original_text,
        compressed_text=compressed_text,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        tokens_saved=tokens_saved,
        compression_ratio=ratio,
        segments_total=len(segments),
        segments_selected=len(selected_ids),
        selected_segment_ids=list(selected_ids),
        debug=debug,
    )
