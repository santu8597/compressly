"""
Core data models for Compressly.

All models are plain dataclasses with full type annotations. Every model
exposes a ``to_dict()`` method so that instances can be embedded in the
``CompressionResult.debug`` field or serialised to JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


# ---------------------------------------------------------------------------
# TextDocument
# ---------------------------------------------------------------------------

@dataclass
class TextDocument:
    """
    Represents a piece of text that has been submitted for compression.

    Attributes
    ----------
    id:
        Unique identifier for this document (typically a hash of the input).
    original_text:
        The raw text as supplied by the caller.
    normalized_text:
        The text after Stage 1 normalisation (BOM stripped, NFC, uniform line
        endings, collapsed blank lines).
    query:
        Optional query string used to guide relevance scoring.
    metadata:
        Arbitrary caller-supplied key/value pairs forwarded through the pipeline.
    """

    id: str
    original_text: str
    normalized_text: str
    query: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# TextSegment
# ---------------------------------------------------------------------------

@dataclass
class TextSegment:
    """
    A single sentence extracted from the source document.

    Attributes
    ----------
    id:
        Unique identifier (e.g. ``"seg-0042"``).
    text:
        The literal sentence text — never rewritten.
    paragraph_index:
        0-based index of the paragraph this sentence belongs to.
    sentence_index:
        0-based index of this sentence within its paragraph.
    global_index:
        0-based monotonically increasing index across the whole document.
    start_char:
        Character offset in ``TextDocument.normalized_text`` where this
        sentence begins (inclusive).
    end_char:
        Character offset where this sentence ends (exclusive).
    token_count:
        Token count as determined by the configured ``TokenCounter``.
    metadata:
        Arbitrary key/value pairs (e.g. language hints, source chunk id).
    """

    id: str
    text: str
    paragraph_index: int
    sentence_index: int
    global_index: int
    start_char: int
    end_char: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# TextChunk
# ---------------------------------------------------------------------------

@dataclass
class TextChunk:
    """
    A contiguous group of sentences bundled for chunk-level operations.

    Chunks are formed by the ``Chunker`` stage and target a configurable
    ``chunk_target_tokens`` size. They never span paragraph boundaries.

    Attributes
    ----------
    id:
        Unique identifier (e.g. ``"chunk-007"``).
    segment_ids:
        Ordered list of ``TextSegment.id`` values contained in this chunk.
    text:
        Concatenated text of the member segments (space-joined).
    token_count:
        Sum of member segment token counts.
    start_index:
        ``global_index`` of the first member segment.
    end_index:
        ``global_index`` of the last member segment (inclusive).
    """

    id: str
    segment_ids: list[str]
    text: str
    token_count: int
    start_index: int
    end_index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# SegmentScore
# ---------------------------------------------------------------------------

@dataclass
class SegmentScore:
    """
    Holds all sub-scores and the final composite score for one ``TextSegment``.

    Attributes
    ----------
    segment_id:
        References ``TextSegment.id``.
    importance_score:
        Positional + salience score in ``[0.0, 1.0]``.
    relevance_score:
        BM25-style query-relevance score in ``[0.0, 1.0]``.
        Always ``0.0`` when no query is provided.
    structural_score:
        Paragraph-structure score in ``[0.0, 1.0]``.
    redundancy_penalty:
        Near-duplicate penalty in ``[0.0, 1.0]`` (0 = unique, 1 = duplicate).
    final_score:
        Weighted composite in ``[0.0, 1.0]``.
    """

    segment_id: str
    importance_score: float = 0.0
    relevance_score: float = 0.0
    structural_score: float = 0.0
    redundancy_penalty: float = 0.0
    final_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# TokenBudget
# ---------------------------------------------------------------------------

@dataclass
class TokenBudget:
    """
    Encapsulates the token-budget arithmetic.

    Attributes
    ----------
    target_tokens:
        The caller-requested budget (from ``CompressionConfig.token_budget``).
    hard_limit:
        Absolute upper bound — defaults to ``target_tokens`` if not overridden.
    reserved_tokens:
        Tokens set aside for structural anchors or caller-reserved content.
    available_tokens:
        ``hard_limit - reserved_tokens`` — the budget available to the greedy
        allocator.
    """

    target_tokens: int
    hard_limit: int
    reserved_tokens: int = 0

    @property
    def available_tokens(self) -> int:
        return self.hard_limit - self.reserved_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_tokens": self.target_tokens,
            "hard_limit": self.hard_limit,
            "reserved_tokens": self.reserved_tokens,
            "available_tokens": self.available_tokens,
        }


# ---------------------------------------------------------------------------
# CompressionConfig
# ---------------------------------------------------------------------------

@dataclass
class CompressionConfig:
    """
    Configuration for a single compression run.

    Attributes
    ----------
    token_budget:
        Maximum tokens allowed in the compressed output (hard invariant).
    min_segment_tokens:
        Segments shorter than this (in tokens) are dropped before scoring.
    max_segment_tokens:
        Segments longer than this are truncated to the sentence boundary that
        keeps them within this limit.
    chunk_target_tokens:
        Target size (in tokens) for ``TextChunk`` objects built by the chunker.
    dedup_similarity_threshold:
        Jaccard similarity threshold above which a segment is considered a
        near-duplicate and receives a full redundancy penalty.
    weights:
        Multipliers for the four scoring dimensions. Must sum to a positive
        value (they are normalised internally if they don't sum to 1).
    preserve_order:
        When ``True`` the reconstructed text preserves source sentence order.
    preserve_paragraph_breaks:
        When ``True`` the allocator reserves a structural-anchor slot for the
        first sentence of each paragraph.
    """

    token_budget: int
    min_segment_tokens: int = 5
    max_segment_tokens: int = 256
    chunk_target_tokens: int = 128
    dedup_similarity_threshold: float = 0.8
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "importance": 0.35,
            "relevance": 0.35,
            "structural": 0.15,
            "redundancy": 0.15,
        }
    )
    preserve_order: bool = True
    preserve_paragraph_breaks: bool = True

    def __post_init__(self) -> None:
        if self.token_budget < 1:
            raise ValueError(f"token_budget must be >= 1, got {self.token_budget}")
        if not (0.0 < self.dedup_similarity_threshold <= 1.0):
            raise ValueError(
                f"dedup_similarity_threshold must be in (0, 1], "
                f"got {self.dedup_similarity_threshold}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# CompressionResult
# ---------------------------------------------------------------------------

@dataclass
class CompressionResult:
    """
    The fully-populated result returned by ``compress()``.

    Attributes
    ----------
    original_text:
        The raw text as supplied by the caller.
    compressed_text:
        The extractive compression output — a strict subset of the original
        sentences, never rewritten.
    original_tokens:
        Token count of ``original_text``.
    compressed_tokens:
        Token count of ``compressed_text``.
        Invariant: ``compressed_tokens <= config.token_budget``.
    tokens_saved:
        ``original_tokens - compressed_tokens``.
    compression_ratio:
        ``compressed_tokens / original_tokens`` (lower = more compressed).
        Returns ``1.0`` when ``original_tokens == 0``.
    segments_total:
        Number of ``TextSegment`` objects produced by the segmenter.
    segments_selected:
        Number of segments included in the output.
    selected_segment_ids:
        Ordered list of selected ``TextSegment.id`` values (source order).
    debug:
        Full pipeline trace — scores, budget breakdown, config snapshot, etc.
    """

    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio: float
    segments_total: int
    segments_selected: int
    selected_segment_ids: list[str]
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
