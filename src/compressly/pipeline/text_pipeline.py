"""
TextPipeline — orchestrates all 12 compression stages end-to-end.

Stages
------
 1.  Normalize input text
 2.  Detect paragraph boundaries
 3.  Segment into sentences
 4.  Build configurable chunks (stored in debug, used by future stages)
 5.  Count tokens per segment  (populated during Stage 3)
 6.  Compute importance scores
 7.  Compute relevance scores (BM25 vs. query)
 8.  Compute structural scores
 9.  Detect and penalise redundancy
10.  Compute final composite scores
11.  Allocate token budget (greedy knapsack)
12.  Reconstruct extractive output

The pipeline is designed so that each stage can be replaced or tested
independently by subclassing ``TextPipeline`` and overriding the
corresponding ``_stage_*`` method.
"""

from __future__ import annotations

import hashlib
from typing import Callable

from compressly.core.models import (
    CompressionConfig,
    CompressionResult,
    TextDocument,
    TextSegment,
    TextChunk,
    SegmentScore,
    TokenBudget,
)
from compressly.core.result import build_result
from compressly.preprocessing.normalization import normalize
from compressly.segmentation.paragraphs import detect_paragraphs, Paragraph
from compressly.segmentation.sentences import segment_sentences
from compressly.segmentation.chunker import build_chunks
from compressly.tokenizer.counter import TokenCounter
from compressly.redundancy.deduplicator import Deduplicator
from compressly.scoring.importance import score_importance
from compressly.scoring.relevance import score_relevance
from compressly.scoring.structural import score_structural
from compressly.scoring.scorer import compute_composite_scores
from compressly.budgeting.allocator import allocate
from compressly.compression.extractive import reconstruct


class TextPipeline:
    """
    Orchestrates the full 12-stage Compressly pipeline.

    Typical usage
    -------------
    ::

        pipeline = TextPipeline()
        result = pipeline.run(text="...", query="what is X?", config=config)

    The pipeline is **stateless between runs** — each ``run()`` call is fully
    independent and deterministic.

    Parameters
    ----------
    token_counter:
        Optional custom ``TokenCounter``.  Defaults to the whitespace counter.
    deduplicator:
        Optional custom ``Deduplicator``.
    """

    def __init__(
        self,
        token_counter: TokenCounter | None = None,
        deduplicator: Deduplicator | None = None,
    ) -> None:
        self._counter = token_counter or TokenCounter()
        self._deduplicator = deduplicator or Deduplicator()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        text: str,
        query: str | None = None,
        config: CompressionConfig | None = None,
    ) -> CompressionResult:
        """
        Run the full compression pipeline.

        Parameters
        ----------
        text:
            Raw input text.
        query:
            Optional relevance query.
        config:
            Compression configuration.  A default config with
            ``token_budget=512`` is used when omitted.

        Returns
        -------
        CompressionResult
            Fully populated result with ``compressed_text`` and debug info.
        """
        if config is None:
            config = CompressionConfig(token_budget=512)

        # ── Stage 1: Normalize ──────────────────────────────────────────
        normalized = self._stage_normalize(text)

        # Fast path: empty input
        if not normalized:
            return self._empty_result(text, config)

        # ── Stages 2–4: Segment ────────────────────────────────────────
        paragraphs = self._stage_detect_paragraphs(normalized)
        segments = self._stage_segment_sentences(paragraphs)
        chunks = self._stage_build_chunks(segments, config)

        # Fast path: no segments produced
        if not segments:
            return self._empty_result(text, config)

        # ── Token counts (populated in Stage 3 via counter) ─────────────
        original_tokens = self._counter.count(text)

        # Fast path: text fits within budget already
        text_tokens = sum(s.token_count for s in segments)
        if text_tokens <= config.token_budget:
            return build_result(
                original_text=text,
                compressed_text=normalized,
                original_tokens=original_tokens,
                compressed_tokens=text_tokens,
                segments=segments,
                selected_ids=[s.id for s in segments],
                scores=[],
                config=config,
                extra_debug={"fast_path": "under_budget"},
            )

        # ── Stages 6–9: Score ──────────────────────────────────────────
        importance = self._stage_importance(segments)
        relevance = self._stage_relevance(segments, query)
        structural = self._stage_structural(segments)
        redundancy = self._stage_redundancy(segments)

        # ── Stage 10: Composite ────────────────────────────────────────
        scores = self._stage_composite(
            segments=segments,
            importance_scores=importance,
            relevance_scores=relevance,
            structural_scores=structural,
            redundancy_penalties=redundancy,
            config=config,
            has_query=bool(query and query.strip()),
        )

        # ── Stage 11: Allocate ─────────────────────────────────────────
        budget = TokenBudget(
            target_tokens=config.token_budget,
            hard_limit=config.token_budget,
        )
        selected_ids = self._stage_allocate(segments, scores, budget, config)

        # ── Stage 12: Reconstruct ──────────────────────────────────────
        compressed_text = self._stage_reconstruct(segments, selected_ids, config)
        compressed_tokens = self._counter.count(compressed_text) if compressed_text else 0

        result = build_result(
            original_text=text,
            compressed_text=compressed_text,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            segments=segments,
            selected_ids=selected_ids,
            scores=scores,
            config=config,
            extra_debug={
                "paragraphs": len(paragraphs),
                "chunks": len(chunks),
                "query_provided": bool(query),
            },
        )

        # Hard invariant check
        assert result.compressed_tokens <= config.token_budget, (
            f"Budget invariant violated: {result.compressed_tokens} > {config.token_budget}"
        )

        return result

    # ------------------------------------------------------------------
    # Stage implementations (overrideable for testing / extension)
    # ------------------------------------------------------------------

    def _stage_normalize(self, text: str) -> str:
        return normalize(text)

    def _stage_detect_paragraphs(self, text: str) -> list[Paragraph]:
        return detect_paragraphs(text)

    def _stage_segment_sentences(
        self, paragraphs: list[Paragraph]
    ) -> list[TextSegment]:
        return segment_sentences(paragraphs, counter=self._counter)

    def _stage_build_chunks(
        self, segments: list[TextSegment], config: CompressionConfig
    ) -> list[TextChunk]:
        return build_chunks(
            segments,
            chunk_target_tokens=config.chunk_target_tokens,
        )

    def _stage_importance(
        self, segments: list[TextSegment]
    ) -> dict[str, float]:
        return score_importance(segments)

    def _stage_relevance(
        self, segments: list[TextSegment], query: str | None
    ) -> dict[str, float]:
        return score_relevance(segments, query)

    def _stage_structural(
        self, segments: list[TextSegment]
    ) -> dict[str, float]:
        return score_structural(segments)

    def _stage_redundancy(
        self, segments: list[TextSegment]
    ) -> dict[str, float]:
        return self._deduplicator.compute_penalties(segments)

    def _stage_composite(
        self,
        segments: list[TextSegment],
        importance_scores: dict[str, float],
        relevance_scores: dict[str, float],
        structural_scores: dict[str, float],
        redundancy_penalties: dict[str, float],
        config: CompressionConfig,
        has_query: bool,
    ) -> list[SegmentScore]:
        return compute_composite_scores(
            segments,
            importance_scores=importance_scores,
            relevance_scores=relevance_scores,
            structural_scores=structural_scores,
            redundancy_penalties=redundancy_penalties,
            config=config,
            has_query=has_query,
        )

    def _stage_allocate(
        self,
        segments: list[TextSegment],
        scores: list[SegmentScore],
        budget: TokenBudget,
        config: CompressionConfig,
    ) -> list[str]:
        return allocate(segments, scores, budget, config)

    def _stage_reconstruct(
        self,
        segments: list[TextSegment],
        selected_ids: list[str],
        config: CompressionConfig,
    ) -> str:
        return reconstruct(segments, selected_ids, config)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _empty_result(self, text: str, config: CompressionConfig) -> CompressionResult:
        return build_result(
            original_text=text,
            compressed_text="",
            original_tokens=self._counter.count(text),
            compressed_tokens=0,
            segments=[],
            selected_ids=[],
            scores=[],
            config=config,
            extra_debug={"fast_path": "empty_input"},
        )
