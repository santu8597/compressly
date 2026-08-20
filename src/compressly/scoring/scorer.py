"""
Stage 10 — Composite Scorer.

Combines all sub-scores into a single ``final_score`` using the configurable
weights from ``CompressionConfig``.

Formula
-------
::

    final = w_i * importance
          + w_r * relevance
          + w_s * structural
          - w_d * redundancy_penalty

When no query is provided the ``relevance`` weight is redistributed
proportionally among the remaining positive-weight dimensions before
the formula is applied.

The composite scorer is designed to be the **single point of truth** for
final-score computation. It accepts pre-computed sub-score dictionaries
from the individual scorers and assembles ``SegmentScore`` objects.
"""

from __future__ import annotations

from compressly.core.models import TextSegment, SegmentScore, CompressionConfig
from compressly.core.config import redistribute_weights


def compute_composite_scores(
    segments: list[TextSegment],
    *,
    importance_scores: dict[str, float],
    relevance_scores: dict[str, float],
    structural_scores: dict[str, float],
    redundancy_penalties: dict[str, float],
    config: CompressionConfig,
    has_query: bool,
) -> list[SegmentScore]:
    """
    Assemble ``SegmentScore`` objects for every segment.

    Parameters
    ----------
    segments:
        All ``TextSegment`` objects in source order.
    importance_scores:
        Mapping ``segment_id → importance_score`` from ``score_importance()``.
    relevance_scores:
        Mapping ``segment_id → relevance_score`` from ``score_relevance()``.
    structural_scores:
        Mapping ``segment_id → structural_score`` from ``score_structural()``.
    redundancy_penalties:
        Mapping ``segment_id → redundancy_penalty`` from ``Deduplicator``.
    config:
        The active ``CompressionConfig`` (used for weight values).
    has_query:
        When ``False`` the relevance weight is redistributed before scoring.

    Returns
    -------
    list[SegmentScore]
        One ``SegmentScore`` per segment, in the same order as *segments*.
    """
    weights = dict(config.weights)

    if not has_query:
        weights = redistribute_weights(weights, "relevance")

    # Normalise so that positive weights sum to 1.0 (defensively)
    positive_sum = sum(v for k, v in weights.items() if k != "redundancy" and v > 0)
    redundancy_w = weights.get("redundancy", 0.0)

    # We apply a separate normalisation:  positive terms sum to 1, redundancy
    # is applied as a penalty on top.  This prevents the formula from going
    # negative just because weights don't sum to exactly 1.
    if positive_sum > 0:
        norm_i = weights.get("importance", 0.0) / positive_sum
        norm_r = weights.get("relevance", 0.0) / positive_sum
        norm_s = weights.get("structural", 0.0) / positive_sum
    else:
        norm_i = norm_r = norm_s = 0.0

    results: list[SegmentScore] = []

    for seg in segments:
        imp = importance_scores.get(seg.id, 0.0)
        rel = relevance_scores.get(seg.id, 0.0)
        struct = structural_scores.get(seg.id, 0.0)
        pen = redundancy_penalties.get(seg.id, 0.0)

        raw = (
            norm_i * imp
            + norm_r * rel
            + norm_s * struct
            - redundancy_w * pen
        )

        final = min(max(raw, 0.0), 1.0)

        results.append(
            SegmentScore(
                segment_id=seg.id,
                importance_score=imp,
                relevance_score=rel,
                structural_score=struct,
                redundancy_penalty=pen,
                final_score=final,
            )
        )

    return results
