"""
Stage 8 — Importance Scoring.

Scores each segment on two orthogonal axes:

1. **Positional decay** — segments near the beginning and end of the
   document receive a higher score; those in the middle receive less.
   The motivation is that introductions and conclusions tend to carry
   topic statements and key takeaways.

2. **Salience cues** — the segment text is inspected for signals that
   correlate with informativeness:
   - Numeric data (digits, percentages, currency)
   - Capitalised non-first words (potential proper nouns / named entities)
   - High type-token ratio (lexically diverse → less formulaic filler)

Output
------
``importance_score ∈ [0.0, 1.0]``
"""

from __future__ import annotations

import math

from compressly.core.models import TextSegment
from compressly.utils.text_stats import (
    contains_numeric,
    capitalized_word_count,
    type_token_ratio,
)


# Positional weight — how much of the final score comes from position alone.
_POSITION_WEIGHT = 0.55
_SALIENCE_WEIGHT = 0.45

# Maximum number of capitalised words to saturate the salience bonus
_CAP_SATURATE = 5

# TTR threshold above which we grant full salience credit for diversity
_TTR_HIGH = 0.75


def _positional_score(global_index: int, total_segments: int) -> float:
    """
    Compute a positional score in ``[0.0, 1.0]``.

    The scoring curve gives high weight to both the beginning and the end
    of the document, with a gentle dip in the middle.

    Uses a cosine-shaped curve:
        score = 0.5 + 0.5 * cos(2π * normalised_position - π)
                     → 1.0 at position 0,  0.0 at position 0.5,  1.0 at position 1.0
    But we apply a mild floor (0.15) so that middle segments are never
    completely invisible.
    """
    if total_segments <= 1:
        return 1.0

    norm_pos = global_index / (total_segments - 1)
    # cosine curve that peaks at 0 and 1, dips to 0 at 0.5
    raw = 0.5 + 0.5 * math.cos(2 * math.pi * norm_pos - math.pi)
    # Invert: we want high score at 0 AND 1
    # cos(2π*x - π): x=0 → cos(-π)=-1 → raw=0; x=0.5 → cos(0)=1 → raw=1; x=1 → -1 → raw=0
    # That dips in the middle — wrong. Let's use |cos(π*x)|:
    raw = abs(math.cos(math.pi * norm_pos))
    # Apply a mild floor
    return max(0.15, raw)


def _salience_score(text: str) -> float:
    """
    Compute a salience score in ``[0.0, 1.0]`` from textual cues.
    """
    score = 0.0

    # Numeric data presence → strong signal
    if contains_numeric(text):
        score += 0.4

    # Capitalised words beyond the sentence start → potential proper nouns
    cap_count = capitalized_word_count(text)
    cap_contribution = min(cap_count / _CAP_SATURATE, 1.0) * 0.35
    score += cap_contribution

    # Lexical diversity (type-token ratio)
    ttr = type_token_ratio(text)
    ttr_contribution = min(ttr / _TTR_HIGH, 1.0) * 0.25
    score += ttr_contribution

    return min(score, 1.0)


def score_importance(segments: list[TextSegment]) -> dict[str, float]:
    """
    Compute importance scores for all *segments*.

    Parameters
    ----------
    segments:
        All ``TextSegment`` objects in source order.

    Returns
    -------
    dict[str, float]
        Maps ``segment_id → importance_score ∈ [0.0, 1.0]``.
    """
    total = len(segments)
    if not total:
        return {}

    scores: dict[str, float] = {}
    for seg in segments:
        pos = _positional_score(seg.global_index, total)
        sal = _salience_score(seg.text)
        combined = _POSITION_WEIGHT * pos + _SALIENCE_WEIGHT * sal
        scores[seg.id] = min(max(combined, 0.0), 1.0)

    return scores
