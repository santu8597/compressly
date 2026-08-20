"""
Stage 9b — Structural Scoring.

Scores each segment based on its role in the document's paragraph structure.

Heuristics
----------
- **First sentence of first paragraph** — highest score (topic statement).
- **First sentence of any paragraph** — high score (sub-topic statement).
- **Single-sentence paragraph** — elevated score (likely a key claim or summary).
- **Last sentence of any paragraph** — moderate boost (conclusion / transition).
- **All other sentences** — base score.

Output
------
``structural_score ∈ [0.0, 1.0]``
"""

from __future__ import annotations

from collections import defaultdict

from compressly.core.models import TextSegment

# Score constants (tunable)
_SCORE_FIRST_OF_FIRST_PARA = 1.0
_SCORE_FIRST_OF_PARA = 0.85
_SCORE_SINGLE_SENTENCE_PARA = 0.90
_SCORE_LAST_OF_PARA = 0.60
_SCORE_MIDDLE = 0.30


def score_structural(segments: list[TextSegment]) -> dict[str, float]:
    """
    Compute structural scores for all *segments*.

    Parameters
    ----------
    segments:
        All ``TextSegment`` objects in source order.

    Returns
    -------
    dict[str, float]
        Maps ``segment_id → structural_score ∈ [0.0, 1.0]``.
    """
    if not segments:
        return {}

    # Group segments by paragraph index
    para_groups: dict[int, list[TextSegment]] = defaultdict(list)
    for seg in segments:
        para_groups[seg.paragraph_index].append(seg)

    # Sort each group by sentence_index to ensure order is correct
    for para_idx in para_groups:
        para_groups[para_idx].sort(key=lambda s: s.sentence_index)

    scores: dict[str, float] = {}
    sorted_para_indices = sorted(para_groups.keys())

    for para_idx in sorted_para_indices:
        group = para_groups[para_idx]
        n = len(group)
        is_first_para = para_idx == sorted_para_indices[0]

        for sent_pos, seg in enumerate(group):
            if n == 1:
                # Single-sentence paragraph — already a structural anchor
                s = _SCORE_SINGLE_SENTENCE_PARA
                if is_first_para and sent_pos == 0:
                    s = max(s, _SCORE_FIRST_OF_FIRST_PARA)
            elif sent_pos == 0:
                # First sentence of paragraph
                if is_first_para:
                    s = _SCORE_FIRST_OF_FIRST_PARA
                else:
                    s = _SCORE_FIRST_OF_PARA
            elif sent_pos == n - 1:
                # Last sentence of paragraph
                s = _SCORE_LAST_OF_PARA
            else:
                s = _SCORE_MIDDLE

            scores[seg.id] = s

    return scores
