"""
Stage 7 — Redundancy Detection.

Computes a ``redundancy_penalty`` for each segment based on its n-gram
similarity to previously-encountered segments.

Algorithm
---------
1. Represent each segment as the set of its character n-grams (shingles).
2. Compute pairwise Jaccard similarity between the candidate and every segment
   already in the *seen* set.
3. The penalty is the **maximum** Jaccard similarity found across all seen
   segments, clamped to ``[0.0, 1.0]``.
4. Once a segment is added to the seen set its shingles are registered, so
   subsequent near-duplicates are also penalised.

The ``dedup_similarity_threshold`` from ``CompressionConfig`` is used as
the **boundary** above which we consider a segment a near-duplicate for
reporting purposes — but the penalty is continuous (the raw Jaccard value)
so the allocator can tune its own cut-off.
"""

from __future__ import annotations

from compressly.core.models import TextSegment


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _word_ngrams(text: str, n: int) -> frozenset[str]:
    """Return the set of word-level n-grams in *text*."""
    words = text.lower().split()
    if len(words) < n:
        return frozenset([" ".join(words)]) if words else frozenset()
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard similarity of two sets. Returns 0.0 if both are empty."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class Deduplicator:
    """
    Assigns a ``redundancy_penalty ∈ [0.0, 1.0]`` to each segment based on
    its n-gram similarity to segments already registered as *seen*.

    Parameters
    ----------
    ngram_size:
        Word-level n-gram size for shingle sets. Default is 3.
    """

    def __init__(self, ngram_size: int = 3) -> None:
        self.ngram_size = ngram_size
        self._seen_shingles: list[frozenset[str]] = []

    def reset(self) -> None:
        """Clear the seen-shingles registry."""
        self._seen_shingles.clear()

    def compute_penalties(
        self,
        segments: list[TextSegment],
    ) -> dict[str, float]:
        """
        Compute redundancy penalties for all *segments* in one pass.

        The penalty for each segment is the maximum Jaccard similarity
        between its shingle set and the shingle sets of all *preceding*
        segments (in the order they appear in the list).

        Parameters
        ----------
        segments:
            ``TextSegment`` objects in source order.

        Returns
        -------
        dict[str, float]
            Maps ``segment_id → redundancy_penalty ∈ [0.0, 1.0]``.

        Notes
        -----
        This method uses a **fresh** shingle registry each time it is called.
        Call ``reset()`` manually between pipeline runs if reusing the instance.
        """
        self.reset()
        penalties: dict[str, float] = {}

        for seg in segments:
            shingles = _word_ngrams(seg.text, self.ngram_size)
            max_sim = 0.0

            for seen in self._seen_shingles:
                sim = _jaccard(shingles, seen)
                if sim > max_sim:
                    max_sim = sim
                    if max_sim >= 1.0:
                        break  # can't get worse

            penalties[seg.id] = min(max_sim, 1.0)
            self._seen_shingles.append(shingles)

        return penalties
