"""
Plugin interface protocols for Compressly scorers.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from compressly.core.models import TextSegment, SegmentScore


@runtime_checkable
class BaseScorer(Protocol):
    """
    Structural protocol for Compressly scorer implementations.

    Implementing this protocol allows custom scoring strategies to be
    plugged into the ``CompositeScorer`` or ``TextPipeline`` directly.

    Methods
    -------
    score(segments, query, metadata)
        Produce a ``SegmentScore`` for each input segment.
    """

    def score(
        self,
        segments: list[TextSegment],
        query: str | None = None,
        metadata: dict | None = None,
    ) -> list[SegmentScore]:
        """
        Parameters
        ----------
        segments:
            All ``TextSegment`` objects to be scored.
        query:
            Optional user query for relevance scoring.
        metadata:
            Arbitrary metadata forwarded from the pipeline context.

        Returns
        -------
        list[SegmentScore]
            One ``SegmentScore`` per input segment, in the same order.
        """
        ...
