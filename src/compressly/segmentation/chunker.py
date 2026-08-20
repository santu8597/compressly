"""
Stage 4 — Chunk Generation.

Groups consecutive ``TextSegment`` objects into ``TextChunk`` objects that
target a configurable token size.

Policy
------
- Chunks never span paragraph boundaries (``paragraph_index`` must be
  identical for all members of a chunk).
- A new chunk starts whenever adding the next segment would exceed
  ``chunk_target_tokens``, unless the chunk is still empty (single
  over-sized segment is a chunk by itself).
- Configurable ``chunk_policy`` (currently only ``"sentence"`` is
  implemented; future policies: ``"fixed"``, ``"paragraph"``).
"""

from __future__ import annotations

from compressly.core.models import TextSegment, TextChunk


def build_chunks(
    segments: list[TextSegment],
    chunk_target_tokens: int = 128,
    *,
    respect_paragraphs: bool = True,
) -> list[TextChunk]:
    """
    Group *segments* into ``TextChunk`` objects.

    Parameters
    ----------
    segments:
        Flat list of ``TextSegment`` objects in source order.
    chunk_target_tokens:
        Soft upper bound on tokens per chunk.  A chunk may exceed this if
        a single segment is already larger.
    respect_paragraphs:
        When ``True`` (default), a new chunk is started whenever the
        paragraph index changes.

    Returns
    -------
    list[TextChunk]
        Ordered list of ``TextChunk`` objects.
    """
    if not segments:
        return []

    chunks: list[TextChunk] = []
    chunk_idx = 0

    current_segs: list[TextSegment] = []
    current_tokens: int = 0

    def _flush() -> None:
        nonlocal chunk_idx, current_segs, current_tokens
        if not current_segs:
            return
        chunk = TextChunk(
            id=f"chunk-{chunk_idx:04d}",
            segment_ids=[s.id for s in current_segs],
            text=" ".join(s.text for s in current_segs),
            token_count=current_tokens,
            start_index=current_segs[0].global_index,
            end_index=current_segs[-1].global_index,
        )
        chunks.append(chunk)
        chunk_idx += 1
        current_segs = []
        current_tokens = 0

    prev_para_idx: int | None = None

    for seg in segments:
        # Paragraph boundary — flush current chunk
        if (
            respect_paragraphs
            and prev_para_idx is not None
            and seg.paragraph_index != prev_para_idx
        ):
            _flush()

        # Token budget exceeded — flush (but not if chunk is empty)
        if current_segs and current_tokens + seg.token_count > chunk_target_tokens:
            _flush()

        current_segs.append(seg)
        current_tokens += seg.token_count
        prev_para_idx = seg.paragraph_index

    _flush()  # flush the last chunk
    return chunks
